"""ECE 201C Project 1: split RAPID-LLM prefill and decode timings across P, A and F GPUs."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import csv
from dataclasses import dataclass, replace
from functools import cache
from itertools import product
import json
import math
from pathlib import Path
import sys
import tempfile

import config
from inference_timing import TimeCalculationLLMInference

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "configs/model-config/course_project/qwen3_30b_a3b_afd.yaml"
HARDWARE = ROOT / "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"
GPUS = {"A100": HARDWARE, "H100": ROOT / "configs/hardware-config/course_project/H100_SXM5_80GB.yaml"}
GIB = 1024**3

ATTENTION_OPS = ("qkv_proj", "attention", "output_proj", "layernorm1")
FFN_OPS = ("ffn1", "gelu", "ffn2", "layernorm2", "router", "moe_dispatch", "moe_combine")


@dataclass(frozen=True)
class Link:
    gbps: float  # decimal GB/s
    alpha_us: float

    def seconds(self, payload_bytes: int) -> float:
        if self.gbps <= 0 or self.alpha_us < 0 or payload_bytes < 0:
            raise ValueError("Positive bandwidth, nonnegative latency and payload required")
        if payload_bytes == 0:
            return 0.0
        return self.alpha_us * 1e-6 + payload_bytes / (self.gbps * 1e9)


@dataclass(frozen=True)
class Layout:
    name: str
    unified: int = 0
    prefill: int = 0
    decode: int = 0
    attention: int = 0
    ffn: int = 0

    @property
    def lanes(self) -> int:
        return self.unified or self.decode or min(self.attention, self.ffn)


LAYOUTS = (
    Layout("Unified", unified=8),
    Layout("P/D", prefill=2, decode=6),
    Layout("P/A/F", prefill=2, attention=3, ffn=3),
)


@dataclass(frozen=True)
class DecodeTimes:
    attention_s: float
    ffn_s: float
    head_s: float

    def step(self, layers: int, transfer_s: float = 0, overlap: bool = False) -> float:
        if overlap:
            # A, F and the link work in parallel.
            return layers * max(self.attention_s, self.ffn_s, transfer_s) + self.head_s
        return layers * (self.attention_s + self.ffn_s + 2 * transfer_s) + self.head_s


def partition_decode_ops(ops) -> DecodeTimes:
    def total(names):
        return sum(ops[name].total_forward_time() for name in names if name in ops)

    return DecodeTimes(total(ATTENTION_OPS), total(FFN_OPS),
                       ops["linear_softmax"].total_forward_time())


def integrate(samples: list[tuple[int, float]]) -> float:
    """RAPID's first-sample plus trapezoidal integration over zero-based steps."""
    return samples[0][1] + sum(
        (right - left) * (first + last) / 2
        for (left, first), (right, last) in zip(samples, samples[1:])
    )


class ProjectModel:
    def __init__(self, scratch: Path):
        self.scratch = scratch
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.log = sys.stdout
        self.hardware = config.parse_config(HARDWARE, "hardware")
        self.model = config.parse_config(MODEL, "LLM")
        self.settings = self.model.project_param["afd"]
        self.capacity = int(self.hardware.tech_config.DRAM.size)
        self.reserve = int(self.settings["reserve_gib"] * GIB)
        self.chunk_limit = self.settings["prefill_chunk_limit"]
        m = self.model.model_config
        self.layers, self.hidden, self.heads = m.num_layers, m.hidden_dim, m.num_heads
        self.kv_per_token = 2 * self.layers * m.attention.kv_heads * m.head_dim * 2
        self.activation_per_sequence = self.hidden * 2
        # A holds embeddings, output head and final norm; F holds experts and router.
        attn_params = 2 * self.hidden * (m.num_heads + m.attention.kv_heads) * m.head_dim
        attn_params += self.hidden + 2 * m.head_dim
        ffn_params = 3 * self.hidden * m.moe.moe_intermediate_size * m.num_experts
        ffn_params += self.hidden * m.num_experts + self.hidden
        self.a_weights = 2 * (self.layers * attn_params + 2 * self.hidden * m.vocab_size + self.hidden)
        self.f_weights = 2 * self.layers * ffn_params
        self.full_weights = self.a_weights + self.f_weights

    def calculator(self, prompt: int, output: int, batch: int, hardware=None):
        model = replace(self.model, model_config=replace(
            self.model.model_config, seq_len=prompt + output, decode_len=output, global_batch_size=batch,
        ))
        return TimeCalculationLLMInference(hardware or self.hardware, model, "LLM", output_dir=str(self.scratch))

    @cache
    def gpu(self, name: str, hbm_scale: float = 1, launch_s: float | None = None):
        hardware = config.parse_config(GPUS[name], "hardware")
        dram = replace(hardware.tech_config.DRAM, bandwidth=hardware.tech_config.DRAM.bandwidth * hbm_scale)
        hardware = replace(hardware, tech_config=replace(hardware.tech_config, DRAM=dram))
        if launch_s is not None:
            hardware = replace(hardware, sw_config=replace(hardware.sw_config, kernel_launch_overhead=launch_s))
        return hardware

    @cache
    def gpu_profile(self, name: str, hbm_scale: float, prompt: int, output: int, batch: int,
                    grouped: bool = False) -> tuple[tuple[int, DecodeTimes], ...]:
        """A and F times on one GPU type at RAPID's default sample steps."""
        hardware = self.gpu(name, hbm_scale)
        calculator = self.calculator(prompt, output, batch, hardware)
        saved = self.grouped_saving(hardware)
        profile = []
        for step in (0, output - 1):
            with redirect_stdout(self.log):
                ops, _ = calculator._build_decode_transformer_results(
                    batch_size=batch, total_seq_len=prompt + step + 1, use_moe_layer=True,
                )
            times = partition_decode_ops(ops)
            profile.append((step, replace(times, ffn_s=times.ffn_s - saved) if grouped else times))
        return tuple(profile)

    def grouped_saving(self, hardware) -> float:
        # RAPID launches each expert GEMM once per expert; a grouped kernel launches it once.
        return 2 * (self.model.model_config.num_experts - 1) * hardware.sw_config.kernel_launch_overhead

    def ffn_launches(self, prompt: int, batch: int) -> float:
        """Kernel launches RAPID charges to F per layer."""
        def ffn_s(hardware):
            with redirect_stdout(self.log):
                ops, _ = self.calculator(prompt, 1, batch, hardware)._build_decode_transformer_results(
                    batch_size=batch, total_seq_len=prompt + 1, use_moe_layer=True,
                )
            return partition_decode_ops(ops).ffn_s

        launch = self.hardware.sw_config.kernel_launch_overhead
        return (ffn_s(self.hardware) - ffn_s(self.gpu("A100", 1, 0.0))) / launch

    def prefill_launches(self, experts: int) -> float:
        """Kernel launches RAPID charges to one 1K-token prefill with this many experts."""
        m = self.model.model_config
        model = replace(self.model, model_config=replace(
            m, seq_len=1024, decode_len=0, global_batch_size=1, moe=replace(m.moe, num_experts=experts),
        ))

        def seconds(hardware):
            with redirect_stdout(self.log):
                return TimeCalculationLLMInference(hardware, model, "LLM", output_dir=str(self.scratch)).calc_time()[0]

        launch = self.hardware.sw_config.kernel_launch_overhead
        return (seconds(self.hardware) - seconds(self.gpu("A100", 1, 0.0))) / launch

    @cache
    def prefill_profile(self, prompt: int, batch: int, grouped: bool = False) -> tuple[float, int]:
        if grouped:
            seconds, peak = self.prefill_profile(prompt, batch)
            return seconds - self.layers * self.grouped_saving(self.hardware), peak
        calculator = self.calculator(prompt, 0, batch)
        with redirect_stdout(self.log):
            time_s, _ = calculator.calc_time()
        return time_s, math.ceil(calculator.memory_peak_gb * GIB)

    @cache
    def prefill_capacity(self, prompt: int) -> int:
        # Stock peak memory includes workspaces, so long prompts can lower this.
        low = 0
        high = min(self.chunk_limit, max(
            0, (self.capacity - self.reserve - self.full_weights) // (prompt * self.kv_per_token),
        ))
        while low < high:
            mid = (low + high + 1) // 2
            _, peak = self.prefill_profile(prompt, mid)
            if peak + self.reserve <= self.capacity:
                low = mid
            else:
                high = mid - 1
        return low

    @cache
    def max_batch(self, layout: Layout, prompt: int, output: int) -> int:
        cap = self.decode_capacity(prompt + output, bool(layout.attention))
        if not self.prefill_capacity(prompt):
            return 0
        if not layout.unified:
            return cap
        # A smaller prefill chunk can leave room for more resident KV.
        for batch in range(cap, 0, -1):
            if self.prefill_batch(prompt, batch, retain_kv=True) is not None:
                return batch
        return 0

    def decode_memory(self, context: int, split: bool) -> tuple[int, int, int, int]:
        """Return static and per-request decode memory of the two roles."""
        # Scores or logits, plus double-buffered A/F activations.
        a_scratch = max(4 * self.heads * context, 2 * self.model.model_config.vocab_size)
        a_scratch += 2 * self.activation_per_sequence
        m = self.model.model_config
        f_scratch = 6 * m.moe.top_k * m.moe.moe_intermediate_size + 2 * self.activation_per_sequence
        kv_bytes = self.kv_per_token * context
        if split:
            return self.a_weights, kv_bytes + a_scratch, self.f_weights, f_scratch
        return self.full_weights, kv_bytes + max(a_scratch, f_scratch), 0, 0

    def role_limits(self, context: int, reserve: int) -> tuple[int, int]:
        a, each_a, f, each_f = self.decode_memory(context, True)
        available = self.capacity - reserve
        return (available - a) // each_a, (available - f) // each_f

    def decode_capacity(self, context: int, split: bool) -> int:
        a, each_a, f, each_f = self.decode_memory(context, split)
        available = self.capacity - self.reserve
        return max(0, min((available - a) // each_a, (available - f) // each_f)
                   if split else (available - a) // each_a)

    @cache
    def decode_profile(self, prompt: int, output: int, batch: int,
                       grouped: bool = False) -> tuple[tuple[int, DecodeTimes], ...]:
        if grouped:
            saved = self.grouped_saving(self.hardware)
            return tuple((step, replace(t, ffn_s=t.ffn_s - saved))
                         for step, t in self.decode_profile(prompt, output, batch))
        calculator = self.calculator(prompt, output, batch)
        stride = max(32, output // 4)
        steps = sorted({0, output - 1, *range(stride - 1, output, stride)})
        profiles = []
        for step in steps:
            with redirect_stdout(self.log):
                ops, _ = calculator._build_decode_transformer_results(
                    batch_size=batch, total_seq_len=prompt + step + 1, use_moe_layer=True,
                )
            profiles.append((step, partition_decode_ops(ops)))
        return tuple(profiles)

    def prefill_batch(self, prompt: int, batch: int, *, retain_kv: bool,
                      grouped: bool = False) -> tuple[float, int, int] | None:
        largest_chunk = min(batch, self.prefill_capacity(prompt))
        kv_per_request = prompt * self.kv_per_token if retain_kv else 0
        for chunk in range(largest_chunk, 0, -1):
            full_chunks, remainder = divmod(batch, chunk)
            seconds, peak = self.prefill_profile(prompt, chunk, grouped)
            peak += (full_chunks - 1) * chunk * kv_per_request
            tail_seconds = 0
            if remainder:
                tail_seconds, tail_peak = self.prefill_profile(prompt, remainder, grouped)
                peak = max(peak, tail_peak + full_chunks * chunk * kv_per_request)
            if peak + self.reserve <= self.capacity:
                return seconds * full_chunks + tail_seconds, chunk, peak
        return None

    def evaluate(self, layout: Layout, prompt: int, output: int, link: Link,
                 mode: str = "serial", fixed_batch: int | None = None, grouped: bool = False) -> dict:
        split = bool(layout.attention)
        max_batch = self.max_batch(layout, prompt, output)
        batch = max_batch if fixed_batch is None else fixed_batch
        if not 1 <= batch <= max_batch:
            raise ValueError(f"{layout.name} batch {batch} exceeds limit {max_batch}")

        # Two microbatches split the resident batch within the same memory.
        chunks = (batch,)
        if mode == "two_microbatches":
            if not split or batch < 2:
                raise ValueError("Overlap requires P/A/F and at least two requests")
            chunks = (batch // 2, batch - batch // 2)
        elif mode not in ("serial", "ideal") or (mode == "ideal" and not split):
            raise ValueError(f"Unsupported layout and timing mode: {layout.name}, {mode}")

        transfers = [link.seconds(b * self.activation_per_sequence) if split else 0 for b in chunks]
        profiles = [self.decode_profile(prompt, output, b, grouped) for b in chunks]
        serial_first = profiles[0][0][1].step(self.layers, transfers[0])
        # Each microbatch takes one interval per token; add them.
        step_times = [
            (group[0][0], sum(t.step(self.layers, tc, mode != "serial")
                              for (_, t), tc in zip(group, transfers)))
            for group in zip(*profiles)
        ]
        decode_seconds = integrate(step_times)
        prefill = self.prefill_batch(prompt, batch, retain_kv=bool(layout.unified), grouped=grouped)
        if prefill is None:
            raise ValueError(f"{layout.name} cannot prefill batch {batch} at {prompt} tokens")
        prefill_s, prefill_chunk, prefill_peak = prefill
        kv_bytes = 0 if layout.unified else batch * prompt * self.kv_per_token
        # One message per request on the worker's link.
        kv_s = batch * link.seconds(prompt * self.kv_per_token) if kv_bytes else 0
        prefill_rate = (layout.unified or layout.prefill) * batch * output / prefill_s
        decode_rate = layout.lanes * batch * output / decode_seconds
        kv_rate = min(layout.prefill, layout.lanes) * batch * output / kv_s if kv_s else math.inf
        if layout.unified:
            e2e_rate = layout.unified * batch * output / (prefill_s + decode_seconds)
            bottleneck = "shared prefill + decode"
        else:
            bottleneck, e2e_rate = min(
                (("prefill", prefill_rate), ("decode", decode_rate), ("KV transfer", kv_rate)),
                key=lambda item: item[1],
            )
        a, each_a, f, each_f = self.decode_memory(prompt + output, split)
        return {
            "layout": layout.name, "mode": mode, "prompt": prompt, "output": output,
            "bandwidth_gb_s": link.gbps, "message_latency_us": link.alpha_us,
            "batch": batch, "max_batch": max_batch, "prefill_chunk": prefill_chunk,
            "decode_lanes": layout.lanes, "prefill_ms": prefill_s * 1000,
            "ttft_ms": (prefill_s + kv_s + serial_first) * 1000,
            "tpot_ms": decode_seconds / output * 1000,
            "decode_tokens_s": decode_rate, "end_to_end_tokens_s": e2e_rate,
            "bottleneck": bottleneck, "kv_bytes": kv_bytes, "kv_ms": kv_s * 1000,
            "af_roundtrip_ms": 2 * self.layers * sum(transfers) * 1000,
            "prefill_peak_gb": prefill_peak / 1e9,
            "decode_a_gb": (a + batch * each_a) / 1e9,
            "decode_f_gb": (f + batch * each_f) / 1e9 if split else 0,
        }

    @cache
    def stock_profile(self, prompt: int, output: int, batch: int):
        """Stock decode time and the A/F split at RAPID's own sample steps."""
        calculator = self.calculator(prompt, output, batch)
        with redirect_stdout(self.log):
            native, _, samples = calculator.calc_decode_time()
            profile = tuple(
                (sample, partition_decode_ops(calculator._build_decode_transformer_results(
                    batch_size=batch, total_seq_len=prompt + sample.step_id + 1, use_moe_layer=True,
                )[0]))
                for sample in samples
            )
        return native, profile

    def verify_stock(self, prompt: int, output: int, batch: int) -> dict:
        native, profile = self.stock_profile(prompt, output, batch)
        reconstructed = integrate([(s.step_id, t.step(self.layers)) for s, t in profile])
        sample_errors = [abs(t.step(self.layers) - s.execution_time) for s, t in profile]
        assert math.isclose(native, reconstructed, rel_tol=1e-10, abs_tol=1e-12)
        assert max(sample_errors) < 1e-10
        return {"prompt": prompt, "output": output, "batch": batch,
                "stock_decode_s": native, "reconstructed_s": reconstructed,
                "max_sample_error_s": max(sample_errors)}

    def course_baseline(self) -> list[dict]:
        """The handout's required evaluation: one A GPU and one F GPU."""
        m = self.model.model_config
        batch, prompt = m.global_batch_size, self.settings["prompt_len"]
        link = Link(self.settings["link_bandwidth_gb_s"], self.settings["link_latency_us"])
        tc = link.seconds(batch * self.activation_per_sequence)
        prefill_s, prefill_peak = self.prefill_profile(prompt, batch)
        rows = []
        for output in self.settings["output_lens"]:
            native, profile = self.stock_profile(prompt, output, batch)
            steps = [(s.step_id, t) for s, t in profile]
            serial = integrate([(i, t.step(self.layers, tc)) for i, t in steps])
            ideal = integrate([(i, t.step(self.layers, tc, overlap=True)) for i, t in steps])
            first = steps[0][1]
            a_max, f_max = self.role_limits(prompt + output, 0)
            a_reserve, f_reserve = self.role_limits(prompt + output, self.reserve)
            rows.append({
                "batch": batch, "prompt": prompt, "output": output,
                "bandwidth_gb_s": link.gbps, "message_latency_us": link.alpha_us,
                "stock_ms_per_token": native / output * 1000,
                "serial_ms_per_token": serial / output * 1000,
                "ideal_ms_per_token": ideal / output * 1000,
                "attention_ms_per_layer": first.attention_s * 1000,
                "ffn_ms_per_layer": first.ffn_s * 1000,
                "transfer_ms_one_way": tc * 1000,
                "head_ms_per_step": first.head_s * 1000,
                "max_batch_a": a_max, "max_batch_f": f_max,
                "max_batch_a_with_reserve": a_reserve, "max_batch_f_with_reserve": f_reserve,
                "a_weight_gb": self.a_weights / 1e9, "f_weight_gb": self.f_weights / 1e9,
                "stock_prefill_s": prefill_s, "stock_prefill_peak_gib": prefill_peak / GIB,
            })
        return rows

    def split_hardware(self, a_gpu: str, f_gpu: str, f_hbm_scale: float, grouped: bool,
                       prompt: int, output: int, batch: int) -> list[tuple[int, DecodeTimes]]:
        a = self.gpu_profile(a_gpu, 1, prompt, output, batch)
        f = self.gpu_profile(f_gpu, f_hbm_scale, prompt, output, batch, grouped)
        return [(step, replace(ta, ffn_s=tf.ffn_s)) for (step, ta), (_, tf) in zip(a, f)]

    def af_timing(self, steps: list[tuple[int, DecodeTimes]], output: int, tc: float) -> dict:
        def per_token(values):
            return integrate(list(values)) / output

        a = per_token((i, t.attention_s) for i, t in steps)
        f = per_token((i, t.ffn_s) for i, t in steps)
        return {
            "avg_attention_ms_per_layer": a * 1000, "avg_ffn_ms_per_layer": f * 1000,
            "transfer_ms_one_way": tc * 1000,
            "serial_ms_per_token": per_token((i, t.step(self.layers, tc)) for i, t in steps) * 1000,
            "ideal_ms_per_token": per_token((i, t.step(self.layers, tc, overlap=True)) for i, t in steps) * 1000,
            "ideal_limit": max((a, "attention"), (f, "FFN"), (tc, "link"))[1],
        }

    def hardware_whatif(self) -> list[dict]:
        """Required evaluation with other GPUs or memory bandwidth for A and F."""
        batch, prompt = self.model.model_config.global_batch_size, self.settings["prompt_len"]
        link = Link(self.settings["link_bandwidth_gb_s"], self.settings["link_latency_us"])
        tc = link.seconds(batch * self.activation_per_sequence)
        rows = []
        for output, a_gpu, (f_gpu, scale), grouped in product(
                self.settings["output_lens"], GPUS, (("A100", 1), ("H100", 1), ("A100", 2), ("A100", 4)),
                (False, True)):
            steps = self.split_hardware(a_gpu, f_gpu, scale, grouped, prompt, output, batch)
            rows.append({
                "batch": batch, "prompt": prompt, "output": output, "a_gpu": a_gpu, "f_gpu": f_gpu,
                "f_hbm_scale": scale, "f_kernels": "grouped" if grouped else "per-expert",
                **self.af_timing(steps, output, tc),
            })
        return rows

    def batch_whatif(self) -> tuple[list[dict], dict]:
        """Batch sweep at the course prompt and link, A and F on the same GPU."""
        prompt, output = self.settings["prompt_len"], max(self.settings["output_lens"])
        link = Link(self.settings["link_bandwidth_gb_s"], self.settings["link_latency_us"])
        a_max, _ = self.role_limits(prompt + output, 0)

        def timing(gpu, grouped, batch):
            steps = self.split_hardware(gpu, gpu, 1, grouped, prompt, output, batch)
            return self.af_timing(steps, output, link.seconds(batch * self.activation_per_sequence))

        rows, attention_bound = [], {}
        for gpu, grouped in product(GPUS, (False, True)):
            kernels = "grouped" if grouped else "per-expert"
            for batch in (1, 8, 16, 32, 64, 128, 192, 256, a_max):
                row = timing(gpu, grouped, batch)
                rows.append({"gpu": gpu, "f_kernels": kernels, "batch": batch, "prompt": prompt,
                             "output": output, **row,
                             "ideal_tokens_s": 1000 * batch / row["ideal_ms_per_token"]})
            # Smallest batch where A is at least as slow as F.
            low, high = 1, a_max
            if timing(gpu, grouped, high)["ideal_limit"] != "attention":
                attention_bound[f"{gpu} {kernels}"] = None
                continue
            while low < high:
                mid = (low + high) // 2
                if timing(gpu, grouped, mid)["ideal_limit"] == "attention":
                    high = mid
                else:
                    low = mid + 1
            attention_bound[f"{gpu} {kernels}"] = low
        return rows, attention_bound


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rapid-project1-") as scratch, \
            (output / "rapid_trace.log").open("w", encoding="utf-8") as log:
        model = ProjectModel(Path(scratch))
        model.log = log
        stock = [model.verify_stock(s, o, b) for s, o, b in
                 ((1024, 32, 1), (32768, 128, 4), (2048, 128, 32), (2048, 256, 32))]
        baseline = model.course_baseline()
        write_csv(output / "course_baseline.csv", baseline)
        write_csv(output / "hardware_whatif.csv", model.hardware_whatif())
        batch_rows, attention_bound = model.batch_whatif()
        write_csv(output / "batch_whatif.csv", batch_rows)
        assert model.kv_per_token * 1024 == 96 * 1024**2
        assert 2 * model.layers * 64 * model.activation_per_sequence == 24 * 1024**2
        af_step_ms = {b: 2 * model.layers * Link(100, 5).seconds(b * model.activation_per_sequence) * 1e3
                      for b in (1, 64)}
        assert math.isclose(af_step_ms[64], 0.73165824, rel_tol=1e-10)
        rows, fixed = [], []
        matched_batch = min(4, *(model.max_batch(layout, s, o)
                                for s, o, layout in product((1024, 32768), (32, 128), LAYOUTS)))
        for prompt, generation in product((1024, 32768), (32, 128)):
            print(f"Running prompt={prompt}, output={generation}", flush=True)
            for bw, alpha in product((25, 400), (1, 20)):
                link = Link(bw, alpha)
                for layout in LAYOUTS:
                    modes = ("serial", "ideal", "two_microbatches") if layout.attention else ("serial",)
                    for mode in modes:
                        rows.append(model.evaluate(layout, prompt, generation, link, mode))
                        if mode != "two_microbatches" or matched_batch >= 2:
                            fixed.append(model.evaluate(layout, prompt, generation, link, mode,
                                                        fixed_batch=matched_batch))
        write_csv(output / "course_sweep.csv", rows)
        write_csv(output / "matched_batch.csv", fixed)
        # Output-length sweep on the fast link.
        long = [model.evaluate(layout, prompt, generation, Link(400, 1), mode)
                for prompt, generation, layout in product((1024, 32768), (32, 128, 512, 2048), LAYOUTS)
                for mode in (("serial", "ideal", "two_microbatches") if layout.attention else ("serial",))]
        write_csv(output / "output_length_ablation.csv", long)
        fabric = [model.evaluate(LAYOUTS[-1], prompt, 128, Link(bw, alpha), mode)
                  for prompt, bw, alpha, mode in product(
                      (1024, 32768), (25, 100, 400), (1, 5, 20, 80),
                      ("serial", "ideal", "two_microbatches"))]
        write_csv(output / "fabric_ablation.csv", fabric)
        # Bandwidth sweep for a workload where serial P/A/F can win.
        reference_rate = model.evaluate(LAYOUTS[0], 1024, 512, Link(400, 20))["end_to_end_tokens_s"]
        fabric_crossover = [
            model.evaluate(LAYOUTS[-1], 1024, 512, Link(bw, 20), "serial")
            for bw in (0.5, 1, 2, 5, 10, 25, 100, 400)
        ]
        write_csv(output / "fabric_crossover.csv", fabric_crossover)
        assert fabric_crossover[0]["end_to_end_tokens_s"] < reference_rate
        assert fabric_crossover[-1]["end_to_end_tokens_s"] > reference_rate

        def break_even(reference, grouped=False):
            low, high = 0.5, 400.0
            for _ in range(36):
                mid = (low + high) / 2
                result = model.evaluate(LAYOUTS[-1], 1024, 512, Link(mid, 20), "serial", grouped=grouped)
                if result["end_to_end_tokens_s"] < reference:
                    low = mid
                else:
                    high = mid
            return (low + high) / 2

        # Eight-GPU studies with grouped expert kernels.
        grouped = [
            {"study": "sweep", **model.evaluate(layout, prompt, generation, Link(bw, alpha), mode, grouped=True)}
            for prompt, generation, bw, alpha in product((1024, 32768), (32, 128), (25, 400), (1, 20))
            for layout in LAYOUTS
            for mode in (("serial", "ideal", "two_microbatches") if layout.attention else ("serial",))
        ]
        grouped += [
            {"study": "output_length", **model.evaluate(layout, 32768, generation, Link(400, 1), grouped=True)}
            for generation, layout in product((32, 128, 512, 2048), LAYOUTS)
        ]
        grouped_crossover = [
            {"study": "fabric_crossover", **model.evaluate(layout, 1024, 512, Link(bw, 20), grouped=True)}
            for layout, bw in ((LAYOUTS[0], 400), *((LAYOUTS[-1], bw) for bw in (0.5, 1, 2, 5, 10, 25, 100, 400)))
        ]
        grouped += grouped_crossover
        write_csv(output / "grouped_kernel_check.csv", grouped)

        def unified_wins(results):
            cases = {}
            for r in results:
                key = (r["prompt"], r["output"], r["bandwidth_gb_s"], r["message_latency_us"])
                cases.setdefault(key, {})[r["layout"], r["mode"]] = r["end_to_end_tokens_s"]
            return sum(max(c, key=c.get)[0] == "Unified" for c in cases.values())

        grouped_reference = grouped_crossover[0]["end_to_end_tokens_s"]
        grouped_break_even = None
        if max(r["end_to_end_tokens_s"] for r in grouped_crossover[1:]) > grouped_reference:
            grouped_break_even = break_even(grouped_reference, grouped=True)
        a, each_a, _, _ = model.decode_memory(32768 + 128, True)
        assumptions = {
            "capacity_bytes": model.capacity, "runtime_reserve_bytes": model.reserve,
            "attention_weight_bytes": model.a_weights, "ffn_weight_bytes": model.f_weights,
            "full_weight_bytes": model.full_weights, "kv_bytes_per_context_token": model.kv_per_token,
            "af_transfer_ms_per_step_100gb_s_5us": af_step_ms,
            "ffn_kernel_launches_per_layer": model.ffn_launches(2048, 32),
            "prefill_launches_by_experts": {e: model.prefill_launches(e) for e in (128, 64)},
            "attention_bound_from_batch": attention_bound,
            "prefill_chunk_limit": model.chunk_limit, "matched_batch": matched_batch,
            "prefill_max_chunks": {s: model.prefill_capacity(s) for s in (1024, 32768)},
            "colocation_checks": stock, "course_rows": len(rows), "matched_batch_rows": len(fixed),
            "output_ablation_rows": len(long), "fabric_ablation_rows": len(fabric),
            "serial_paf_break_even_gb_s": break_even(reference_rate),
            "crossover_unified_tokens_s": reference_rate,
            "unified_wins_of_16": {"per-expert": unified_wins(rows),
                                   "grouped": unified_wins([r for r in grouped if r["study"] == "sweep"])},
            "grouped_serial_paf_break_even_gb_s": grouped_break_even,
            "grouped_crossover_unified_tokens_s": grouped_reference,
            "a_gib_with_reserve_32k_prompt_128_output": {
                b: (a + b * each_a + model.reserve) / GIB for b in (25, 26)},
        }
        (output / "model_checks.json").write_text(json.dumps(assumptions, indent=2) + "\n")
        print(json.dumps(assumptions, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    run(parser.parse_args().output.resolve())
