"""Check inference timing and communication against published measurements."""

import argparse
from contextlib import redirect_stdout
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean
import tempfile

import config
from inference_timing import TimeCalculationLLMInference
from project1_disaggregation import Link, ProjectModel, ROOT, integrate, partition_decode_ops, write_csv

# All nine A100 SXM rows from Koyeb's Llama-3.1-8B hardware benchmark.
# Fields are batch size, total input tokens, total output tokens, wall-clock
# seconds. Derive output throughput from the same reported token count
# and elapsed time for all nine cases.
KOYEB_SOURCE = "https://www.koyeb.com/docs/hardware/gpu-benchmarks#llama-31-8b-instruct"
PUBLISHED_CASES = (
    (1, 512, 512, 6.16),
    (8, 4096, 4096, 6.81),
    (32, 16384, 16384, 9.19),
    (1, 1024, 1024, 12.29),
    (8, 8192, 8192, 13.71),
    (32, 32768, 32768, 19.78),
    (1, 4096, 1024, 12.69),
    (8, 32768, 8192, 16.92),
    (32, 131072, 32768, 36.22),
)

# Blue median-latency series from MegaScale-Infer v4 Fig. 11(a). Read the
# 13 vector marker coordinates on PDF page 14 and round to the nearest µs.
# The log axis has y=161.8736725 pt at 1 µs and y=148.4953352 pt at 10 µs.
M2N_MEDIAN = (
    (2, 28), (4, 28), (8, 30), (16, 32), (32, 40), (64, 51), (128, 73),
    (256, 116), (512, 201), (1024, 373), (2048, 709), (4096, 1398), (8192, 2770),
)


def validate_link(output: Path) -> dict:
    # The paper reports bytes per sender/receiver pair in an 8x8 test.
    # Convert to bytes sent per NIC. Fit only the first and last points.
    payload = lambda kib: 8 * kib * 1024
    x0, y0 = M2N_MEDIAN[0]
    x1, y1 = M2N_MEDIAN[-1]
    bandwidth = (payload(x1) - payload(x0)) / ((y1 - y0) * 1e-6) / 1e9
    alpha = y0 - payload(x0) / (bandwidth * 1e3)
    link = Link(bandwidth, alpha)
    rows = []
    for index, (kib, measured) in enumerate(M2N_MEDIAN):
        modeled = link.seconds(payload(kib)) * 1e6
        rows.append({
            "kib_per_peer": kib, "bytes_per_sender": payload(kib), "published_us_approx": measured,
            "modeled_us": modeled, "signed_error_pct": 100 * (modeled / measured - 1),
            "fit_point": index in (0, len(M2N_MEDIAN) - 1),
        })
    write_csv(output / "megascalelink_validation.csv", rows)
    held_out_errors = [abs(row["signed_error_pct"]) for row in rows if not row["fit_point"]]
    return {
        "source": "https://arxiv.org/pdf/2504.02263v4#page=14",
        "scope": "Figure 11(a) blue median markers, 8 senders x 8 receivers, 200 Gb/s per NIC",
        "fitted_bandwidth_gb_s": bandwidth, "fitted_alpha_us": alpha,
        "heldout_cases": len(held_out_errors),
        "heldout_mape_pct": mean(held_out_errors),
        "note": "Median points digitized from the vector figure, rounded to the nearest microsecond.",
    }


def validate(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    base = config.parse_config(ROOT / "configs/model-config/course_project/Llama3.1-8B_inf.yaml", "LLM")
    results = []
    with tempfile.TemporaryDirectory(prefix="rapid-published-") as scratch, \
            (output / "published_trace.log").open("w", encoding="utf-8") as log:
        hardware = ProjectModel(Path(scratch)).hardware
        for batch, input_total, output_total, elapsed in PUBLISHED_CASES:
            prompt, tokens = input_total // batch, output_total // batch
            measured = output_total / elapsed
            model = replace(base, model_config=replace(
                base.model_config, seq_len=prompt + tokens, decode_len=tokens, global_batch_size=batch,
            ))
            calculator = TimeCalculationLLMInference(hardware, model, "LLM", output_dir=scratch)
            # Koyeb measures output tokens over the entire run, including
            # prompt processing. Represent each request by the batch mean.
            prefill_model = replace(model, model_config=replace(
                model.model_config, seq_len=prompt, decode_len=0,
            ))
            profile = []
            with redirect_stdout(log):
                prefill = TimeCalculationLLMInference(hardware, prefill_model, "LLM", output_dir=scratch)
                prefill_s, _ = prefill.calc_time()
                for step in sorted({0, tokens - 1, *range(31, tokens, 32)}):
                    ops, _ = calculator._build_decode_transformer_results(
                        batch_size=batch, total_seq_len=prompt + step + 1, use_moe_layer=False,
                    )
                    profile.append((step, partition_decode_ops(ops).step(model.model_config.num_layers)))
            decode_s = integrate(profile)
            modeled = output_total / (prefill_s + decode_s)
            row = {
                "prompt": prompt, "output": tokens, "batch": batch,
                "published_input_tokens": input_total, "published_output_tokens": output_total,
                "published_wall_s": elapsed, "modeled_prefill_s": prefill_s, "modeled_decode_s": decode_s,
                "published_tokens_s": measured, "modeled_tokens_s": modeled,
                "signed_error_pct": 100 * (modeled / measured - 1),
            }
            print(row, flush=True)
            results.append(row)
    write_csv(output / "koyeb_validation.csv", results)
    summary = {
        "model": "Llama-3.1-8B Instruct", "hardware": "Single A100 SXM",
        "cases": len(results), "mape_pct": mean(abs(r["signed_error_pct"]) for r in results),
        "max_abs_error_pct": max(abs(r["signed_error_pct"]) for r in results),
        "benchmark": KOYEB_SOURCE,
        "scope": "Single-GPU output throughput over prefill and decode. RAPID models a synchronous batch "
                 "at the published lengths. The measured rate is published output tokens per wall-clock second.",
        "link_validation": validate_link(output),
    }
    (output / "published_validation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    validate(parser.parse_args().output.resolve())
