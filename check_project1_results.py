"""Recompute and check every saved Project 1 result."""

import argparse
import csv
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean


def verify(folder: Path) -> None:
    def read(name):
        with (folder / name).open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    assumptions = json.loads((folder / "model_checks.json").read_text())
    scenarios = set(product((1024, 32768), (32, 128), (25, 400), (1, 20)))
    placements = {("Unified", "serial"), ("P/D", "serial"), ("P/A/F", "serial"),
                  ("P/A/F", "ideal"), ("P/A/F", "two_microbatches")}
    unit = lambda row: tuple(int(row[k]) for k in
                            ("prompt", "output", "bandwidth_gb_s", "message_latency_us"))
    rows = read("course_sweep.csv")
    fixed = read("matched_batch.csv")
    expected = {(c, l, m) for c in scenarios for l, m in placements}
    assert len(rows) == len(fixed) == len(expected) == 80
    for data in (rows, fixed):
        assert {(unit(r), r["layout"], r["mode"]) for r in data} == expected
    assert all(int(r["batch"]) == int(r["max_batch"]) for r in rows)
    assert {int(r["batch"]) for r in fixed} == {assumptions["matched_batch"]}
    memory_limit = (assumptions["capacity_bytes"] - assumptions["runtime_reserve_bytes"]) / 1e9
    for row in rows + fixed:
        p, o, bw, alpha = unit(row)
        batch = int(row["batch"])
        assert 1 <= batch <= int(row["max_batch"])
        assert all(0 <= float(row[k]) <= memory_limit + 1e-8 for k in
                   ("prefill_peak_gb", "decode_a_gb", "decode_f_gb"))
        assert float(row["ttft_ms"]) >= float(row["prefill_ms"])
        assert math.isclose(float(row["decode_tokens_s"]),
                            1000 * int(row["decode_lanes"]) * batch / float(row["tpot_ms"]))
        prefill_ms = float(row["prefill_ms"])
        decode_ms = o * float(row["tpot_ms"])
        if row["layout"] == "Unified":
            assert float(row["kv_ms"]) == 0
            expected_rate = 8000 * batch * o / (prefill_ms + decode_ms)
        else:
            payload = p * assumptions["kv_bytes_per_context_token"]
            assert int(row["kv_bytes"]) == batch * payload
            transfer_ms = batch * (alpha / 1000 + payload / (bw * 1e6))
            assert math.isclose(float(row["kv_ms"]), transfer_ms)
            expected_rate = 1000 * batch * o * min(
                2 / prefill_ms, 2 / transfer_ms, int(row["decode_lanes"]) / decode_ms,
            )
        assert math.isclose(float(row["end_to_end_tokens_s"]), expected_rate)
        if row["layout"] != "P/A/F":
            assert float(row["af_roundtrip_ms"]) == 0
        else:
            messages = 2 if row["mode"] == "two_microbatches" else 1
            # 48 layers, two directions, 2,048 BF16 values per sequence.
            roundtrip_ms = 96 * (messages * alpha / 1000 + batch * 4096 / (bw * 1e6))
            assert math.isclose(float(row["af_roundtrip_ms"]), roundtrip_ms)
    for c in scenarios:
        group = {(r["layout"], r["mode"]): r for r in rows if unit(r) == c}
        assert float(group["P/A/F", "ideal"]["tpot_ms"]) <= float(group["P/A/F", "serial"]["tpot_ms"])
    for item in assumptions["colocation_checks"]:
        assert math.isclose(item["stock_decode_s"], item["reconstructed_s"], rel_tol=1e-10)
        assert item["max_sample_error_s"] < 1e-10
    validation = json.loads((folder / "published_validation.json").read_text())
    koyeb = read("koyeb_validation.csv")
    assert len(koyeb) == validation["cases"] == 9
    for row in koyeb:
        tokens = int(row["published_output_tokens"])
        wall = float(row["modeled_prefill_s"]) + float(row["modeled_decode_s"])
        modeled = float(row["modeled_tokens_s"])
        published = float(row["published_tokens_s"])
        assert math.isclose(modeled, tokens / wall)
        assert math.isclose(published, tokens / float(row["published_wall_s"]))
        assert math.isclose(float(row["signed_error_pct"]), 100 * (modeled / published - 1))
    errors = [abs(float(row["signed_error_pct"])) for row in koyeb]
    assert math.isclose(validation["mape_pct"], mean(errors))
    assert math.isclose(validation["max_abs_error_pct"], max(errors))
    link = read("megascalelink_validation.csv")
    assert [int(row["kib_per_peer"]) for row in link] == [2**i for i in range(1, 14)]
    assert [row["fit_point"] for row in link] == ["True", *(["False"] * 11), "True"]
    link_summary = validation["link_validation"]
    for row in link:
        payload = 8 * 1024 * int(row["kib_per_peer"])
        assert int(row["bytes_per_sender"]) == payload
        modeled_us = link_summary["fitted_alpha_us"] + payload / (1000 * link_summary["fitted_bandwidth_gb_s"])
        assert math.isclose(float(row["modeled_us"]), modeled_us)
        measured_us = float(row["published_us_approx"])
        assert math.isclose(float(row["signed_error_pct"]), 100 * (modeled_us / measured_us - 1),
                            abs_tol=1e-10)
        if row["fit_point"] == "True":
            assert math.isclose(measured_us, modeled_us)
    heldout = [abs(float(row["signed_error_pct"])) for row in link if row["fit_point"] == "False"]
    assert link_summary["heldout_cases"] == len(heldout)
    assert math.isclose(link_summary["heldout_mape_pct"], mean(heldout))
    assert len(read("output_length_ablation.csv")) == 40
    assert len(read("fabric_ablation.csv")) == 72
    cross = read("fabric_crossover.csv")
    assert len(cross) == 8
    assert float(cross[0]["end_to_end_tokens_s"]) < assumptions["crossover_unified_tokens_s"]
    assert float(cross[-1]["end_to_end_tokens_s"]) > assumptions["crossover_unified_tokens_s"]
    baseline = read("course_baseline.csv")
    assert sorted(int(r["output"]) for r in baseline) == [128, 256]
    for row in baseline:
        batch, prompt = int(row["batch"]), int(row["prompt"])
        assert (batch, prompt) == (32, 2048)
        bw, alpha = float(row["bandwidth_gb_s"]), float(row["message_latency_us"])
        assert (bw, alpha) == (100, 5)
        transfer_ms = alpha / 1000 + batch * 4096 / (bw * 1e6)
        assert math.isclose(float(row["transfer_ms_one_way"]), transfer_ms)
        stock, serial, ideal = (float(row[k]) for k in
                                ("stock_ms_per_token", "serial_ms_per_token", "ideal_ms_per_token"))
        assert math.isclose(serial - stock, 96 * transfer_ms, rel_tol=1e-6)
        assert ideal < serial
        stage_ms = max(float(row["attention_ms_per_layer"]), float(row["ffn_ms_per_layer"]), transfer_ms)
        assert math.isclose(ideal, 48 * stage_ms + float(row["head_ms_per_step"]), rel_tol=1e-3)
        assert int(row["max_batch_a_with_reserve"]) <= int(row["max_batch_a"])
        assert int(row["max_batch_f_with_reserve"]) <= int(row["max_batch_f"])
        weights = (float(row["a_weight_gb"]) + float(row["f_weight_gb"])) * 1e9
        assert math.isclose(weights, assumptions["full_weight_bytes"])
    assert int(baseline[0]["max_batch_a"]) > int(baseline[1]["max_batch_a"])
    assert {(c["prompt"], c["output"], c["batch"]) for c in assumptions["colocation_checks"]} >= {
        (2048, int(r["output"]), 32) for r in baseline}
    for batch, ms in assumptions["af_transfer_ms_per_step_100gb_s_5us"].items():
        assert math.isclose(ms, 96 * (5 / 1000 + int(batch) * 4096 / 100e6))
    launches = assumptions["ffn_kernel_launches_per_layer"]
    assert 2 * 128 <= round(launches) and math.isclose(launches, round(launches))
    prefill_launches = assumptions["prefill_launches_by_experts"]
    assert math.isclose(prefill_launches["128"] - prefill_launches["64"], 48 * 2 * 64)
    grouped_saving_ms = 2 * 127 * 9e-3
    whatif = read("hardware_whatif.csv")
    key = lambda r: (int(r["output"]), r["a_gpu"], r["f_gpu"], float(r["f_hbm_scale"]), r["f_kernels"])
    f_options = (("A100", 1.0), ("H100", 1.0), ("A100", 2.0), ("A100", 4.0))
    assert len(whatif) == 32 and {key(r) for r in whatif} == {
        (o, a, f, s, k) for o, a, (f, s), k in
        product((128, 256), ("A100", "H100"), f_options, ("per-expert", "grouped"))}
    by_key = {key(r): r for r in whatif}
    for row in whatif:
        assert (int(row["batch"]), int(row["prompt"])) == (32, 2048)
        transfer_ms = 5 / 1000 + 32 * 4096 / 100e6
        assert math.isclose(float(row["transfer_ms_one_way"]), transfer_ms)
        a, f = float(row["avg_attention_ms_per_layer"]), float(row["avg_ffn_ms_per_layer"])
        serial, ideal = float(row["serial_ms_per_token"]), float(row["ideal_ms_per_token"])
        assert row["ideal_limit"] == "FFN" and f > a
        assert math.isclose(serial - ideal, 48 * (a + 2 * transfer_ms), rel_tol=1e-9)
        output, a_gpu, f_gpu, scale, kernels = key(row)
        assert math.isclose(a, float(by_key[output, a_gpu, "A100", 1, "per-expert"]["avg_attention_ms_per_layer"]))
        if kernels == "grouped":
            stock = by_key[output, a_gpu, f_gpu, scale, "per-expert"]
            assert math.isclose(float(stock["avg_ffn_ms_per_layer"]) - f, grouped_saving_ms, rel_tol=1e-9)
    for row in baseline:
        same = by_key[int(row["output"]), "A100", "A100", 1, "per-expert"]
        for column in ("serial_ms_per_token", "ideal_ms_per_token"):
            assert math.isclose(float(same[column]), float(row[column]), rel_tol=1e-10)
    sweep = read("batch_whatif.csv")
    assert len(sweep) == 36
    bounds = assumptions["attention_bound_from_batch"]
    assert bounds["A100 per-expert"] is None and bounds["H100 per-expert"] is None
    for row in sweep:
        batch = int(row["batch"])
        a, f = float(row["avg_attention_ms_per_layer"]), float(row["avg_ffn_ms_per_layer"])
        ideal = float(row["ideal_ms_per_token"])
        assert ideal <= float(row["serial_ms_per_token"])
        assert math.isclose(float(row["ideal_tokens_s"]), 1000 * batch / ideal)
        assert row["ideal_limit"] == ("attention" if a >= f else "FFN")
        bound = bounds[f"{row['gpu']} {row['f_kernels']}"]
        assert (row["ideal_limit"] == "attention") == (bound is not None and batch >= bound)
        if (row["gpu"], row["f_kernels"], batch) == ("A100", "per-expert", 32):
            assert math.isclose(ideal, float(baseline[1]["ideal_ms_per_token"]), rel_tol=1e-10)
    grouped = read("grouped_kernel_check.csv")
    studies = [r["study"] for r in grouped]
    assert [studies.count(s) for s in ("sweep", "output_length", "fabric_crossover")] == [80, 12, 9]
    case = lambda r: (int(r["prompt"]), int(r["output"]), float(r["bandwidth_gb_s"]),
                      float(r["message_latency_us"]), r["layout"], r["mode"])
    stock = {case(r): r for r in rows + read("output_length_ablation.csv") + read("fabric_crossover.csv")}
    for row in grouped:
        if case(row) not in stock:
            assert case(row) == (1024, 512, 400, 20, "Unified", "serial")
            assert float(row["end_to_end_tokens_s"]) > assumptions["crossover_unified_tokens_s"]
            continue
        same = stock[case(row)]
        batch, chunk = int(row["batch"]), int(row["prefill_chunk"])
        assert (batch, chunk) == (int(same["batch"]), int(same["prefill_chunk"]))
        calls = math.ceil(batch / chunk)
        assert math.isclose(float(same["prefill_ms"]) - float(row["prefill_ms"]),
                            calls * 48 * grouped_saving_ms, rel_tol=1e-9)
        assert float(row["tpot_ms"]) < float(same["tpot_ms"])
        assert float(row["end_to_end_tokens_s"]) >= float(same["end_to_end_tokens_s"])

    def unified_wins(data):
        cases = {}
        for r in data:
            cases.setdefault(case(r)[:4], {})[r["layout"], r["mode"]] = float(r["end_to_end_tokens_s"])
        return sum(max(c, key=c.get)[0] == "Unified" for c in cases.values())

    assert assumptions["unified_wins_of_16"] == {
        "per-expert": unified_wins(rows), "grouped": unified_wins([r for r in grouped if r["study"] == "sweep"])}
    crossover = [r for r in grouped if r["study"] == "fabric_crossover"]
    reference = float(crossover[0]["end_to_end_tokens_s"])
    assert crossover[0]["layout"] == "Unified"
    assert math.isclose(reference, assumptions["grouped_crossover_unified_tokens_s"])
    best_paf = max(float(r["end_to_end_tokens_s"]) for r in crossover[1:])
    assert (assumptions["grouped_serial_paf_break_even_gb_s"] is None) == (best_paf < reference)
    gib = assumptions["a_gib_with_reserve_32k_prompt_128_output"]
    assert gib["25"] <= 80 < gib["26"]
    paf_32k = next(r for r in rows if case(r) == (32768, 128, 400, 1, "P/A/F", "serial"))
    assert int(paf_32k["batch"]) == 25
    assert math.isclose(gib["25"], (float(paf_32k["decode_a_gb"]) * 1e9 + assumptions["runtime_reserve_bytes"]) / 2**30)
    assert (gib["26"] - gib["25"]) * 2**30 > 32896 * assumptions["kv_bytes_per_context_token"]
    for chart in ("bandwidth_break_even.png", "output_length.png"):
        assert (folder / "figures" / chart).stat().st_size > 0
    print("PASS: required batch-32 evaluation, hardware and batch what-ifs, grouped-kernel check, 16 course cases, "
          "80 max-batch and 80 matched-batch rows, memory and transfer accounting, stock checks and "
          "published comparisons.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder)
