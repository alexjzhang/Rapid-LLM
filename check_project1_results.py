"""Verify the saved Project 1 factorial, memory accounting and published checks."""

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
    print("PASS: required batch-32 evaluation, 16 course cases, 80 max-batch and 80 matched-batch rows, "
          "memory and transfer accounting, stock checks and published comparisons.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder)
