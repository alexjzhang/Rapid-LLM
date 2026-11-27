# ECE 201C Project 1: Prefill, attention and FFN disaggregation

Omri Steinberg-Tatman and Alex Zhang

We model decode attention and the feed-forward experts of a BF16 Qwen3-30B-A3B-shaped model on separate GPUs. First we run the course's required evaluation on one attention GPU and one FFN GPU. Then we compare three deployments on eight identical A100s. Everything uses the analytical backend on the `course` branch of [RAPID-LLM](https://github.com/gkarfakis19/Rapid-LLM/tree/course), with the course A100 config `configs/hardware-config/course_project/a100_80GB_1gpu.yaml` unchanged.

## Reproduce the results

Set up the environment as described in `README.md` (Python 3.12), then run from the repository root:

```sh
python reproduce.py
```

This takes about five minutes on a laptop CPU. It runs `project1_disaggregation.py` (required evaluation and case studies), `validate_project1.py` (published benchmarks) and `check_project1_results.py` (recomputes every saved metric), and writes everything to `results/`. The files in `results/` come from this command.

All project settings are in `configs/model-config/course_project/qwen3_30b_a3b_afd.yaml`. It is the course Qwen3 config with batch 32 and a `project_param.afd` block for the prompt and output lengths, the A/F link, the memory reserve and the prefill chunk limit.

## Model and assumptions

- **Worker placement.** Unified uses eight full workers. P/D uses two full prefill workers and six full decode workers. P/A/F uses two full prefill workers and three pairs of attention and FFN workers. Each worker replicates its role's parameters. P/A/F does not pool expert weights across F workers.
- **Operation timing.** `project1_disaggregation.py` takes the per-layer decode operations from RAPID's `_build_decode_transformer_results` and uses stock prefill timing and peak prefill memory. A owns QKV, attention, output projection and the first residual normalization. F owns router, expert GEMMs, gating and the second residual normalization. A runs the vocabulary head once per step. A plus F equals RAPID's `transformer_time_f` for every layer. Stock RAPID pads routed assignments across all 128 experts, which can overstate FFN work at small batches.
- **Capacity.** The course A100 has 80 GiB. The model counts about 61.06 GB of weights, of which 3.06 GB live on A and 58.01 GB on F. Each cached context token consumes 96 KiB. Decode checks peak context `prompt + output`, scratch for scores or logits, expert intermediates and handoff buffers. The required evaluation reports the largest batch with no headroom and with a 1 GiB per-GPU reserve. The eight-GPU sweep always keeps the 1 GiB reserve. P uses RAPID's peak memory with up to four requests per prefill call. Unified retains KV from completed chunks, so it checks each allowed chunk size and chooses the largest that fits the maximum resident batch. Separate P workers release the KV after handoff.
- **Transfers.** Each request sends prompt KV once from P to decode. Each A/F pair sends a BF16 hidden vector per request in each direction at every layer. Each message costs `alpha + bytes / bandwidth`. The model uses one effective link per worker, charges each prompt message separately, and assumes independent stage resources for sustained throughput. The one-way link interval in the ideal overlap bound assumes full duplex.
- **Latency.** Serial decode costs `L * (tA + tF + 2 * tc) + head` per step. The ideal overlap interval costs `L * max(tA, tF, tc) + head`. The ideal case treats the full-batch interval as a bound. The two-microbatch sensitivity check partitions the resident batch, uses the ideal interval for each half and sums the intervals to give per-request cadence. Both halves' KV fits in the same memory budget. TTFT is prefill of the full batch, plus prompt transfer and the first serial decode step. For two microbatches the first half's serial step gives the first token. The required evaluation integrates at RAPID's own decode sample steps, so its stock column is RAPID's decode time. The eight-GPU sweep samples every 32 steps for 32/128-token outputs and about four intervals for longer runs.
- **Throughput.** Unified workers finish prefill and decode on the same GPU before taking a new batch. Split pools operate as a pipeline and sustain the minimum of aggregate prefill, KV-transfer and decode capacities. Decode-only rate and end-to-end rate are reported separately. These are capacity estimates with synchronous batches and fully supplied workers. Queueing, contention, request-length variation, and latency service-level objectives are outside this model.

## Checks and experiments

| File | Purpose |
| --- | --- |
| `course_baseline.csv` | Required evaluation: batch 32, prompt 2,048, output 128 and 256, 100 GB/s and 5 µs. Stock, serial and ideal ms/token, per-layer A, F and transfer times, and the largest batch on A and F. |
| `course_sweep.csv` | 16 combinations of 1K/32K prompt, 32/128 output, 25/400 GB/s and 1/20 µs. Five rows per case cover the three layouts and the three P/A/F timing estimates. |
| `matched_batch.csv` | Same scenarios at batch 4 per lane to separate capacity from timing. |
| `output_length_ablation.csv` | Extends output length to 512 and 2,048 tokens at 400 GB/s and 1 µs. |
| `fabric_ablation.csv` | Varies startup latency and bandwidth for all P/A/F timing estimates. |
| `fabric_crossover.csv` | Wider fabric sweep at 1K prompt, 512 output tokens and 20 µs startup. |
| `model_checks.json` | Zero-transfer comparisons to stock RAPID, memory constants, scenario counts and interpolated bandwidth crossover. |
| `koyeb_validation.csv` | All nine Llama-3.1-8B cases on a single A100 SXM from [Koyeb's hardware benchmark](https://www.koyeb.com/docs/hardware/gpu-benchmarks#llama-31-8b-instruct), using the course Llama-3.1-8B config. Both rates count generated tokens over prefill and decode. For Koyeb, the rate is output tokens divided by the reported wall time. |
| `megascalelink_validation.csv` | Thirteen median latencies digitized from [MegaScale-Infer Fig. 11(a)](https://arxiv.org/pdf/2504.02263v4#page=14). We fit two endpoint measurements and evaluate eleven held-out points. The 8×8 experiment reports payload per peer, so the transfer model uses eight payloads per sending NIC. |

## Results

The colocated, zero-transfer decode reconstruction matches stock RAPID to within 1e-10 s in all four checks, including both required cases.

In the required evaluation, A takes 0.198 ms and F 2.970 ms per layer, and one transfer takes 6.3 µs. Serial decode costs 153.14 ms/token at 128 outputs, 0.61 ms more than stock RAPID's 152.53. The ideal overlap bound is 142.91 ms/token and is set by F. A holds 386 requests at 128 outputs and 365 at 256 (381 and 360 with the 1 GiB reserve). F holds only expert weights and buffers, so its memory limit of 619,050 requests never binds. One-shot prefill of all 32 prompts needs 81.42 GiB, more than the GPU has, so the table reports decode timing.

The single-GPU Koyeb comparison gives 3.0% mean absolute percentage error across nine cases, with a 9.8% overestimate for 4K input, 1K output and batch 32. The MegaScale link comparison gives 2.1% mean absolute percentage error across eleven held-out points. Its fitted link parameters apply only to that benchmark. The eight-GPU serving results come from the simulation.

Unified gives the highest end-to-end rate in all 16 sweep scenarios. At 1K prompt and 32 output tokens, unified fits batch 228 by prefilling two requests at a time. At 32K prompt and 128 output tokens, P/A/F raises the modeled decode capacity from 262 to 390 tokens/s compared with P/D, but prefill limits both to 40 end-to-end tokens/s. With 2,048 output tokens at 32K prompt, serial P/A/F reaches 363 tokens/s, 1.90 times unified and 1.60 times P/D, at 400 GB/s and 1 µs. The short-prompt, 512-output ablation breaks even around 7.42 GB/s for serial P/A/F at 20 µs startup. These boundaries depend on the workload, placement and batching assumptions.

Background: [DistServe](https://arxiv.org/abs/2401.09670) describes separating prefill from decode. [MegaScale-Infer](https://arxiv.org/abs/2504.02263) studies separating attention from experts and overlapping stages.
