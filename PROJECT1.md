# ECE 201C Project 1: prefill, attention and FFN disaggregation

Omri Steinberg-Tatman and Alex Zhang

We put decode attention (A) and the feed-forward experts (F) of a BF16 Qwen3-30B-A3B on separate GPUs. We run the required evaluation on one A and one F GPU, test faster hardware on each side, and compare three layouts on eight A100s. Everything uses the analytical backend of the RAPID-LLM [`course` branch](https://github.com/gkarfakis19/Rapid-LLM/tree/course) and the course hardware configs, unchanged.

After the setup in `README.md`, `python reproduce.py` regenerates `results/` in about five minutes. Settings are in `configs/model-config/course_project/qwen3_30b_a3b_afd.yaml`: the course Qwen3 config with batch 32 and a `project_param.afd` block.

## Assumptions

- **Placement.** Unified: 8 full workers. P/D: 2 prefill + 6 decode. P/A/F: 2 prefill + 3 A/F pairs. Each worker holds its role's weights; F workers do not share experts.
- **Timing.** Decode ops come from RAPID's `_build_decode_transformer_results`. A runs QKV, attention, output projection, the first norm and, once per step, the vocabulary head. F runs the router, expert GEMMs, gating and the second norm. A + F equals RAPID's `transformer_time_f` for every layer. Prefill time and peak memory are stock RAPID. RAPID pads routing across all 128 experts and launches one kernel per expert, which overstates FFN time.
- **Memory.** 80 GiB per GPU. Weights are 61.06 GB: 3.06 GB on A, 58.01 GB on F. KV is 96 KiB per context token. Decode memory uses the peak context `prompt + output` plus score or logit scratch, expert intermediates and handoff buffers. The required evaluation reports the max batch with no reserve and with 1 GiB per GPU; the eight-GPU sweep always keeps 1 GiB. Prefill uses RAPID's peak memory with up to four requests per call. Unified keeps KV from finished chunks and picks the largest chunk that fits its resident batch. Separate prefill workers free KV after handoff.
- **Transfers.** Prompt KV goes once from P to decode. At every layer A and F exchange one BF16 hidden vector per request in each direction. A message costs `alpha + bytes / bandwidth` on one full-duplex link per worker, and each prompt message is charged separately.
- **Latency.** Serial: `L * (tA + tF + 2 * tc) + head` per step. Ideal overlap: `L * max(tA, tF, tc) + head`, a lower bound. The two-microbatch check splits the resident batch in the same memory, applies the ideal interval to each half and adds the two. TTFT is full-batch prefill plus prompt transfer plus the first serial step (the first half's step for two microbatches). The required evaluation samples RAPID's own decode steps, so its stock column is RAPID's decode time. The eight-GPU sweep samples every 32 steps for 32/128 outputs and about four intervals for longer ones.
- **Hardware what-if.** A and F each run on the course A100, the course H100 or an A100 with 2× or 4× memory bandwidth, changed in code rather than in the config files. The head stays on A. RAPID launches one kernel per expert GEMM, 264 launches of 9 µs per F layer. The grouped case launches each expert GEMM once, removing 2 × 127 launches per layer in both decode and prefill and changing nothing else.
- **Throughput.** Unified workers finish prefill and decode before taking the next batch. Split pools run as a pipeline at the minimum of prefill, KV-transfer and decode capacity. Decode-only and end-to-end rates are reported separately. These are capacity estimates with synchronous batches and fully supplied workers; queueing, contention, varied request lengths and latency targets are not modeled.

## Outputs in `results/`

| File | Contents |
| --- | --- |
| `course_baseline.csv` | Required evaluation (batch 32, prompt 2,048, output 128/256, 100 GB/s, 5 µs): stock, serial and ideal ms/token, A, F and transfer times, max batch on A and F. |
| `hardware_whatif.csv` | Required evaluation with A on an A100 or H100 and F on an A100, H100 or A100 with 2×/4× memory bandwidth, per-expert and grouped kernels. |
| `batch_whatif.csv` | Batch 1 to A's limit at the course prompt and link, per-expert and grouped kernels. |
| `course_sweep.csv` | Eight GPUs, 16 cases (1K/32K prompt, 32/128 output, 25/400 GB/s, 1/20 µs), three layouts and three P/A/F timing modes. |
| `matched_batch.csv` | The same cases at batch 4 per lane. |
| `output_length_ablation.csv` | Outputs up to 2,048 at 400 GB/s and 1 µs. |
| `fabric_ablation.csv` | P/A/F over link latency and bandwidth. |
| `fabric_crossover.csv` | Bandwidth sweep at 1K prompt, 512 output and 20 µs. |
| `grouped_kernel_check.csv` | The eight-GPU sweep, 32K output lengths and bandwidth crossover with grouped expert kernels. |
| `figures/` | The bandwidth break-even and output-length charts, drawn by `plot_results.py`. |
| `model_checks.json` | Stock RAPID checks, memory constants, kernel launches, break-even bandwidth and batch. |
| `koyeb_validation.csv` | Nine Llama-3.1-8B cases on one A100 SXM from [Koyeb](https://www.koyeb.com/docs/hardware/gpu-benchmarks#llama-31-8b-instruct), course Llama config. Rates are output tokens over modeled prefill plus decode time, or over the published wall time. |
| `megascalelink_validation.csv` | 13 median latencies digitized from [MegaScale-Infer Fig. 11(a)](https://arxiv.org/pdf/2504.02263v4#page=14), fit on the two endpoints, 11 held out. The 8×8 test reports payload per peer, so each NIC sends eight payloads. |

## Results

- **Stock check.** With A and F on one GPU and no transfer, decode matches stock RAPID to 1e-10 s in all four cases, including both required ones.
- **Required evaluation.** A takes 0.198 ms and F 2.970 ms per layer; one transfer takes 6.3 µs. At 128 outputs: stock 152.53, serial 153.14 and ideal 142.91 ms/token, set by F. A holds 386 requests at 128 outputs and 365 at 256 (381 and 360 with the reserve). F's limit of 619,050 never binds. One-shot prefill of all 32 prompts needs 81.42 GiB, more than the GPU has, so the table reports decode timing.
- **Hardware what-if** (batch 32, 128 outputs, ideal ms/token). An H100 for A: 142.91 → 142.79. F sets the pace, but 254 of its 264 launches are per-expert, 2.29 of its 2.97 ms per layer. An H100 for F gives 131.81 and 4× memory bandwidth 122.47. With grouped kernels F takes 0.68 ms per layer, bound by reading expert weights: 33.18 on A100s, 22.09 with F on an H100 and 12.74 with 4× bandwidth on F. F stays the slower side up to batch 178 on A100s and 159 on H100s. Above that A, which reads the KV cache, sets the pace and faster F memory stops helping. Grouped A100 throughput rises from 964 tokens/s at batch 32 to 5,698 at A's limit of 365. With per-expert kernels F is slower at every batch.
- **Validation.** Koyeb: 3.0% mean absolute error over nine cases, worst a 9.8% overestimate (4K in, 1K out, batch 32). MegaScale link: 2.1% over eleven held-out points; the fitted link applies only to that benchmark. The eight-GPU results are simulated.
- **Eight GPUs.** Unified has the highest end-to-end rate in all 16 cases; at 1K prompt and 32 outputs it fits batch 228 by prefilling two requests at a time. At 32K/128, P/A/F raises decode capacity over P/D from 262 to 390 tokens/s, but prefill caps both at 40. At 32K prompt and 2,048 outputs (400 GB/s, 1 µs), serial P/A/F reaches 363 tokens/s, 1.90× unified and 1.60× P/D. At 1K prompt, 512 outputs and 20 µs, serial P/A/F breaks even with unified near 7.42 GB/s. These boundaries depend on workload, placement and batching.
- **Eight GPUs, grouped kernels.** Unified still wins all 16 cases. At 32K prompt prefill limits both splits, so P/A/F ties P/D: 650.7 tokens/s at 2,048 outputs, 1.17× unified instead of 1.90× and 1.60×. At 1K prompt, 512 outputs and 20 µs, serial P/A/F is decode-bound and peaks at 15,639 tokens/s against unified's 18,243, so no bandwidth breaks even. Two microbatches beat serial, 84.8 against 115.1 ms/token at 1K/128, 400 GB/s and 1 µs. The P/A/F gains above come from RAPID's FFN cost.

Background: [DistServe](https://arxiv.org/abs/2401.09670) (prefill/decode split) and [MegaScale-Infer](https://arxiv.org/abs/2504.02263) (attention/expert split with overlap).
