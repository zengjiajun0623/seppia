# Local patches on this branch (`ple-aio`)

Patches on top of `sfumato-ai/seppia` for running **Qwen4-35B-A3B UD-Q4_K_XL with the full BF16 n-gram (PLE) table on an NVMe SSD** on a single 24 GiB Ampere card, where host RAM is too tight to keep the 38 GiB BF16 table resident.

## 1. Fast `io=direct` PLE reads: now upstream

Our native-AIO PLE reader (issue sfumato-ai/seppia#134) was dropped in the 2026-12-14 rebase: upstream #180 merged an equivalent (batched `io_uring` O_DIRECT reads, dedup, sector coalescing, bounded RAM cache, `--ple-io` / `SEPPIA_PLE_IO`, `--ple-cache` / `SEPPIA_PLE_CACHE`). Our `SEPPIA_PLE_AIO*` and `SEPPIA_PLE_CACHE_MB` switches are gone; `SEPPIA_PLE_IO=direct` keeps working through upstream.

On top of #180 this branch raises the Linux io_uring batch to 256 and splits large gathers (>=512 unique rows) over 4 reader threads. Upstream reads one 64-op batch at a time, which cost -12% cold prefill on 3.4K prompts on our SSD; with the patch 3.4K is flat and 13K +13% vs our old AIO reader.

## 1b. Split-K 2 s8tc GEMV on <=96-SM GPUs (`src/kernels/dense/s8tc.cu`)

#154 dropped the split-K 2 fused path for `sms <= n_tiles < 2*sms`. On the 3090 Ti those matrices fell back to `s8tc_gemv_16r_sk_kernel`: +0.24 ms GPU time per DFlash2 verify round (nsys, T=1), about -4% decode. Restored for GPUs with at most 96 SMs.

## 2. `--cvec-mode project` (`src/edit`, `src/models/qwen4`)

Control vectors can be applied as a projection instead of an addition. For each steered layer, d is the sum of the scaled directions; s = |d| and v = d/|d|. After the MoE combine, every HC stream of every token gets `h -= s (h·v) v`. This matches the projection mode of the Strata engine and of patched llama.cpp builds.

Usage: `--control-vector-scaled FILE:SCALE --cvec-mode project --control-vector-layer-range 1:39`.

## 3. Adaptive hybrid drafter (`src/models/common/dflash2.cpp`)

In linear (non-tree) mode, `--drafter hybrid` replaces the DFlash2 draft with a suffix match whenever one is found. This wins big on verbatim copies but loses when the context repeats structure with new values. The patch tracks the verified tokens per round of each source, keeps the better one, and re-probes the suffix every 16 rounds. `SEPPIA_HYB_ADAPT=0` disables it.

## Numbers

RTX 3090 Ti on OCuLink x4. `benchmark/bench.py`, T=1.

| Config | All short+code | Agent sessions | 16K prefill |
|---|---:|---:|---:|
| UD-Q4_K_XL, BF16 PLE on SSD, upstream `io=direct` | 231 | 184 | 2,287 |
| Same, this branch | 392-398 | 289-301 | 5,598-5,748 |
| Same, with the PLE table in RAM (`io=mmap`) | 392 | 295 | 5,693 |

## Build and run

```bash
cmake --preset sm86 && cmake --build --preset sm86 -j
./build/sm86/seppia serve Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --drafter hybrid --drafter-path ./DFlash2 --quant kv=bf16,dense=bf16,vision=bf16,draft=int8 \
  --vision ./mmproj-F16.gguf --embed-host --ctx 262144 --port 8003
```

Shard 2 can be the BF16 per-layer n-gram table. When host RAM is short, seppia switches to `io=direct` automatically.

## Other local commits

- Dataset hooks for drafter training (`SEPPIA_TAP_DUMP`, opt-in), `SEPPIA_SPEC_DEBUG` per-round log.
- Tree verify with a host-staged PLE table (`SEPPIA_TREE_HOST_PLE=1`), adaptive tree/linear verify.
- Prefill: cache-miss experts copied on a side stream; `SEPPIA_VRAM_RESERVE_MB`.

## 2026-12-15: rebased onto 99beaab

- #194 and related changes rewrote the s8tc split-K selection; the sm86 branch (split-K 2 for
  `sms <= n_tiles < 2*sms` on <=96-SM GPUs) now lives in that new block as `low_sm_split2`.
- `SEPPIA_TREE_HOST_PLE` staging kept; upstream #209 removed the neighbouring wide-stash local.
- A/B on the 3090 Ti vs cb8d975: decode 0%, edit +1.6%, cold prefill +6% (3.4K) / +9% (13K).
