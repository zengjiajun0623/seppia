# Local patches on this branch (`ple-aio`)

Three patches on top of `sfumato-ai/seppia` for running **Qwen4-35B-A3B UD-Q4_K_XL with the full BF16 n-gram (PLE) table on an NVMe SSD** on a single 24 GiB Ampere card, where host RAM is too tight to keep the 38 GiB BF16 table resident.

## 1. Fast `io=direct` PLE reads (`src/models/qwen4/ple.cpp`)

Upstream `io=direct` issues one synchronous `pread(O_DIRECT)` per row on one thread, so each decode step pays rows × SSD latency and each 2K-token prefill chunk about 45 ms of serial reads. See issue sfumato-ai/seppia#134. The patch makes four changes:

- **Batched reads**: every miss of a gather goes through Linux native AIO (`io_submit` / `io_getevents`, up to 512 reads in flight per thread). It needs no new dependency.
- **Prefill fan-out**: large gathers (prefill chunks) spread over a persistent pool of submitters, 4 by default, to use several NVMe queues.
- **Deduplication and caching**: rows repeated within a gather are read once, and a bounded set-associative RAM row cache (512 MiB) sits in front of the SSD.
- **Prefetch**: `pretouch_ple_async` now prefetches the next prefill chunk into that cache in direct mode, so only the first chunk of a request reads cold.

Environment switches:

| Variable | Effect |
|---|---|
| `SEPPIA_PLE_AIO=0` | Use the old synchronous path |
| `SEPPIA_PLE_AIO_VERIFY=1` | Check every gather against synchronous reads |
| `SEPPIA_PLE_STATS=1` | Log gather timings |
| `SEPPIA_PLE_CACHE_MB` | Size of the row cache |
| `SEPPIA_PLE_AIO_THREADS` | Number of submitter threads |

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
