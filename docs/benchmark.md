# BopoMola Mini Benchmarks

These results come from one computer and the versions listed below. Results on other systems may differ.

## Test environment

- **Builds:** BopoMola v1.3.2 (`cd5f349d`) and BopoMola Mini (`a2bbfab`, abbreviated to Mini). Both used Rust 1.100.1 release builds. The oneDNN backend used version 3.14.2.
- **Hardware:** AMD Ryzen 5 5600X (6 cores, 12 threads, AVX2), 64 GB DDR4-3200.
- **System:** Windows 11 Pro Insider Preview 29712.1013, Balanced power plan, AC power, Defender real-time protection off. All tests ran on this computer on 2026-12-26.
- **Data:** The eight language model files were identical. The core lexicon, prediction index and `meme` word pack differed. BopoMola used [separate test identifiers](../apps/upstream-bench/typing-bench.patch).

## Methodology

Both products used one reranking thread. The defaults were Rust / Memory-first for BopoMola and oneDNN / Speed-first for Mini.

- **Accuracy:** Untimed replay of `dev302` and `typing76` with both Chat and Formal profiles (378 sentences × 2 profiles).
- **Typing:** The test application drove the Windows text service and host with prediction enabled and the Chat profile. Each run used a fresh host, no learning data, one warm-up sentence and 24 sentences sampled evenly from `dev302` (609 keys plus 24 Enter presses).
- **Schedule:** Key intervals varied by ±25% around the mean (seed 1). All configurations ran at 120 ms; only the defaults ran at 240 ms. The second run reversed the configuration order. Typing and resource results average the two runs, with percentiles calculated separately for each run.
- **Engine:** Each configuration replayed all 302 sentences of `dev302` with Chat, prediction disabled and 1,820 synchronous reranking jobs per pass. One warm-up pass preceded three interleaved measured passes. Timings exclude loading and verification.

## Results

### Accuracy

Exact matches and character error rate (CER) use the reference text without spelling normalization. CER is total edit distance divided by 6,628 reference characters. Commit differences count outputs that differed from BopoMola for the same sentence and profile. Both loading modes produced identical results within each backend.

| Product | Backend | Exact matches | CER | Commit differences |
|---|---|---:|---:|---:|
| BopoMola | Rust | 703/756 | 0.94% | — |
| Mini | Rust | 703/756 | 0.94% | 0 |
| Mini | oneDNN | 703/756 | 0.94% | 0 |
| Mini | INT8 | 702/756 | 0.95% | 1 |

### Typing latency

Default configurations, in milliseconds. Timing starts when the key was due and ends at the first editor text change, the first candidate window draw or the text service's return after Enter. These measurements exclude physical keyboard and display latency.

| Event | Mean key interval | BopoMola p50 | BopoMola p95 | Mini p50 | Mini p95 |
|---|---:|---:|---:|---:|---:|
| Initial text update | 120 | 2.0 | 6.9 | 1.9 | 2.9 |
| Initial candidate window update | 120 | 48.3 | 60.2 | 31.5 | 49.9 |
| Enter to commit | 120 | 2.9 | 32.7 | 2.6 | 3.3 |
| Initial text update | 240 | 2.1 | 5.6 | 2.0 | 3.0 |
| Initial candidate window update | 240 | 48.3 | 59.3 | 32.0 | 50.6 |
| Enter to commit | 240 | 2.7 | 3.1 | 2.7 | 3.0 |

### Resource usage

Host process at a mean key interval of 120 ms. Startup excludes the one second of CPU inactivity used to confirm readiness. CPU time covers the 24 measured sentences. Working set is the median across sentences in each run. The INT8 cache was built before testing.

| Product | Backend | Loading mode | Startup (s) | CPU time (s) | Working set (MiB) | Peak private bytes (MiB) |
|---|---|---|---:|---:|---:|---:|
| BopoMola | Rust | Speed-first | 1.35 | 10.86 | 124.7 | 37.4 |
| BopoMola | Rust | Memory-first | 1.63 | 16.02 | 32.9 | 47.0 |
| Mini | Rust | Speed-first | 1.76 | 5.22 | 127.6 | 39.3 |
| Mini | Rust | Memory-first | 2.01 | 11.12 | 34.6 | 47.6 |
| Mini | oneDNN | Speed-first | 1.75 | 3.18 | 131.1 | 46.1 |
| Mini | oneDNN | Memory-first | 2.00 | 9.09 | 37.8 | 55.0 |
| Mini | INT8 | Speed-first | 1.79 | 2.55 | 127.0 | 37.2 |
| Mini | INT8 | Memory-first | 2.06 | 8.05 | 62.5 | 45.7 |

### Engine performance

Total, key processing and reranking times are separate medians across passes. Total is elapsed time for a full pass. Key processing excludes reranking. Reranking p95 uses the median duration of each job across the three passes.

| Product | Backend | Loading mode | Total (s) | Key processing (s) | Reranking (s) | Reranking p95 (ms) |
|---|---|---|---:|---:|---:|---:|
| BopoMola | Rust | Speed-first | 128.04 | 2.04 | 125.99 | 121.8 |
| BopoMola | Rust | Memory-first | 142.48 | 9.87 | 132.60 | 126.4 |
| Mini | Rust | Speed-first | 52.47 | 1.90 | 50.55 | 64.7 |
| Mini | Rust | Memory-first | 66.66 | 11.08 | 55.59 | 69.0 |
| Mini | oneDNN | Speed-first | 23.75 | 1.87 | 21.87 | 26.6 |
| Mini | oneDNN | Memory-first | 36.61 | 11.08 | 25.50 | 28.7 |
| Mini | INT8 | Speed-first | 16.01 | 1.91 | 14.09 | 19.5 |
| Mini | INT8 | Memory-first | 27.21 | 11.03 | 16.17 | 22.2 |

The table uses the first BopoMola Memory-first measurement. A repeat took 143.65 s. In both loading modes, Mini INT8 differed from Mini Rust on 5 of 1,820 reranking decisions but on none of the 302 commits.

## Reproduction

Use PowerShell 7, Python 3 and Git. Run `scripts\build.ps1` with oneDNN available. The original files under `eval/bench/suite-v1/` are not tracked in Git. Their SHA-256 prefixes are `603850e444ef` (`dev302.txt`), `c061f66dfade` (`typing76.txt`) and `50cb44bd0f1f` (`variants.tsv`).

Build both benchmark executables:

```powershell
pwsh scripts\upstream-bench.ps1
cargo build --locked --release -p bopomola-engine --bin shanjie-bench --features bench-isa
```

Engine replay:

```powershell
target\release\shanjie-bench.exe matrix --suite full --sentences all --skip-micro --threads 1 --asset-mode speed,memory --upstream-exe build\upstream\kit\upstream-bench.exe --upstream-modes memory,speed,memory --variants eval\bench\suite-v1\variants.tsv --out-dir build\bench-results\formal\engine
python scripts\summarize-bench.py build\bench-results\formal\engine --md build\bench-results\formal\engine\summary.md
```

Typing and resource usage:

```powershell
pwsh scripts\typing-bench.ps1 -IntervalMs 120 -A "kit=build\upstream\kit" -B "kit=build\upstream\kit,asset=speed; backend=onednn; backend=onednn,asset=memory; backend=rust; backend=rust,asset=memory; backend=int8; backend=int8,asset=memory" -Factor engine,asset_mode
pwsh scripts\typing-bench.ps1 -IntervalMs 240 -A "kit=build\upstream\kit" -B backend=onednn -Factor engine,asset_mode
```

Accuracy example for the two defaults:

```powershell
target\release\shanjie-bench.exe replay --backend onednn --threads 1 --asset-mode speed --profile chat --dataset eval\bench\suite-v1\dev302.txt --variants eval\bench\suite-v1\variants.tsv --sentences all --warmup 0 --runs 0 --dump-ll mini.bin --out mini.json
build\upstream\kit\upstream-bench.exe --data build\upstream\kit --asset-mode memory --profile chat --dataset eval\bench\suite-v1\dev302.txt --variants eval\bench\suite-v1\variants.tsv --sentences all --warmup 0 --runs 0 --out upstream.json
```

Repeat for each dataset, profile and loading mode, using `plain`, `onednn` and `int8` for Mini. Compare `accuracy.commit_ids` by row against the corresponding BopoMola run.
