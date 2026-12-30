# BopoMola Mini Architecture

BopoMola Mini (`善解 Mini`) is a Bopomofo (Zhuyin) / Shuangpin / Pinyin input method for Windows 10 22H2 and Windows 11 (x64, plus 32-bit WOW64), derived from BopoMola (`善解輸入法`) at upstream commit `def4424a`. This document describes the system layout, module boundaries, and rules to follow when making changes.

References to `docs/spec/...` in source comments point to upstream specifications, which are not included in this repository. For Mini-specific rules, see [Input Behavior](behavior.md), [Security and Privacy](security.md), and [Data and Models](data.md).

## 1. Principles

1. **Keep the TSF component small and load models only in the resident host.** The input method DLL runs inside other applications, so problems in it can affect them.
2. **Pure Rust, built with `cargo build`.** No MSBuild, NuGet, or WiX.
3. **Introduce abstractions for only two reasons:** to test logic without Windows APIs, or to provide a single change point for behavior expected to evolve.
4. **Keep the core engine as close to upstream as possible.** Before changing candidate-selection behavior, compare outputs before and after the change.

## 2. Processes and Data Flow

```mermaid
flowchart LR
  subgraph APP["Every Application"]
    TIP["bopomola_mini_tip.dll<br/>TSF Text Service"]
  end
  subgraph HOST["bopomola-mini-host.exe"]
    SVC["InputService"] --> ENG["Engine<br/>Models loaded once"]
  end
  SET["bopomola-mini-settings.exe"]
  REG[("HKCU Settings")]
  WORDS[("user-words.tsv")]
  TIP <-->|"named pipe: keys, menu actions"| SVC
  SVC -->|"write menu-changed settings"| REG
  SET -->|"write settings"| REG
  REG -->|"change notification"| SVC
  SET <-->|"pipe: status, clear learning"| SVC
  SET -->|"write custom words"| WORDS
  WORDS -->|"read at startup and after changes"| SVC
```

One resident host process runs per user logon session.

### 2.1 Keystrokes

1. The TIP translates each virtual key into a `Key` and sends it synchronously to the host over the named pipe (timeout: 500 ms).
2. `InputService` invokes `Engine::handle_key` and obtains an `Output`.
3. The TIP updates the composition and candidate window according to the response, or passes the key back to the application.

If a key was sent but no reply bytes arrive within 500 ms, the TIP keeps the connection and enters `PendingKey` for up to another 5 seconds. It suspends normal polling and checks for the late reply. A following key waits for the previous reply for up to the remaining deadline or another 500 ms, whichever is shorter. If the reply is still pending, the TIP consumes that following key without replaying it. `Esc` abandons the pending request locally.

### 2.2 Background Jobs

Semantic reranking and prediction each run on a dedicated worker thread. Most keystrokes do not wait for these jobs.

1. After handling a keystroke, the host dispatches pending background work and flags in its response that asynchronous results are in flight.
2. The TIP sends `Poll` every 15 ms for up to 600 ms. When both results are ready, reranking takes precedence. If applying the rerank schedules a new prediction, the host dispatches it before returning the snapshot. The snapshot and poll response both report the outstanding work.
3. If the composition changes while a job is in flight, stale results are discarded and in-flight work is cancelled cooperatively:
   - Rerank jobs (`RerankJob::run_cancellable`) check a shared atomic `live_token` across layers, tiles, and helper-thread joins (`tinylm/cancel.rs`), aborting when a newer job is queued, when the composition invalidates without queuing a new rerank (`discard_if_stale`), when composition ends, or on worker shutdown.
   - Prediction jobs (`PredJob`) poll a shared generation counter (`PredJob::live`) every 512 entries during index scans and skip model scoring when stale.

For Pinyin and Shuangpin, a rerank can replace an open candidate list. The host keeps the previous order and selection metadata with the outstanding snapshot. The TIP records the new list as shown only after the TSF or Direct2D presentation succeeds. A digit, mouse pick, or navigation action arriving before that point uses the previous list. If the matching state has expired, the host refreshes the list without selecting a different item.

An unmodified `Space` on the first candidate of the unexpanded first page can still accept a reranked first choice. For the keys that wait for an in-flight rerank and the timeout behavior, see [Committing text](behavior.md#committing-text).

### 2.3 Settings

1. The Settings application writes directly to the registry. Language-bar menu actions send a `MenuAction` to the host, which validates and writes the value.
2. The host reloads settings and derives three views: `BuildConfig`, `LiveConfig`, and `ClientConfig`.
3. Changes to `BuildConfig` rebuild the engine; all other changes apply live.
4. The TIP learns of a settings update from the next response and fetches the updated `ClientConfig`.

Custom words use the same notification without a pipe message. Settings replaces `user-words.tsv`, then increments `UserWordsGen` in the registry. The host reads the file again only when that value has changed and applies the list through `LiveConfig`, without rebuilding the engine. If the host is not running, it reads the file at the next start. Changes made to the file outside Settings take effect at the next host start or the next edit in Settings.

### 2.4 Startup and Idle Behavior

- At logon, the `HKLM` `Run` entry launches the host (`--resident --logon`, exiting with code 8 if the profile is not enabled). If the host is not running, a TIP inside a standard-privilege process starts it on demand; elevated, sandboxed, and packaged (MSIX) processes never launch it.
- On startup, the host normalizes its process and memory priority (disabling EcoQoS/power throttling), excludes itself from Windows Error Reporting (`WerAddExcludedApplication`), trims its working set once after opening the pipe, and prefetches core models and indexes on a background thread via `PrefetchVirtualMemory`.
- The trim loop waits on `LowMemoryResourceNotification` and input-activity notifications:
  - After 60 seconds without input (while not composing), it releases rebuildable transient engine caches (`BlockCache`, prediction `SeenStamp` pool, TinyLM `Scratch`/`WeightScratch`, and layout caches), trims the process working set when `AssetMode` is `MemoryFirst` (leaving it untouched under `SpeedFirst`), and then parks indefinitely until the next input activity or low-memory notification.
  - Under system memory pressure, it waits until more than 5 seconds have passed without input and nothing is being composed, retrying every second even if memory recovers. It then releases the same caches, trims the process working set, and cools down for 10 seconds. (Simplified conversion tables are dropped immediately when `SimplifiedOutput` is disabled rather than during `trim_memory`.)

## 3. Crate Layout

| Path | Responsibility |
|---|---|
| `crates/engine` | Core IME engine, language models, user learning, `shanjie-eval` (precompiled index builder and sentence-decoding evaluator), and `shanjie-bench` (CPU/ISA benchmark CLI, behind `bench-isa`) |
| `crates/shuangpin` | Shuangpin scheme format and importer, syllable table, and custom word file format |
| `crates/config` | Settings schema, range validation, and registry I/O |
| `crates/protocol` | Host–client wire protocol and shared application identity |
| `crates/winutil` | Shared pipe, token, and file-security helpers |
| `crates/winres` | Executable version resources and icons (build-time only) |
| `apps/host` | Resident input service (`bopomola-mini-host.exe`) |
| `apps/tip` | TSF DLL built for both 64-bit (`x86_64`) and 32-bit (`i686`), plus `bopomola-mini-switch.exe` |
| `apps/settings` | Slint-based Settings application (`bopomola-mini-settings.exe`) |

```mermaid
flowchart BT
  engine --> shuangpin
  config --> protocol
  winutil --> protocol
  host --> engine & config & protocol & winutil
  tip --> protocol & winutil
  settings --> config & protocol & shuangpin & winutil
```

Build-only `winres` is omitted from the diagram.

- `tip` does not depend on `engine` or `config`. All settings it needs arrive from the host via `ClientConfig`.
- `settings` does not depend on `engine`. Importing Shuangpin schemes and editing custom words only require `shuangpin`.
- Rust source files are limited to 1,000 lines, checked by `scripts/check-file-lines.ps1`.

## 4. Engine

### 4.1 Public Interface

The host uses `crates/engine/src/api.rs` for construction, configuration, and request handling. It also uses `engine` types and methods directly for state, learning, and job management, plus `lm::Profile`, `flypy::ShuangpinScheme`, `user_words::UserWords`, and `tinylm::{InferenceBackend, ActiveBackend, BackendFallback, RerankThreads, RerankLevel}`.

| Type or Function | Purpose |
|---|---|
| `Assets` | Immutable lexicons and models; loaded once via `Assets::load_with_options` (or `Assets::load` for Rust/1T tools and tests) and reused across engine rebuilds |
| `Assets::backend_status`, `rerank_threads` | Reports active inference backend, fallback reason (if any), and active rerank thread mode |
| `BuildConfig` | Keyboard layout and enabled word packs |
| `LiveConfig` | All other live-updatable engine settings, including the custom word list |
| `KeyContext` | Per-keystroke left context before the caret and whether learning is permitted |
| `Engine::from_assets` | Constructs an engine from `Assets` and both config structs |
| `apply`, `apply_changes` | Applies full settings or only changed fields |
| `handle_key`, `pick_with_context`, `set_ascii_with_context` | Key handling, candidate selection, and ASCII/Chinese mode toggle |
| `take_rerank_job`, `take_pred_job`, `take_job`, `apply_job`, `RerankOutcome` | Dequeues background jobs, reports completed vs. cancelled rerank runs, and applies completed results |

`AssetMode`, `InferenceBackend`, and `RerankThreads` all belong to `Assets` and require restarting the host to take effect.

### 4.2 Internal Modules

| Module | Contents |
|---|---|
| `engine/` | Input state machine and flow; `dispatch.rs` routes keys to `zhuyin/`, `flypy/` (Shuangpin), and `pinyin/` |
| `engine/composition/`, `candidates/`, `english/`, `jobs/` | Composition state, candidate window, Chinese–English mixed input, and background jobs |
| `language/` | Keyboard layouts and phonetic/spelling rules |
| `lexicon/`, `assets/` | Lexicon lookup and loading of lexicons and word packs |
| `lm/` | N-gram models and full-sentence decoding |
| `tinylm/` | Semantic reranking model, inference backends, dual-thread/cancellation runtime, and colloquial scoring term |
| `predict/` | Prediction index, reusable query contexts/stamp pool, prediction queries, and digit-run disambiguation |
| `learn/` | User selection learning and persistence |
| `user_words.rs`, `engine/user_words.rs` | Custom word scores and matching, and their use in the composition, candidate window, and reranking |
| `storage/` | Memory mapping, block cache, and SHA-256 |

### 4.3 Rerank Arithmetic, Backends, and Threading

- **Prefix tree (`tinylm/inference/tree.rs`):** Candidate sequences are merged into a prefix tree so shared left contexts and candidate prefixes are evaluated once per stretch while preserving exact per-candidate `f64` LL summation order.
- **Selectable backends (`tinylm/compute/backend.rs`):** Selected once at `Assets::load_with_options` via `InferenceBackend` and reported via `Assets::backend_status()`:
  - **`Backend::Plain` (`InferenceBackend::Rust`, default for `Assets::load`, `shanjie-eval`, and tests):** Restores Q8 weights to FP32 in 128-row chunks into a reusable 1 MiB `WeightScratch` tile (plus a 1 MiB `q_buf` under `MemoryFirst` streaming; both reclaimed by `trim_memory`). Uses runtime CPU dispatch across AVX-512F, AVX2, and scalar tiled Rust kernels without FMA and scalar `f32::tanh` for GELU; all three are bit-identical. Do not enable FMA in `Backend::Plain` kernels or compile with `target-cpu=x86-64-v3`.
  - **`Backend::OneDnn` (`InferenceBackend::OneDnn`, host default):** On Windows x64, loads `<install_dir>\dnnl.dll` (sequential AVX2 `oneDNN` v3.14.2 with static CRT, depending only on `KERNEL32.dll`) via `LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32)` and runs a 1×1×1 self-test. On AVX2+FMA CPUs, executes 128-row chunked `dnnl_sgemm` using the reusable FP32 tile and an AVX2+FMA `tanh` approximation (≤ 3 ULP) for GELU. Missing/invalid DLLs (`OneDnnUnavailable`) or CPUs without AVX2+FMA (`UnsupportedCpu`) fall back permanently to `Backend::Plain`.
  - **`Backend::Int8` (`InferenceBackend::Int8`, x64 opt-in):** Requires AVX2 and a paired Q8 model with `d == 512`. Selects runtime ISA in order `AvxVnni` → `Avx512Vnni` (`avx512vnni + avx512vl`) → `Avx2`. Reads pre-packed 128×16 weight packets from `%LOCALAPPDATA%\BopoMolaMini\cache\tinylm.sjtp` (`SJTP0001`, kept mapped read-only under `SpeedFirst` and read via `BlockCache` under `MemoryFirst`) instead of `WeightScratch`. VNNI paths use 2-pass residual activation quantization (128-wide blocks); plain `Avx2` uses 1-pass 32-wide activation groups for prefix-tree reranking and 2-pass for prediction-row scoring. Uses the AVX2+FMA `tanh` approximation when FMA is present. Failures (`UnsupportedCpu`, `UnsupportedModel`, `CacheUnavailable`) record the reason and fall through to `OneDnn`, then `Plain`.
- **Dual-thread reranking (`tinylm/inference/dual.rs`):** Configured once via `RerankThreads` (`Single` [default] or `Dual`). `Dual` spawns one reusable panic-safe helper thread (`rerank-2t`), borrowed non-blockingly by `prefix_tree_ll` when `rows >= 8` (prediction scoring stays single-threaded). `Plain` and `OneDnn` split output columns and logits vocab chunks; `Int8` splits 4-row-aligned output rows. All three backends produce bit-identical scores between `Single` and `Dual`, and the helper inherits the caller's `tinylm/cancel.rs` token.

### 4.4 Benchmarking (`bench-isa`)

- `bench-isa` is an opt-in Cargo feature on `bopomola-engine` with no extra dependencies. It stays disabled in production builds while exposing strict backend/ISA selection (`IsaOverride`, `Assets::load_with_bench_options`, `TinyLm::load_standalone_bench`), kernel benchmark hooks (`tinylm/compute/bench.rs`), and the `shanjie-bench` binary (`crates/engine/src/bin/shanjie-bench/`).
- `shanjie-bench` supports four subcommands: `probe` (CPU topology, P/E core masks, cache sizes, and ISA candidates), `micro` (per-op linear/logits/restore/GELU timings), `replay` (end-to-end keystroke replay latency, process memory, `TinyLmTraceStats` stage breakdown, and `ΔLL`/candidate correctness gating against an FP32 `plain` reference), and `matrix` (automated `quick`/`full` sweeps emitting per-run JSONs and `<cpu>-bundle.json`).
- `scripts/pack-bench.ps1` stages a portable kit (`build\bench-kit\` by default, preferring precompiled `dist\data` when present, plus `run-bench.ps1` and SHA-256 `manifest.json`), and `scripts/summarize-bench.py` aggregates JSON results across CPUs into Markdown and CSV reports.
- Pre-commit and CI run Clippy and `bench.rs` unit tests with `--features bench-isa` alongside default builds so benchmark hooks stay in sync with engine changes.

## 5. Host

- `server.rs` initializes the assets and service, then handles pipe transport: accepting connections, verifying caller identity, decoding requests, and encoding responses.
- `InputService::handle` under `service/` processes all messages. Tests call it directly without named pipes.
- All connections share a single engine instance, owned by `(connection, input field)`. When ownership switches, any prior composition is discarded.
- `InputService` catches engine panics and internal errors, then resets the engine. Do not add separate recovery at individual call sites.
- **Engine rebuilds:** Construct the new engine outside locks, swap it in only when no composition is active, and drop the old engine outside locks. Load learning data at swap time so selections learned while waiting are not lost. Custom Shuangpin schemes are cached across unrelated settings reloads (`Settings::affects_shuangpin`), and custom words are read again only when `UserWordsGen` changes.
- The lock order is `rebuild_lock` → `slot` → `config`. Do not hold `slot` and `config` at the same time.
- Asset or service initialization failures attempt to write Windows Application event 5 (source `BopoMolaMini`) with only the stage and error category, then exit with code 5. Worker creation failures, failed menu writes, unreadable Simplified conversion tables, unusable custom word files, and settings-reload/engine-rebuild profile failures use event 6. The host does not advertise Simplified output without a loaded table. Optional [performance tracing](security.md#memory-and-diagnostics) is independent of this event.

## 6. TIP

| Directory | Contents |
|---|---|
| `com/` | COM/TSF objects, registration, focus, key events, candidate actions, and timers |
| `document/` | Composition management, display attributes, and layout retries |
| `input/` | Key mapping, single-Shift toggle, CJK–Latin spacing, surrounding text, and privacy detection |
| `link/` | Named-pipe client and background-result polling |
| `ui/` | Candidate window, mode-hint popup, and language bar |

- Keep non-Windows logic testable on its own. Place Windows API calls behind traits such as `Port`.
- `link/` does not depend on `ui/`.
- **Timeouts:** Two consecutive counted key timeouts trigger 10 seconds of pass-through. Entering `PendingKey` does not count; expiring the recovery window counts once. A successful key response clears the count. Normal poll timeouts and local escape do not increment it.
- **32-bit WOW64 build:** Compiled from the same crate for `i686-pc-windows-msvc` and connected to the same 64-bit host. Both DLLs share TSF registration metadata; unregistering one must not delete shared registry keys.

## 7. Settings

- All setting names, defaults, and valid ranges are defined centrally in `define_settings!` in `crates/config/src/schema.rs`.
- `SettingsStore` has two implementations: `RegistryStore` for production and `MemoryStore` for tests.
- Write one value at a time so concurrent edits from the language-bar menu and the Settings application do not overwrite each other.
- `Settings` is mapped to engine and TIP settings exclusively in the host's `map_settings()`.
- The Settings application has six pages: General, Candidates, Appearance, Learning, Custom Words, and About. It follows the Windows light/dark theme (`Theme.dark`), enables controls according to the layout and key scheme, watches the registry for external updates, and saves each change immediately. It also accepts `--clear-learning` to show a standalone confirmation dialog under its own single-instance mutex.
- Settings queries the host over the pipe for learning status (`Welcome`) and active inference backend/thread status (`GetBackend`). The host normally clears learning data; Settings uses [offline clear](security.md#clear-requests) only when opening the host pipe reports that it does not exist.
- `user_words/` reads and edits the custom word file, and `user_words_page.rs` connects it to the page. `data_file.rs` holds the safe file replacement shared with the Shuangpin importer. The reading field handles key events itself instead of using a text input, because an active IME would turn Bopomofo keys into characters.
- `update.rs` looks up the latest GitHub release when the user presses the update button on the About page. `check()` sends the request through WinHTTP on a background thread with 5-second timeouts, and `interpret()` compares versions from the status code and `Location` header alone, so tests need no network. `SettingsWindow` holds the result because switching pages recreates the About page. See [Update check](security.md#update-check).

The host resolves the scoring profile for each application. See [Chat and Formal profiles](behavior.md#chat-and-formal-profiles) for the selection rules.

## 8. IPC and Security

The TIP and Settings communicate with the host through a local named pipe. The [protocol codec](../crates/protocol/src/codec.rs) uses little-endian frames up to 64 KiB, including the 16-byte header: total length, protocol version, message type, and sequence number.

A connection starts with `Hello` and `Welcome` (currently `PROTO = 21`). Increase `PROTO` on any wire-format or contract change. A version mismatch causes refusal (`REFUSE_PROTO`); restart affected applications to reload the TIP.

`Poll.snap` acknowledges a snapshot written to the document. `Key`, `Pick`, and `Page` carry a separate `shown_snap` (`u64`) for the candidate list actually presented to the user, or zero for the list from the synchronous response. No candidate text or extra round trip is needed to identify the list.

The host authorizes requests using the caller's token. The TIP also checks the current input field. See [Security and Privacy](security.md) for connection checks, permissions, and user data.

## 9. Data and Models

The host loads the core lexicon and models once, then shares them across engine rebuilds. Pack selection changes the engine's lexicon layer. Model and index replacement requires a host restart.

See [Data and Models](data.md) for the [source files](data.md#source-and-runtime-files), [model compatibility](data.md#model-compatibility), [index dependencies](data.md#precompiled-indexes), and [loading modes](data.md#loading-modes-and-lifetime).

## 10. Build and Installation

- The release workflow verifies CI and security checks on the tagged commit (reusing passing runs when present), builds the oneDNN DLL, runs Defender and BinSkim PE scans, packages `dist\` with [Inno Setup](../scripts/setup.iss), and checks installation, upgrade, and removal (including an installed oneDNN rerank check) before attesting provenance and publishing the offline installer. Optional learning import runs as the original user.
- `scripts/build-onednn.ps1` downloads and SHA-256-verifies the `oneDNN` v3.14.2 source tarball, compiles the sequential AVX2 static-CRT `data\onednn\dnnl.dll` (verifying `KERNEL32.dll`-only dependencies via `dumpbin`), and writes `dnnl.dll.sha256` and `dnnl.dll.provenance.json`.
- `scripts/build.ps1` builds the five Rust PE binaries (x64 host, settings, switch helper, x64 TIP, and 32-bit WOW64 TIP), generates the four precompiled indexes (`.sjlx`, `.sjea`, `.sjpi`, `.sjli`), generates `THIRD-PARTY-RUST-NOTICES.txt`, and stages everything into `dist\`. If `data\onednn\dnnl.dll` is present, it verifies both SHA-256 and provenance (refusing experimental `-LocalDll` builds in release or without `-AllowExperimentalOneDnn`) and copies `dist\dnnl.dll`; otherwise the host falls back to `Backend::Plain`. `scripts/setup.iss` requires a full `dist\` including `dnnl.dll` and all four indexes. Follow the [rebuild rules](data.md#updating-and-rebuilding) when changing data or models.
- `scripts/install.ps1` installs into `C:\Program Files\BopoMola Mini`, uses rename-then-copy for locked binaries (including `dnnl.dll`, or removes a stale `dnnl.dll` if omitted from `dist\`), replaces `data\` and `LICENSES\` whole, and registers both TIP DLLs via `System32\regsvr32.exe` and `SysWOW64\regsvr32.exe`.
- Start `install.ps1 -CopyUpstreamLearning` unelevated. It elevates only the machine installation and copies the file as the invoking user after successful setup. It refuses to import from an already elevated shell.
- The C runtime is statically linked because the TIP DLL must load on machines without the Visual C++ Redistributable installed.
- Run Clippy on `i686-pc-windows-msvc` before pushing to check the 32-bit build.

## 11. Identity and Licensing

All identifiers are distinct from upstream BopoMola so both IMEs can be installed side by side. Identifiers are defined centrally in `crates/protocol/src/ids.rs`; do not duplicate them elsewhere.

| Item | Value |
|---|---|
| Profile / product name | `善解 Mini 輸入法` (`IDS.profile_name`; Settings/product title: `善解 Mini`) |
| Registry key | `HKCU\Software\BopoMolaMini` |
| User data directory | `%LOCALAPPDATA%\BopoMolaMini` |
| Executables | `bopomola-mini-host.exe`, `bopomola-mini-settings.exe`, `bopomola-mini-switch.exe` |
| TIP DLLs | `bopomola_mini_tip.dll`, `bopomola_mini_tip32.dll` |

- User learning is stored separately from upstream. Passing `-CopyUpstreamLearning` during installation makes a one-time copy; the two stores are independent afterward.
- State that this is an unofficial version. Apache-2.0 does not grant trademark rights to the upstream name.
- `LICENSE` and `LICENSES/` must be distributed with the binaries.
- Do not remove the `AboutSlint` widget from the About page. The Slint royalty-free license requires it.
- Do not copy code from GPL or LGPL projects (e.g., `weasel`, `windows-chewing-tsf`, `libchewing`).

This project excludes upstream auto-update, C ABI, WiX MSI installer, WinUI 3 settings UI, and ARM64/Linux/macOS support.

## 12. Modification Guide

For changes to key handling or candidate selection, check the corresponding [input behavior](behavior.md) before editing the implementation.

| Area | Location |
|---|---|
| Add or remove a setting | `crates/config/src/schema.rs` → `apps/host/src/config/mod.rs` → `apps/settings/src/main.rs`, `apps/settings/ui/` |
| Key-handling rules | `crates/engine/src/engine/`: `zhuyin/dispatch.rs`, `flypy/dispatch.rs`, `pinyin/dispatch.rs` |
| Keys intercepted by the IME | `apps/tip/src/input/keys.rs` (must stay aligned with engine rules) |
| Single-Shift mode toggle | `apps/tip/src/input/shift_tap.rs` |
| Candidate window | `apps/tip/src/ui/candidate/`: `layout/` (geometry), `render.rs` (Direct2D rendering) |
| Language-bar menu | `apps/tip/src/ui/langbar/menu.rs`, `MenuAction` in `crates/protocol`, `apps/host/src/service/mod.rs` |
| Keyboard layouts, Shuangpin schemes | `crates/engine/src/language/`, `crates/shuangpin/` |
| Punctuation | `crates/engine/src/engine/zhuyin/punctuation.rs`, `crates/engine/src/api.rs` |
| Mixed English input, digit runs | `crates/engine/src/engine/english/`, `crates/engine/src/engine/zhuyin/{digits.rs,digits_run.rs}` |
| Prediction | `crates/engine/src/engine/jobs/{prediction.rs,pred_job.rs}`, `crates/engine/src/predict/` |
| Semantic reranking and backends | `crates/engine/src/engine/jobs/rerank.rs`, `crates/engine/src/tinylm/` (`compute/`, `inference/{tree.rs,dual.rs}`, `cancel.rs`) |
| CPU/ISA benchmarks | `crates/engine/src/tinylm/compute/bench.rs`, `crates/engine/src/bin/shanjie-bench/`, `scripts/pack-bench.ps1`, `scripts/summarize-bench.py` |
| Caller permissions and field privacy | `apps/host/src/server.rs`, `apps/host/src/service/mod.rs`, `apps/tip/src/input/privacy_gate.rs`; see [Security and Privacy](security.md) |
| User learning | `crates/engine/src/engine/learning.rs`, `crates/engine/src/learn/`; see [storage and clearing](security.md#learning-storage-and-clearing) |
| Custom words | `crates/shuangpin/src/user_words.rs` (format and limits), `crates/engine/src/user_words.rs`, `crates/engine/src/engine/user_words.rs`, `apps/host/src/config/user_words.rs`, `apps/settings/src/user_words/`, `apps/settings/ui/user_words.slint`; see [ranking](behavior.md#custom-words) and [storage](security.md#custom-word-storage) |
| Model, index, and oneDNN loading | `crates/engine/src/assets/`, `crates/engine/src/lm/model/`, `crates/engine/src/tinylm/load.rs`, `scripts/build-onednn.ps1`; see [Data and Models](data.md) |
| Built-in chat-app and password-manager lists | `BUILTIN_CHAT_APPS`, `PASSWORD_MANAGERS` in `crates/protocol/src/ids.rs` (profile resolution in `apps/host/src/config/profile.rs`) |
