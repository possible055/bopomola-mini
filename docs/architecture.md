# BopoMola Mini Architecture

BopoMola Mini (`善解 Mini`) is a Bopomofo (Zhuyin) / Shuangpin / Pinyin input method for Windows 10 22H2 and Windows 11 (x64, plus 32-bit WOW64), derived from BopoMola (`善解輸入法`) at upstream commit `def4424a`. This document describes the system layout, module boundaries, and invariants to preserve when making changes.

References to `docs/spec/...` in source comments point to upstream specifications, which are not included in this repository. For Mini-specific rules, see [Input Behavior](behavior.md), [Security and Privacy](security.md), and [Data and Models](data.md).

## 1. Principles

1. **Keep the TSF component thin; load models only in the resident host.** The input method DLL is injected into every process, so minimizing its footprint reduces the risk of destabilizing host applications.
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
  TIP <-->|"named pipe: keys, menu actions"| SVC
  SVC -->|"write menu-changed settings"| REG
  SET -->|"write settings"| REG
  REG -->|"change notification"| SVC
  SET -->|"pipe: clear learning data"| SVC
```

One resident host process runs per user logon session.

### 2.1 Keystrokes

1. The TIP translates each virtual key into a `Key` and sends it synchronously to the host over the named pipe (timeout: 500 ms).
2. `InputService` invokes `Engine::handle_key` and obtains an `Output`.
3. The TIP updates the composition and candidate window according to the response, or passes the key back to the application.

If a key was sent but **no reply bytes** arrive within 500 ms, the TIP keeps the connection and enters `PendingKey` for up to another 5 seconds. It suspends normal polling and checks for the late reply. A following key waits for the previous reply for up to the remaining deadline or another 500 ms, whichever is shorter. If the reply is still pending, the TIP consumes that following key without replaying it. `Esc` abandons the pending request locally.

### 2.2 Background Jobs

Semantic reranking and prediction each run on a dedicated worker thread. Most keystrokes do not wait for these jobs.

1. After handling a keystroke, the host dispatches pending background work and flags in its response that asynchronous results are in flight.
2. The TIP sends `Poll` every 30 ms for up to 600 ms. When both results are ready, reranking takes precedence. If applying the rerank schedules a new prediction, the host dispatches it before returning the snapshot. The snapshot and poll response both report the outstanding work.
3. If the composition changes while a job is in flight, stale results are discarded.

For the keys that wait for an in-flight rerank and the timeout behavior, see [Committing text](behavior.md#committing-text).

### 2.3 Settings

1. The Settings application writes directly to the registry. Language-bar menu actions send a `MenuAction` to the host, which validates and writes the value.
2. The host reloads settings and derives three views: `BuildConfig`, `LiveConfig`, and `ClientConfig`.
3. Changes to `BuildConfig` rebuild the engine; all other changes apply live.
4. The TIP learns of a settings update from the next response and fetches the updated `ClientConfig`.

### 2.4 Startup and Idle Behavior

- At logon, the `HKLM` `Run` entry launches the host. If the host is not running, a TIP inside a standard-privilege process starts it on demand; elevated, sandboxed, and packaged (MSIX) processes never launch it.
- After 60 seconds without input, or under system memory pressure, the host releases rebuildable transient caches.

## 3. Crate Layout

| Path | Responsibility |
|---|---|
| `crates/engine` | Core IME engine, language models, user learning, and `shanjie-eval` (precompiled index builder and sentence-decoding evaluator) |
| `crates/shuangpin` | Shuangpin scheme format and importer |
| `crates/config` | Settings schema, range validation, and registry I/O |
| `crates/protocol` | Host–client wire protocol and shared application identity |
| `crates/winutil` | Shared pipe, token, and file-security helpers |
| `crates/winres` | Executable version resources and icons (build-time only) |
| `apps/host` | Resident input service (`bopomola-mini-host.exe`) |
| `apps/tip` | TSF DLL built for both 64-bit (`x86_64`) and 32-bit (`i686`) |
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

- **`tip` does not depend on `engine` or `config`.** All settings it needs arrive from the host via `ClientConfig`.
- **`settings` does not depend on `engine`.** Importing Shuangpin schemes only requires `shuangpin`.
- **Every Rust source file is capped at 1,000 lines**, enforced by `scripts/check-file-lines.ps1`.

## 4. Engine

### 4.1 Public Interface

The host uses `crates/engine/src/api.rs` for construction, configuration and request handling. It also uses `engine` types and methods directly for state, learning and job management, plus `lm::Profile`, `flypy::ShuangpinScheme` and `tinylm::RerankLevel`.

| Type or Function | Purpose |
|---|---|
| `Assets` | Immutable lexicons and models; loaded once and reused across engine rebuilds |
| `BuildConfig` | Keyboard layout and enabled word packs |
| `LiveConfig` | All other live-updatable engine settings |
| `KeyContext` | Per-keystroke left context before the caret and whether learning is permitted |
| `Engine::from_assets` | Constructs an engine from `Assets` and both config structs |
| `apply`, `apply_changes` | Applies full settings or only changed fields |
| `handle_key`, `pick_with_context`, `set_ascii_with_context` | Key handling, candidate selection, and ASCII/Chinese mode toggle |
| `take_rerank_job`, `take_pred_job`, `apply_job` | Dequeues background jobs and applies completed results |

`AssetMode` (model loading strategy) belongs to `Assets` and requires restarting the host to take effect.

### 4.2 Internal Modules

| Module | Contents |
|---|---|
| `engine/` | Input state machine and flow; `dispatch.rs` routes keys to `zhuyin/`, `flypy/` (Shuangpin), and `pinyin/` |
| `engine/composition/`, `candidates/`, `english/`, `jobs/` | Composition state, candidate window, Chinese–English mixed input, and background jobs |
| `language/` | Keyboard layouts and phonetic/spelling rules |
| `lexicon/`, `assets/` | Lexicon lookup and loading of lexicons and word packs |
| `lm/` | N-gram models and full-sentence decoding |
| `tinylm/` | Semantic reranking model and colloquial scoring term |
| `predict/` | Prediction index, prediction queries, and digit-run disambiguation |
| `learn/` | User selection learning and persistence |
| `storage/` | Memory mapping, block cache, and SHA-256 |

### 4.3 Rerank Arithmetic

- Candidate sequences are merged into a prefix tree (`tinylm/inference/tree.rs`) so shared left contexts and candidate prefixes are evaluated once per stretch while preserving exact per-candidate `f64` LL summation order.
- Q8 weights are restored to FP32 in 128-row chunks into a reusable 1 MiB `WeightScratch` tile (reclaimed by `trim_memory`).
- The portable fallback (`Backend::Plain`, default for `shanjie-eval` and tests) uses runtime CPU dispatch across AVX-512F, AVX2, and scalar tiled Rust kernels without FMA; all three are bit-identical. **Do not enable FMA in `Backend::Plain` kernels or compile with `target-cpu=x86-64-v3`.**
- The Windows x64 host (`apps/host`) attempts once at `Assets` load time to load `<install_dir>\dnnl.dll` (slim sequential AVX2 `oneDNN` v3.14.2 with static CRT) via `LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32)`. When loaded on an AVX2+FMA CPU, `Backend::OneDnn` executes 128-row chunked `dnnl_sgemm` on a single thread and uses an AVX2+FMA `tanh` approximation (≤ 3 ULP) for GELU. Missing/invalid DLLs or CPUs without AVX2+FMA fall back permanently to `Backend::Plain`.

## 5. Host

- `server.rs` initializes the assets and service, then handles pipe transport: accepting connections, verifying caller identity, decoding requests, and encoding responses.
- `InputService::handle` under `service/` processes all messages. Tests call it directly without named pipes.
- **All connections share a single engine instance**, owned by `(connection, input field)`. When ownership switches, any prior composition is discarded.
- **Engine panics and internal errors are caught centrally in `InputService`**, which then resets the engine. Do not scatter panic/error recovery across individual call sites.
- **Engine rebuilds:** Construct the new engine outside locks, swap it in only when no composition is active, and drop the old engine outside locks. Load learning data at swap time so selections learned while waiting are not lost.
- **Lock ordering is `rebuild_lock` → `slot` → `config`.** Never hold `slot` and `config` simultaneously.
- Asset or service initialization failures attempt to write Windows Application event 5 (source `BopoMolaMini`) with only the stage and error category, then exit with code 5. Worker creation failures, failed menu writes and unreadable Simplified conversion tables use event 6. The host does not advertise Simplified output without a loaded table. Optional [performance tracing](security.md#memory-and-diagnostics) is independent of this event.

## 6. TIP

| Directory | Contents |
|---|---|
| `com/` | COM/TSF objects, registration, focus, key events, candidate actions, and timers |
| `document/` | Composition management, display attributes, and layout retries |
| `input/` | Key mapping, single-Shift toggle, CJK–Latin spacing, surrounding text, and privacy detection |
| `link/` | Named-pipe client and background-result polling |
| `ui/` | Candidate window, mode-hint popup, and language bar |

- **Keep non-Windows logic independently testable.** Isolate Windows API calls behind traits such as `Port`.
- **`link/` does not depend on `ui/`.**
- **Timeouts:** Two consecutive counted key timeouts trigger 10 seconds of pass-through. Entering `PendingKey` does not count; expiring the recovery window counts once. A successful key response clears the count. Normal poll timeouts and local escape do not increment it.
- **32-bit WOW64 build:** Compiled from the same crate for `i686-pc-windows-msvc` and connected to the same 64-bit host. Both DLLs share TSF registration metadata; unregistering one must not delete shared registry keys.

## 7. Settings

- All setting names, defaults, and valid ranges are defined centrally in `define_settings!` in `crates/config/src/schema.rs`.
- `SettingsStore` has two implementations: `RegistryStore` for production and `MemoryStore` for tests.
- **Write one value at a time** so concurrent edits from the language-bar menu and the Settings application do not overwrite each other.
- `Settings` is mapped to engine and TIP settings exclusively in the host's `map_settings()`.
- The Settings application has five pages: General, Candidates, Appearance, Learning, and About. Every change is persisted immediately.
- The host normally clears learning data. Settings uses [offline clear](security.md#clear-requests) only when opening the host pipe reports that it does not exist.

The host resolves the scoring profile for each application. See [Chat and Formal profiles](behavior.md#chat-and-formal-profiles) for the selection rules.

## 8. IPC and Security

The TIP and Settings communicate with the host through a local named pipe. The [protocol codec](../crates/protocol/src/codec.rs) uses little-endian frames up to 64 KiB, including the 16-byte header: total length, protocol version, message type, and sequence number.

A connection starts with `Hello` and `Welcome`. **Bump `PROTO` on any wire-format change.** A version mismatch causes refusal; restart affected applications to reload the TIP. A different build identifier with the same protocol instead puts the TIP into [compatibility mode](../apps/tip/src/link/client/compatibility.rs).

The host authorizes requests using the caller's token. The TIP applies additional field-level privacy rules. See [Security and Privacy](security.md) for peer verification, the permission matrix, and protection of user data.

## 9. Data and Models

The host loads the core lexicon and models once, then shares them across engine rebuilds. Pack selection changes the engine's lexicon layer. Model and index replacement requires a host restart.

See [Data and Models](data.md) for the [source files](data.md#source-and-runtime-files), [model compatibility](data.md#model-compatibility), [index dependencies](data.md#precompiled-indexes), and [loading modes](data.md#loading-modes-and-lifetime).

## 10. Build and Installation

- The release workflow runs CI and packages `dist\` with [Inno Setup](../scripts/setup.iss). It checks installation, upgrade and removal before publishing the offline installer. Optional learning import runs as the original user.
- `scripts/build.ps1` builds x64 binaries and the 32-bit WOW64 TIP, generates the three precompiled indexes, and stages everything into `dist\`. Unless `SHANJIE_BUILD_ID` or `SHANJIE_VERSION` is supplied, the script generates one build ID for all binaries in that invocation. Follow the [rebuild rules](data.md#updating-and-rebuilding) when changing data or models.
- `scripts/install.ps1` installs into `C:\Program Files\BopoMola Mini` and registers both TIP DLLs via `System32\regsvr32.exe` and `SysWOW64\regsvr32.exe`.
- Start `install.ps1 -CopyUpstreamLearning` unelevated. It elevates only the machine installation and copies the file as the invoking user after successful setup. It refuses to import from an already elevated shell.
- **The C runtime is statically linked.** The TIP DLL must load on machines without the Visual C++ Redistributable installed.
- Run Clippy on `i686-pc-windows-msvc` before pushing so the 32-bit build never regresses silently.

## 11. Identity and Licensing

All identifiers are distinct from upstream BopoMola so both IMEs can be installed side by side. Identifiers are defined centrally in `crates/protocol/src/ids.rs`; never duplicate them elsewhere.

| Item | Value |
|---|---|
| Display name | `善解 Mini` |
| Registry key | `HKCU\Software\BopoMolaMini` |
| User data directory | `%LOCALAPPDATA%\BopoMolaMini` |
| Executables | `bopomola-mini-host.exe`, `bopomola-mini-settings.exe` |
| TIP DLLs | `bopomola_mini_tip.dll`, `bopomola_mini_tip32.dll` |

- **User learning is isolated from upstream.** Passing `-CopyUpstreamLearning` during installation performs a one-time copy; both stores evolve independently afterward.
- **Unofficial status must be disclosed.** Apache-2.0 does not grant trademark rights to the upstream name.
- **`LICENSE` and `LICENSES/` must be distributed with the binaries.**
- **Do not remove the `AboutSlint` widget from the About page** — it is a condition of the Slint royalty-free license.
- **Do not copy code from GPL or LGPL projects** (e.g., `weasel`, `windows-chewing-tsf`, `libchewing`).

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
| Mixed English input, digit runs | `crates/engine/src/engine/english/`, `crates/engine/src/engine/zhuyin/digits.rs` |
| Prediction | `crates/engine/src/engine/jobs/prediction.rs`, `crates/engine/src/predict/` |
| Semantic reranking | `crates/engine/src/engine/jobs/rerank.rs`, `crates/engine/src/tinylm/` |
| Caller permissions and field privacy | `apps/host/src/server.rs`, `apps/host/src/service/mod.rs`, `apps/tip/src/input/privacy_gate.rs`; see [Security and Privacy](security.md) |
| User learning | `crates/engine/src/engine/learning.rs`, `crates/engine/src/learn/`; see [storage and clearing](security.md#learning-storage-and-clearing) |
| Model and index loading | `crates/engine/src/assets/`, `crates/engine/src/lm/model/`, `crates/engine/src/tinylm/load.rs`; see [Data and Models](data.md) |
| Built-in chat-app list | `BUILTIN_CHAT_APPS` in `apps/host/src/config/profile.rs` |
