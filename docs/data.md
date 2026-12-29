# BopoMola Mini Data and Models

The host reads bundled assets relative to its executable. [`Assets::load_with_options`](../crates/engine/src/api.rs) constructs a shared core with no packs enabled, then loads the main language model, TinyLM (with the configured `AssetMode`, `InferenceBackend`, and `RerankThreads`), and the colloquial table. Each engine adds its selected packs and layout-specific state. The TIP does not load these models.

This document covers the Windows host and the standard build. See [learning storage](security.md#learning-storage-and-clearing) and [settings, imported files, and caches](security.md#settings-and-imported-files) for user data. For provenance and redistribution terms, see [Data, Model, and Asset Licenses](../LICENSES/data.md).

## Source and runtime files

| Repository location | What belongs here | How it reaches the host |
|---|---|---|
| `data/lexicon/` | Core lexicon, overlays, reading and scoring tables | Runtime tables and generated indexes copied to `dist/data/lexicon/`; raw core text sources (`mcbpmf-data.txt`, `overlay-add.tsv`, `sandhi-add.tsv`, `names-add.tsv`, `digits.tsv`) are compiled into `lexicon-core.sjlx` and omitted from standard builds (copied only with `-SkipIndexes`) |
| `data/packs/` | Optional word packs and their supplementary tables | Copied to `dist/data/packs/` (`*-add.tsv`, `*-boost.tsv`, `*-protect.tsv`); selected at engine construction |
| `data/opencc/` | Traditional–Simplified conversion tables and `SHA256SUMS` | Seven runtime tables (`CJK_Compatibility_Ideographs.txt`, `TWVariantsRevPhrases.txt`, `TWVariantsRev.txt`, `TSPhrases.txt`, `TSCharacters.txt`, `TWPhrasesRev.txt`, `STCharacters.txt`) are required by `build.ps1` and copied to `dist/data/opencc/` (`SHA256SUMS` and `TWVariants.txt` stay in the repository) |
| [`data/models.tsv`](../data/models.tsv) | Model release identifiers, attribution file, and checksums | Input to download and verification scripts, not runtime configuration |
| `data/lm/` | Downloaded model binaries and `colloquial-attribution.tsv` | Models copied to `dist/data/lm/`; `colloquial-attribution.tsv` copied to `dist/LICENSES/`; not tracked in Git |
| `data/onednn/` | Locally built `dnnl.dll`, `.sha256`, and `.provenance.json` | Optional in `build.ps1` (verified and copied to `dist/dnnl.dll` when present); required by `setup.iss`; not tracked in Git |

Keep text assets in UTF-8 with LF line endings. In particular, CRLF can cause `digits.tsv` to be rejected without a startup error. Preserve the repository's [line-ending rules](../.gitattributes).

## Lexicons and word packs

### Core and supplementary tables

The [text loader](../crates/engine/src/assets/lexicon.rs) reads `mcbpmf-data.txt`, then `overlay-add.tsv`, `sandhi-add.tsv`, and `names-add.tsv`, in that order, and applies `variant-order.tsv` to the merged core. Standard release builds compile those sources (and optional `digits.tsv`, plus curated word bits, refill prediction exclusions, and base character masses) into `lexicon-core.sjlx` and ship only `variant-order.tsv` alongside the runtime tables below. Without the five raw sources, `lexicon-core.sjlx` and `predidx-core.sjpi` are required at runtime; removing either fails startup instead of falling back to text.

The [engine constructor](../crates/engine/src/engine/lifecycle.rs) and [table loaders](../crates/engine/src/assets/tables.rs) distinguish missing optional inputs from invalid required inputs:

| File in `data/lexicon/` | Purpose and failure behavior |
|---|---|
| `demote.tsv` | Required score adjustments. Invalid rows or references fail the load. |
| `rerank-protect.tsv` | Required protection rules, checked against the assembled lexicon. |
| `std-exempt.tsv` | Required exemptions for reading scores, even when that scoring option is off. |
| `word-boost.tsv` | Optional word boosts. An absent table contributes nothing; a present but invalid or unreadable table fails the load. |
| `digits.tsv` | Optional digit/phonetic disambiguation. On the text path, a missing or unparseable file yields no digit table. A binary core embeds the table and does not require `digits.tsv` at runtime when present at build time; if `digits.tsv` is present on disk, its byte length must match the header (and a file appearing when marked absent fails loading). |
| `english.tsv`, `mixed-words.tsv` | Optional English detection and mixed-word tables. Standard builds also compile `english.tsv` into `english-auto.sjea` while keeping `english.tsv` in `dist/data/lexicon/` for source verification. If a text table is absent and no valid `.sjea` exists, its contribution is unavailable. |
| `english-next.tsv` | Optional next-word table. Absence is allowed; a read or parse error in a present file fails the load. |

The [English spelling table](../crates/engine/src/engine/english/index.rs) embeds `data/english-extra.txt` and `data/lexicon/names-english.txt` at compile time. Replacing just the installed text files does not update it.

With [Simplified Chinese output](behavior.md#simplified-chinese-output) enabled, the host [converts each commit](../apps/host/src/simplified.rs) using OpenCC tables verified against the embedded `SHA256SUMS`. It normalizes compatibility ideographs (`CJK_Compatibility_Ideographs.txt`), resolves Taiwan variants (`TWVariantsRevPhrases.txt`, `TWVariantsRev.txt`) with optional regional phrases taking precedence (`TWPhrasesRev.txt`), then simplifies phrases and characters (`TSPhrases.txt`, `TSCharacters.txt`). A failed optional table disables only the corresponding option. If a required conversion table fails to load or a converted commit exceeds the IPC frame limit, the host reports event 6 and keeps the original text.

The separate [context map](../apps/host/src/service/context.rs) applies only to the external document prefix of a [TinyLM rerank job](../crates/engine/src/engine/jobs/rerank.rs). It leaves the composition, n-gram scoring, prediction and learning inputs unchanged. All active modes map only Han characters absent from TinyLM's vocabulary to characters it knows:

- `Unique` requires a single Traditional source in `TSCharacters.txt`.
- `Bidirectional` also requires a unique reverse match in `STCharacters.txt`.
- `Variants` applies the bidirectional check after merging reviewed spelling variants such as `館` and `舘`. It leaves ambiguous characters such as `发` (`發` or `髮`) unchanged.

### Pack composition

The [pack list](../crates/engine/src/assets/mod.rs) binds nine mask bits to `<pack>-add.tsv` files. Packs are a separate layer, not part of the precompiled core. Changing the enabled mask rebuilds the engine, not the on-disk indexes.

- The [pack loader](../crates/engine/src/assets/packs.rs) processes `PACK_OOV` packs first, then the remaining packs, in `PACK_FILES` order within each group. Currently only `acg` is in the first group.
- Missing addition files are skipped. Other open errors fail the load. Across packs, the first occurrence of a valid (reading, word) pair wins. A duplicate within one file is still subject to validation. A `colloq` row cannot be added by a pack.
- Only enabled packs with an addition file can contribute `<pack>-protect.tsv` and `<pack>-boost.tsv`. Both are optional. Invalid supplementary tables fail the load. Pack boosts accept only `base` rows and may not repeat a boost from the core or an earlier pack.

## Language models

Use the files in the pinned manifest as a set. Include every listed file in a release, even if a loader accepts its absence.

| File in `data/lm/` | Role | Host loading rule |
|---|---|---|
| `bigram.sjlm` | Main vocabulary and n-gram scores | Required |
| `classes.sjc` | Word-class scores | Required; must match the main model |
| `kn.sjkn` | Kneser–Ney scores | The main loader permits absence, but the TinyLM pairing must agree on both presence and identity. Keep the paired file in the shipped set. |
| `trigram.sjt3`, `trigram-chat.sjt3` | Formal and Chat trigram scores, respectively | A missing table disables only that profile's trigram term. A present but invalid table fails when loaded. |
| `tinylm.sjtl` | Semantic reranking | Required at host startup, even if reranking is off in Settings |
| `colloquial.sjlm` | Separate bigram model for colloquial scoring | Required at startup; loaded without the main model's side tables |

The [main loader](../crates/engine/src/lm/model/load.rs) checks the initial profile's trigram table immediately. The other profile is deferred. On first use, `ensure_tri` caches the table, its absence, or a load error. The Mini host loads Chat first, then constructs its initial `InputService` engine with Formal. Both tables are therefore checked before the pipe opens. A present but invalid table in either profile can prevent startup; check the Windows Application log for source `BopoMolaMini`, event 5. Restart the host after replacing model files.

### Model compatibility

The following arrows point from a model to the files that record its identity in their headers:

```mermaid
flowchart LR
  BG["bigram.sjlm"] --> CL["classes.sjc"]
  BG --> KN["kn.sjkn"]
  BG --> TR["trigram.sjt3 / trigram-chat.sjt3"]
  BG --> TL["tinylm.sjtl"]
  KN --> TL
```

[Pairing](../crates/engine/src/tinylm/load.rs) uses SHA-256 values from the model headers. Replace dependent models with compatible builds; changing a checksum alone does not make independently trained files compatible.

The [colloquial scoring term](../crates/engine/src/tinylm/rerank/colloquial.rs) has a separate condition: it applies only to Chat with the TinyLM version identified by `PAIRED_TINYLM_SHA256`. A different but otherwise compatible TinyLM can load without enabling this term. When replacing TinyLM, verify that the scoring parameters apply to the replacement before changing the constant.

## Precompiled indexes

The [build script](../scripts/build.ps1) runs `shanjie-eval` to produce four derived files in `dist/data/`. Do not commit these files. The following absence rules apply to normal host lookup, not to an explicitly requested index path.

| Generated file | Inputs and contents | If absent |
|---|---|---|
| [`lexicon/lexicon-core.sjlx`](../crates/engine/src/lexicon/binary/mod.rs) | Five required core sources and optional `digits.tsv`; stores lookup tables, digit table, curated bits, refill prediction exclusions, base character masses, and source metadata | Build the core from text if the raw sources are present; otherwise startup fails. A remaining `.sjpi` cannot bind to a text-built core. |
| [`lexicon/english-auto.sjea`](../crates/engine/src/language/english/auto/binary.rs) | `english.tsv` (`SJEA0001`); stores arena strings, context spans, word entries, and character bigrams/trigrams | Parse `english.tsv` directly if present; otherwise English auto-detection is disabled. |
| [`lexicon/predidx-core.sjpi`](../crates/engine/src/predict/index/binary.rs) | Binary lexicon core, bigram model and capping rules; stores capped entries, overlay bits and prediction lookup tables | Stream the capping inputs and build the index in memory if `overlay-add.tsv` and `names-add.tsv` are present; otherwise startup fails. |
| [`lm/bigram.sjli`](../crates/engine/src/lm/model/index.rs) | Word offsets and context back-off weights for `SJLM0001` | Build the two tables on the heap. |

Build `.sjlx` before `.sjpi`. The prediction index requires the exact binary lexicon image and main model used to build it. A text-built core has no image identity. Loading an existing `.sjpi` against it fails with `LexiconNotMapped`, even if the source text is identical.

Keep the prediction index in release builds even when the [prediction row](behavior.md#prediction-row) is disabled. The engine prepares the capped core and lookup tables during model installation, including for digit disambiguation and decoding. Rebuilding them in memory adds startup work.

### Validation and versioning

- **Missing and invalid files:** An index the loader tries to use must open and pass its checks. A dangling link, malformed image, or incompatible binding is an error, not a missing file, and does not trigger a rebuild.
- **Lexicon:** The [binary loader](../crates/engine/src/lexicon/binary/decode.rs) requires `.sjlx` version 3 (`SJLX0001`), checks the image, layout, settings, derived sections (`CURATED_BITS` required on disk), and any present source file's byte length. Normal host startup allows built-in source files to be absent (for shipped installs without raw text), while refusing an optional source (`digits.tsv`) that appears after being marked absent, a present source whose size changed, or any non-`NotFound` I/O error. Explicit hash verification (`--lexicon-bin` and `predidx build`) requires every present-at-build source file to exist and match its SHA-256. Rebuild after a source edit even if the byte length is unchanged.
- **English auto-detection:** The `.sjea` loader checks `SJEA0001` version 1, section bounds, and the image SHA-256, and verifies any neighboring `english.tsv` against the recorded byte length and SHA-256.
- **Prediction:** The loader checks structure, content, the lexicon/model bindings and the derivation version. Increment `DERIVE_VERSION` when a change to ordering, numbering, capping, or other rules changes the derived tables for the same inputs.
- **Model:** The `.sjli` loader checks the model identity and compares offsets and back-off values directly against the model. `SJLM0002` ignores a neighboring `.sjli` and rejects an explicitly supplied one. The standard build invokes `lmidx build`, which does not support that model format.

## Loading modes and lifetime

[`AssetMode`](../crates/engine/src/storage/backing.rs) is fixed when the host creates shared assets via `Assets::load_with_options`. Switching modes requires a host restart. Both modes give identical scores.

- **`SpeedFirst` (`1`, host default in [`schema.rs`](../crates/config/src/schema.rs)):** Validate and keep read-only whole-file mappings for all large model and index files (including `english-auto.sjea` when present) for the lifetime of the loaded assets instead of reading through `BlockCache`.
- **`MemoryFirst` (`0`, engine enum default for CLI/tests):** Validate large files through temporary mappings, then read the non-TinyLM model and index files via `BlockCache` and stream `tinylm.sjtl` via positioned direct reads (`read_direct_exact_at`, bypassing `BlockCache`) into reusable `WeightScratch` buffers.

Do not truncate or rewrite an asset in place while the host can read it. Build a complete replacement set separately and restart the host when installing it. An engine rebuild for a layout or pack change reuses shared assets; it does not reload the model directory.

### Runtime INT8 weight cache

When `InferenceBackend::Int8` is selected, the [INT8 cache](../crates/engine/src/tinylm/compute/int8/cache.rs) stores pre-packed 128×16 weight packets in `%LOCALAPPDATA%\BopoMolaMini\cache\tinylm.sjtp` (`SJTP0001`, ~30 MiB for the shipped `d = 512` Q8 model):

- Requires a paired Q8 `tinylm.sjtl` with `d == 512` (otherwise falls back with `UnsupportedModel`). The cache header embeds `tinylm.sjtl`'s 64-byte hex SHA-256 and section layout.
- On startup, an existing file is checked for reparse points, exact byte length, header match, and packet-by-packet equivalence against `tinylm.sjtl`. Missing, stale (after a TinyLM update), or corrupt files are rebuilt atomically via a unique `.tmp` file hashed while writing, renamed into place, and verified by SHA-256 before sealing.
- `tinylm.sjtp` stays whole-file mapped read-only under `SpeedFirst` and is read via `BlockCache` after temporary validation mapping under `MemoryFirst` (under `MemoryFirst`, `tinylm.sjtl` is temporarily mapped only during cache verification or publication). Cache failures fall back to `OneDnn` (then `Plain`) with `CacheUnavailable`.

## Updating and rebuilding

| Change | Required action |
|---|---|
| Core source, variant order, or digit table | Regenerate `.sjlx` and then `.sjpi`. Keep `variant-order.tsv` in `dist/`; the other five raw sources stay in the repository. |
| `english.tsv` | Regenerate `english-auto.sjea` (`engauto build`) and keep `english.tsv` updated alongside it in `dist/data/lexicon/`. |
| Bigram model | Obtain compatible side tables and TinyLM. Regenerate `.sjli` and `.sjpi`. |
| KN side file or TinyLM | Check the model pairing and the Chat scoring condition. Neither change alone alters the core lexicon index. If the INT8 backend is enabled, `tinylm.sjtp` rebuilds automatically on the next host restart. |
| Word packs, runtime-only text tables, or OpenCC | Refresh the distributed files. These changes alone do not require new core indexes. |
| Embedded English lists | Recompile the engine and its consumers. |

From the repository root, run the steps relevant to the change:

1. [`pwsh scripts/fetch-models.ps1`](../scripts/fetch-models.ps1) checks local model bytes against the manifest and retrieves missing or mismatched files. Use `-LocalDir` for a local source.
2. [`pwsh scripts/verify-checksums.ps1`](../scripts/verify-checksums.ps1) checks OpenCC files against `data/opencc/SHA256SUMS` and validates `data/models.tsv`. It does not verify the downloaded model binaries.
3. [`pwsh scripts/build-onednn.ps1`](../scripts/build-onednn.ps1) (optional for local builds, required for release packaging with `scripts/setup.iss`) builds and verifies `data/onednn/dnnl.dll` plus its `.sha256` and `.provenance.json`.
4. [`pwsh scripts/build.ps1`](../scripts/build.ps1) recreates `dist/`, copies the runtime data directories and verified `dnnl.dll` (when present), generates Rust third-party notices, and builds the four indexes (omitting the five compiled raw core text sources from `dist/data/lexicon/`). `-SkipIndexes` skips index generation and copies those five raw text sources so `dist/` can still boot on the text path (any existing precompiled indexes in `data/lexicon/` and `data/lm/` are still copied). `-BinariesOnly` stages only the five Rust PE binaries.

A required asset failure during startup stops the host before it opens the pipe. If a settings change instead fails to [rebuild the engine](../apps/host/src/service/reload.rs), the host keeps the previous build settings and engine. Independent live settings can still take effect.
