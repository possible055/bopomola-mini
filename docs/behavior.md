# BopoMola Mini Input Behavior

This document defines how BopoMola Mini handles composition, candidate selection, and commits. Where these rules differ from upstream BopoMola, the Mini rules apply. See [Architecture](architecture.md) for the implementation and module boundaries.

## Prediction row

`Prediction` is enabled by default. Users can turn it off in Settings or from the language-bar menu.

| Keyboard Layout | Behavior When Enabled |
|---|---|
| Standard (Daqian), Eten | Shows next-word predictions and English completions beneath the composition |
| Shuangpin | English completions only |
| Pinyin | No effect |

Press `Tab` to focus the prediction row, then `Enter` or a digit key to choose a candidate. Candidates can also be selected with the mouse.

Predictions are computed asynchronously. If the next result is pending and no new candidates are available, the previous passive row stays visible for up to 100 ms. It cannot be clicked during that interval.

Two related settings apply only to Standard (Daqian) and Eten. Both are disabled by default:

- `Abbreviation` allows consonant-only input by omitting finals. It requires `Prediction`.
- `BrowserFirstSyllable` hides the passive prediction row on the first syllable in supported browsers. It does not hide an active selection or an English run, and it has no effect while `Abbreviation` is enabled.

## Mixed Chinese and English input

### Exact English candidate before a tone

With the Standard (Daqian) layout, mixed input enabled, and `Abbreviation` off, the engine checks the unfinished syllable at the end of the composition before a tone key or `Space` closes it. If the typed sequence consists of 2–30 lowercase ASCII letters and exactly matches an entry in `english.tsv`, the word appears first in the prediction row. This item appears even when `Prediction` is turned off.

Press `Tab` then `Enter` to fix the English word in the composition. Pressing `Space` or a tone key directly continues normal Chinese input.

### Letter casing

Direct English commits keep the exact casing typed by the user (e.g., `google` is not rewritten to `Google`). Alternate casings remain selectable from the candidate window.

### Preserving unfinished keys on symbols

With the Standard (Daqian) layout, mixed input enabled, and `Abbreviation` off, typing a symbol key (plain or `Shift` symbol, `Ctrl` punctuation, backtick leader, or numeric keypad) while an unfinished syllable or digit run is active keeps the typed keys in the composition instead of dropping them:

- Unfinished keys consisting only of digits or `-`, `.`, `/`, `,`, `;` are always preserved (e.g., `->`, `50%`, `18:`, `,>`).
- Unfinished keys containing letters are preserved when raw preedit (`EnglishRawPreedit`) is enabled (e.g., `su?`, `a>b`), and dropped when Zhuyin symbols are shown.
- `Shift` + letter always preserves any unfinished keys and starts an English run (e.g., `iPhone`).
- Pressing `Backspace` immediately after a symbol inserted by this rule deletes the symbol and restores the previous unfinished state (including an active digit run). Any intervening effective key expires the restore, and backtick leader does not restore on `Backspace`.

## Committing text

When an unfinished syllable is present, pressing `Enter` commits the current on-screen text as-is instead of ignoring the key. While the candidate window, punctuation menu, or symbol menu is open, `Enter` still acts on the menu.

### Waiting for semantic reranking

If a semantic rerank is pending for the current composition, the following keys wait up to 100 ms for the result. If the result is not ready, the current selection or text is committed.

| Keyboard layout | Keys that wait |
|---|---|
| Standard (Daqian), Eten | `Enter` with the candidate window closed; unmodified `Tab` with the candidate window closed while a prediction job is pending; and unmodified `Space` when set to “句末送出並加空白”, the window is closed, the caret is at the end of a nonempty composition, and no syllable is unfinished. |
| Shuangpin, Pinyin | Unmodified `Space` when the first candidate on the first page is selected and the candidate list is not expanded. |

The host does not use `ShiftEnterCommitOnly`. Settings no longer exposes the switch; existing registry values are preserved.

## Candidate ranking

### Stability while typing

Before a new background rerank completes, n-gram decoding prefers a candidate path whose prefix matches the currently displayed text, so earlier characters do not change back and forth (`X -> Y -> X`). This applies only when the displayed text includes a rerank choice, and only among the paths the rerank would consider; if none matches, the decoder's first path is shown.

- **Character matching:** The prefix is compared character by character over the syllables already shown. A word may extend past the end of that prefix, so `拖鞋` can continue as `拖鞋架` instead of being split into `拖鞋` + `價`.
- **Confident stretches:** If the decoder's first path is far enough ahead that the rerank would keep it, that path is shown at once and no earlier choice is kept for the stretch.

### Custom words

Users add words with their Bopomofo readings on the Custom Words page of Settings. Changes apply without restarting the host. An empty list does not affect candidate selection.

| Keyboard layout | Candidate order |
|---|---|
| Standard (Daqian), Eten | Custom words come before other words of the same length, newest first. When the window opens with prediction-row items, custom words follow the learned ones. |
| Shuangpin | Custom words are ranked by score together with other candidates. |
| Pinyin | Custom words are not used. |

- **Entries:** A word has 2–8 Han characters and one syllable with its tone for each character. Settings checks that each syllable exists, not that the character has that reading. The list holds up to 5,000 words, with at most 32 per reading.
- **Score:** A custom word scores -1.5 (log10), the same value as upstream. If the word is also in the lexicon or was learned as a new word, the highest score applies and the word is listed once.
- **Learning:** Picks are learned as usual. Where the user has already picked a homophone in the same context, the composition still shows that homophone instead of the custom word. Removing a custom word does not clear learning, so a word the engine has also learned can still appear.
- **Semantic reranking:** The rerank considers only paths that keep the custom words of the decoder's first path. It can change the surrounding text but does not replace those words.
- **Unfinished Shuangpin syllables:** When only the first key of the next syllable is typed, a matching custom word can rank ahead of common words.

See [Custom word storage](security.md#custom-word-storage) for the file and which programs can use the list.

### Chat and Formal profiles

A fixed global profile takes precedence over application-specific settings. In automatic mode, the host selects a profile in this order:

1. If the application cannot be identified, use Formal.
2. If a per-application override exists, use it. AppContainer clients skip this step.
3. Use Chat for applications on the built-in chat list and Formal for all others.

### Inference backends, loading modes, and threading

- `AssetMode` (`SpeedFirst`, `MemoryFirst`) and `RerankThreadMode` (`Single`, `Dual`) do not change candidate scores or selection; single- and dual-thread reranking are bit-identical for each backend.
- `InferenceBackend` options differ in speed and rounding. `Rust` (`Backend::Plain`) is bit-identical to upstream's portable kernel. `OneDnn` (default) has small FP32 rounding differences, which did not change candidate selections in the benchmark suites. `Int8` dynamically quantizes activations and may sometimes change candidate choices compared to the FP32 backends.

## Simplified Chinese output

`SimplifiedOutput` is off by default. Enable it in Settings, from the language-bar menu, or with `Ctrl+Alt+G`. Only committed text is converted to Simplified Chinese. Preedit and candidates stay in Traditional Chinese.

Two independent options apply only when `SimplifiedOutput` is on. Both are off by default:

- `SimplifiedPhrases` converts regional vocabulary within a single commit. For example, `記憶體` becomes `记忆体` by default or `内存` with this option on. Phrases cannot span commits.
- `SimplifiedContextMode` defaults to `Off`. Turning on “簡體前文正規化” in Settings selects `Variants`. This requires both `DemoteSensitive` and `Rerank`. TinyLM receives a normalized copy of the document text to the left of the composition for reranking. The document and the context used for learning are not rewritten.

## Visual hints

- `ModeHint` controls the floating mode popup (enabled by default) for both Chinese/English (`中`/`英` — on toggle, on the first typing key after a focus switch, and after 30 s idle while `ShiftToggle` is enabled) and Traditional/Simplified (`繁`/`簡` — on `Ctrl+Alt+G`). When disabled, the popup is never shown while the taskbar language-bar icon continues to update normally.
- The `"空白：英文斷開"` ("Space: break English") hint is removed during English input.
