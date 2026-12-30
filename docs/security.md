# BopoMola Mini Security and Privacy

The TIP runs inside the application receiving input. The resident host runs separately, owns the engine, and controls access to user learning. Settings writes user preferences and custom words directly and queries status or requests learning operations from the host. See [Architecture](architecture.md) for the process diagram and wire format.

What the caller may do and what the current input field permits are checked separately. A successful connection does not grant permission to learn, and an ordinary field does not lift the limits on a restricted caller.

## Connection and identity checks

The [host](../apps/host/src/server.rs) requires an unpackaged desktop process with a non-elevated, unrestricted Medium-integrity token outside AppContainer. It rejects session 0 and service accounts. [Settings](../apps/settings/src/helpers.rs) enforces the same startup self-check, and the TIP applies the same restrictions to starting a missing host. A process that cannot launch the host may still be able to use an existing one.

The local pipe name is `\\.\pipe\bopomola-mini-<user SID>-<session>`. The host requests the first pipe instance exclusively, rejects remote clients, and applies a pipe security descriptor. The name alone does not establish identity.

### Clients checking the host

Before sending `Hello`, the [TIP](../apps/tip/src/link/client/transport.rs) and [Settings](../apps/settings/src/pipe.rs) call the shared [`verify_host_pipe`](../crates/winutil/src/pipeio.rs) check to verify the pipe owner's SID and the server session against their own.

- Settings and non-AppContainer TIP clients also check the server process token: same user, exactly Medium integrity, neither restricted nor AppContainer. The executable must match the expected host beside the client binary.
- An AppContainer TIP uses the pipe owner and session checks without opening the server process. This exception does not grant additional host permissions.
- If a required check fails, discard the connection. A failed check does not mean that the host is absent.

### Host checking the client

The [protocol session](../crates/protocol/src/validate.rs) requires exactly one `Hello` as the first message. A protocol version mismatch receives `REFUSE_PROTO`; malformed frames, a missing greeting, or a second greeting close the connection.

The host obtains the client's token through the pipe, reverts impersonation, and checks the actual user SID and session. If reversion fails, the host exits. Identity fields in `Hello` do not grant privileges.

The host allows up to 64 pipe instances and four admitted connections per client. The client key is the AppContainer SID for container clients and the OS-reported PID otherwise. If a PID is unavailable, those connections share the fallback key `0`.

## Caller permissions

[Token checks](../crates/winutil/src/token.rs) determine the upper bounds in this table. The [input service](../apps/host/src/service/mod.rs) enforces them for each connection. “Read learning” means the engine may use learned entries for scoring, not that the client can retrieve the learning file.

| Operation after admission | Plain Medium | Other unrestricted desktop token at Medium or higher | Low integrity, restricted, or AppContainer |
|---|---|---|---|
| Type and select candidates | Yes | Yes | Yes |
| Use learned entries for scoring | Yes | Yes | No |
| Use custom words | Yes | Yes | Yes |
| Record learning or supply left context | Conditional | No | No |
| Clear learning through the host | Yes | Yes | No |
| Query active inference backend (`GetBackend`) | Yes | Yes | No |
| Request language-bar menu actions | Conditional | Conditional | No |
| Toggle the current application's Chat override (`ToggleThisAppChat`) | Conditional | No | No |

Plain Medium means exactly Medium integrity, non-elevated, unrestricted, and outside AppContainer. A package identity alone does not imply AppContainer. These permissions do not bypass the TIP's own connection checks or the field rules below.

- **Learning:** On a key, the host combines write permission with the request's `allow_learning` flag. Both a candidate pick and an active-composition mode switch (`SetAscii`) additionally require permission from the owning context's last key.
- **Custom words:** Every admitted caller can type custom words. A sandboxed program can send its own keys to the host and infer listed words from the returned candidates. It still cannot use learned entries.
- **Menu actions:** The host checks [action prerequisites](../apps/host/src/startup.rs) against current settings. Settings launches and preference writes are rate-limited separately. A configuration reply alone does not prove a requested toggle took effect.
- **Per-app Chat:** The language-bar menu no longer offers this toggle; users set per-application rules in Settings. The host still accepts `ToggleThisAppChat` from earlier TIP versions that remain loaded after an upgrade. The action additionally requires automatic profile selection and an eligible executable basename obtained by the host from the client process. A missing or blocked name cannot be replaced by a client-supplied name for this action.

The [profile resolver](../apps/host/src/config/profile.rs) uses process-local keyed hashes for lookups. An unverified `Hello.app_id` can inform scoring but cannot authorize writes. AppContainer clients skip per-app overrides. The host can retain a verified basename for the connection, and saved per-app preferences use executable names in the registry. See [profile selection](behavior.md#chat-and-formal-profiles).

## Field privacy and surrounding text

In TSF secure mode (`TF_TMAE_SECUREMODE`), the [text service](../apps/tip/src/com/service/lifecycle.rs) remains inactive and does not register its event sinks.

During normal operation the [TIP privacy gate](../apps/tip/src/input/privacy_gate.rs) samples TSF input scopes and checks the active Edit or RichEdit window for `ES_PASSWORD`. For multiple scopes, a password or PIN restriction takes precedence.

| Field verdict | Learning writes, left-context reads, automatic CJK spacing | Candidate UI | Mode hints |
|---|---|---|---|
| Ordinary field, or one whose kind cannot be read | Eligible | Eligible | Eligible |
| Email, login name, or private scope | Blocked | Eligible | Eligible |
| Password, PIN, or password-style control | Blocked | Hidden | Hidden |

The symbol keypad, full-width input, and the `Ctrl+Alt+G` Simplified Chinese toggle follow the mode-hint column. The symbol keypad additionally requires a text selection or an active composition.

Many applications provide no usable input scope for ordinary text fields. A missing property, a query error, an invalid value, or a list of more than 256 scopes therefore does not restrict the field. If an application does not identify a password field through either an input scope or `ES_PASSWORD`, the TIP treats it as an ordinary field, and a word selected there can be recorded in the local learning file.

When the host identifies a known password manager (`PASSWORD_MANAGERS` in [`ids.rs`](../crates/protocol/src/ids.rs)) from the client process, it denies learning writes and left context. The TIP independently blocks learning on key requests for known password managers or an unavailable executable name. The TIP also skips surrounding-text reads when process information is missing or privacy-blocked.

### Left context

The TIP considers reading text only for a character key with no modifiers or Shift alone, before composition starts and with no candidate selected. It checks the token, application, and [selection range](../apps/tip/src/document/doc.rs) before reading. It reads to the left of the selection start, excluding highlighted text.

The [sanitizer](../apps/tip/src/input/leftctx.rs) keeps text after the last hard boundary, drops unpaired surrogates, and limits ordinary context to 64 Unicode scalar values. Terminals contribute at most two trailing consecutive Han characters. The wire limit is 256 UTF-16 code units.

The host clears context for an ineligible caller. For an eligible caller, an empty payload means no update, so later keys can reuse the composition's initial context. Switching owners discards the old composition and clears its context.

## Learning storage and clearing

The host acquires an exclusive [`host.lock`](../apps/host/src/learn_lock.rs) under `%LOCALAPPDATA%\BopoMolaMini` before opening `learning\`. Another logon session can have its own host but cannot share that disk store concurrently. A lock or store-open failure leaves the new engine without persistence; authorized learning can still operate in memory.

The [Windows store](../crates/engine/src/learn/store/io.rs) pins the directory, checks ownership, and applies a protected user/SYSTEM DACL and a Medium mandatory label with no-read-up and no-write-up. It does not read through a reparse point or accept a multiply linked or foreign-owned learning file.

- `learning.tsv` is a local text file, not encrypted storage. It records context, reading, word, weight, and day. The size limit is 16 MiB.
- A missing file starts empty. An oversized or wrong-header regular file is quarantined as `learning.tsv.corrupt` if the safe rename succeeds. If safe quarantine fails, the store cannot be opened and learning remains in memory. Malformed individual records are skipped.
- A full rewrite rejects output over 16 MiB before replacing the existing file. It uses `learning.tsv.tmp` and replaces the destination by handle. An unsuccessful append triggers a full rewrite. An unsuccessful rewrite sets the cannot-save status.

### Clear requests

[Settings](../apps/settings/src/actions.rs) distinguishes three outcomes:

1. **Host replied:** Use the returned result. The engine clears memory and pending learns even if disk deletion fails. No open store or failed deletion means the clear cannot be reported as successful.
2. **Opening the pipe returned `ERROR_FILE_NOT_FOUND`:** [Offline clear](../apps/settings/src/clear_offline.rs) may run. Missing application or learning directories require no deletion. Otherwise it pins the directories, acquires the exclusive lock, and deletes only the three files named above after validating their handles.
3. **Verification, protocol, timeout, or other I/O failure:** Report the failure. Do not use offline deletion as a retry for these errors or a host refusal.

## Custom word storage

Custom words are stored in `%LOCALAPPDATA%\BopoMolaMini\user-words.tsv`, a local text file that is not encrypted. It records readings and words, up to 5,000 words and 1 MiB. The file is outside `learning\`: `host.lock` does not cover it, and clearing learning does not remove it.

- **Writing:** Only [Settings](../apps/settings/src/user_words/mod.rs) writes the file. It pins the directory, checks ownership, and creates `user-words.tsv.tmp` for exclusive use with a protected user/SYSTEM DACL and a Medium mandatory label with no-read-up and no-write-up. While holding the temporary file, it reads the current list, applies the edit, and replaces the file by handle. If Settings in another logon session is saving at that moment, the later edit fails and changes nothing.
- **Invalid content:** Settings reports the problem, with the line number for an invalid line, and blocks adding and deleting until the file is corrected or cleared, so an edit cannot drop the user's words. A file from a later format version can be neither edited nor cleared.
- **Reading:** The [host reader](../apps/host/src/config/user_words.rs) verifies the directory, ownership, link count, and size, and skips invalid lines. A missing file is an empty list. If the file is refused, unreadable, or in an unsupported format, the host keeps the list already loaded, or starts with an empty one, and writes event 6 with only the stage and error category.

## Settings and imported files

- The [registry store](../crates/config/src/registry.rs) opens key paths one component at a time without following registry links, treats only absent keys/values as defaults, and reports access, link, or type errors so read-modify-write paths do not overwrite user preferences. Settings values are sanitized by the schema.
- [Shuangpin import](../apps/settings/src/shuangpin_store/mod.rs) accepts local drive paths and files of 1–65,536 bytes. It checks the final path and file type on opened handles. The source probe permits supported cloud placeholders, not arbitrary reparse points.
- The importer validates the scheme, flushes a protected temporary file, and replaces `shuangpin-custom.dat` by handle before updating the registry. The [host reader](../apps/host/src/config/shuangpin.rs) independently verifies the directory and file, including ownership, link count, and size, using shared [filesystem helpers](../crates/winutil/src/fs.rs). If the custom scheme cannot be read or parsed, the host uses a built-in scheme.
- When the INT8 backend is enabled, the host pins `%LOCALAPPDATA%`, `BopoMolaMini`, and `cache` without following reparse points and checks directory ownership ([`learn_lock.rs`](../apps/host/src/learn_lock.rs)). The [INT8 cache](../crates/engine/src/tinylm/compute/int8/cache.rs) rejects reparse-point targets, verifies every packet against `tinylm.sjtl` on load, and publishes rebuilt caches via unique `.tmp` files checked by SHA-256 after atomic rename.

## Update check

The [update check](../apps/settings/src/update.rs) is the only code in the project that opens a network connection. It runs only when the user presses the update button on the About page of Settings. The TIP and host do not use the network.

- Each check sends a `HEAD` request over HTTPS to `github.com` for `/possible055/bopomola-mini/releases/latest`, using the Windows proxy settings. The User-Agent is the fixed name `BopoMola-Mini`. The request carries no version, settings, input, or learning data, and cookies and automatic redirects are disabled.
- A version is accepted only from a 302 response whose `Location` is this repository's release URL with a `vX.Y.Z` tag. A redirect to the release list means that no release exists. Any other response is reported as undetermined.
- Settings does not download or run installers. The download button opens a fixed URL in the default browser, never a URL returned by the server. Users still verify the installer with the instructions on the release page.

## Memory and diagnostics

Do not log keystrokes, composition text, candidates, surrounding text, learning records, custom words, or raw application identifiers. Keep input-bearing protocol messages free of `Debug` and keep panic payloads out of diagnostics.

Opt-in host tracing writes JSONL files under `%LOCALAPPDATA%\BopoMolaMini\debug\`. Events carry processing times, sizes, counts, model statistics and resource usage, not input or application names. Rotation targets 16 MiB per file and ten files. Older traces may contain plaintext; the analyzer filters legacy input fields before reporting or exporting. Upgrading does not sanitize existing files.

Preserve the cleanup paths for [IPC buffers](../apps/tip/src/link/client/connection.rs), host left-context buffers, [pending key metadata](../apps/tip/src/com/service/keyboard/pending.rs), and the [TinyLM prediction cache](../crates/engine/src/tinylm/inference/scratch.rs). These clear specific buffers on completion or drop; they do not guarantee erasure of every copy held by Windows or the calling application.
