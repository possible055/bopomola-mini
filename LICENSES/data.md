# Data, Model, and Asset Licenses

BopoMola Mini source code is licensed under `Apache-2.0` (see the root `LICENSE` file). This document summarizes the license, provenance, and required attribution for all data files, language models, and binary assets tracked in this repository or packaged into `dist/` by `scripts/build.ps1`.

- **Verbatim software & permissive data notices:** [`THIRD-PARTY-NOTICES.txt`](THIRD-PARTY-NOTICES.txt)
- **Statically linked Rust dependency notices:** `LICENSES/THIRD-PARTY-RUST-NOTICES.txt` (generated at build time by `scripts/generate-rust-notices.ps1` from `Cargo.lock`)
- **Colloquial corpus per-video and per-sentence attributions:** `LICENSES/colloquial-attribution.tsv` (fetched from upstream release `sj-cl-2-69k` and verified against `data/models.tsv`)
- **Slint UI toolkit license:** [`Slint-Royalty-free-2.0.md`](Slint-Royalty-free-2.0.md)
- **Ministry of Education (R.O.C.) dictionary notices:** [`MOE-dict-revised-terms.txt`](MOE-dict-revised-terms.txt) and [`MOE-dict-concised-terms.txt`](MOE-dict-concised-terms.txt)

**Distribution scope:** `scripts/build.ps1` copies only runtime allowlisted files into `dist/data/` (runtime tables `variant-order.tsv`, `demote.tsv`, `rerank-protect.tsv`, `std-exempt.tsv`, `word-boost.tsv`, `english.tsv`, `mixed-words.tsv`, and `english-next.tsv` in `data/lexicon/`, compiled binary indexes `lexicon-core.sjlx`, `predidx-core.sjpi`, and `bigram.sjli`, model files in `data/lm/`, each pack's `*-add.tsv`, `*-boost.tsv`, and `*-protect.tsv` in `data/packs/`, and the runtime OpenCC tables listed in §3), plus `LICENSE` and `LICENSES/` (including `colloquial-attribution.tsv` and generated `THIRD-PARTY-RUST-NOTICES.txt`). The five core text sources compiled into `lexicon-core.sjlx` (`mcbpmf-data.txt`, `overlay-add.tsv`, `sandhi-add.tsv`, `names-add.tsv`, and `digits.tsv`) are not distributed as raw text in standard builds (they are copied only with `-SkipIndexes`), though their contents remain inside the compiled indexes and all source licenses and attributions below still apply. Build-time, provenance, and checksum files (including `data/lexicon/chewing-symbols.dat`, `data/lexicon/tw-conv.tsv`, `data/opencc/SHA256SUMS`, `data/packs/*.json`, and `data/packs/*-sources.tsv`) are not distributed in `dist/`. Top-level `data/english-*.txt` files are not copied into `dist/`; `data/english-extra.txt` and `data/lexicon/names-english.txt` are compiled directly into `bopomola-engine`.

## 1. Core Lexicon and English Tables

| Path | Description and Sources | License | Shipped |
| --- | --- | --- | --- |
| `data/lexicon/mcbpmf-data.txt` | Base lexicon from McBopomofo 3.1.1 `data.txt` (phrase corpus derived from `libtabe` `tsi.src`). | `MIT` (`libtabe`: BSD) | No (compiled into `lexicon-core.sjlx`) |
| `data/lexicon/sandhi-add.tsv` | Tone-sandhi, fusion, neutral-tone, and colloquial (`colloq`) readings derived from `mcbpmf-data.txt`. Rule basis: MOE Concised Dictionary and 1999 MOE pronouncing standard; `colloq` word selection informed by MOE Revised Dictionary (no dictionary strings redistributed). | `MIT` (MOE reference: `CC-BY-ND-3.0-TW`) | No (compiled into `lexicon-core.sjlx`) |
| `data/lexicon/overlay-add.tsv` | Core overlay built from Wikimedia 2026-10-01 titles (Chinese Wikipedia, English/Chinese Wiktionary), CC-CEDICT Traditional headwords (`補詞`), Fandom slang (`slang-add.tsv`), manual entries, and reading refills. Readings informed by MOE Concised Dictionary. Contains 19,607 fixed `萌典補詞` rows from MOE Revised Dictionary (via Moedict `dict-revised`). | `CC-BY-SA-4.0`; `萌典補詞` rows `CC-BY-ND-3.0-TW` | No (compiled into `lexicon-core.sjlx`) |
| `data/lexicon/slang-add.tsv` | Internet slang terms from Chinese Wikipedia, Wiktionary, Fandom (PTT 鄉民百科, 迷因 Wiki), and public forum usage counts (merged into `overlay-add.tsv`). | `CC-BY-SA-4.0` (Fandom `CC-BY-SA-3.0` via later-version clause) | Repo only |
| `data/lexicon/overlay-manual.tsv`, `overlay-drop.tsv`, `overlay-twin-keep.tsv`, `reading-refill.tsv` | Upstream curation and reading-refill tables (reading decisions informed by MOE dictionaries; no dictionary text included). Rows merged into `overlay-add.tsv` or `names-add.tsv` inherit `CC-BY-SA-4.0`. | `CC0-1.0` | Repo only |
| `data/lexicon/names-add.tsv`, `names-sources.tsv`, `names.json`, `names-collisions.tsv`, `names-kept-c.tsv` | Always-on proper-noun layer (brands, venues, transit stations, hospitals, companies, trails, schools) from name-suggestion-index (NSI), Chinese Wikipedia / Wikidata, MOE school directories, and 47 Taiwan Open Government datasets. | `CC-BY-SA-4.0` + `BSD-3-Clause` (NSI) + Taiwan OGD v1 (see §6.2) | No (`names-add.tsv` compiled into `lexicon-core.sjlx`) |
| `data/lexicon/names-creators.tsv`, `names-stores.tsv`, `names-schools.tsv`, `names-manual.tsv`, `names-readings.tsv` | Upstream proper-noun curation inputs (entries appended to `names-add.tsv` inherit `CC-BY-SA-4.0`). | `CC0-1.0` | Repo only |
| `data/lexicon/demote.tsv`, `std-exempt.tsv` | Project-authored demotion and reading-exemption tables (`std-exempt.tsv` reading selection informed by MOE Concised & Revised Dictionaries; no dictionary text included). | `CC-BY-SA-4.0` | Yes |
| `data/lexicon/variant-order.tsv`, `rerank-protect.tsv`, `word-boost.tsv`, `mixed-words.tsv`, `mixed-words-sources.tsv`, `names-english.txt` | Project-authored ordering, protection, boost, mixed-word, and proper-noun English casing tables (`names-english.txt` is also compiled into `bopomola-engine`). | `CC0-1.0` | Runtime tables only (not `mixed-words-sources.tsv` or `names-english.txt`) |
| `data/lexicon/tw-conv.tsv` | Upstream Simplified-to-Taiwan character/phrase conversion evidence table built from public Taiwanese forum counts (build-time reference, unused at runtime). | `Apache-2.0` | Repo only |
| `data/lexicon/digits.tsv` | Digit-context frequency counts from Chinese Wikipedia (2026-10-01), Mozilla Common Voice (`CC0-1.0`), and Tatoeba (`CC-BY-2.0-FR`). | `CC-BY-SA-4.0` | No (compiled into `lexicon-core.sjlx`) |
| `data/lexicon/english.tsv` | Mixed-input English frequency table from the `bigram.sjlm` corpus plus count-1 word entries from ESDB, NSI, GitHub Linguist, Homebrew, and Wikidata. | `CC-BY-SA-4.0` + permissive component notices (see `THIRD-PARTY-NOTICES.txt`) | Yes |
| `data/lexicon/chewing-symbols.dat` | Unmodified `misc/symbols.dat` from `libchewing-data` (commit `f02d98c29aff9e0c471becad15b665d53aedcc77`; unused on Windows). | `CC-BY-4.0` | Repo only |
| `data/lexicon/lexicon-core.sjlx`, `predidx-core.sjpi` | Precompiled binary lexicon and prediction indexes generated at build time from the core lexicon tables above. | Inherits source lexicon licenses (`MIT`, `CC-BY-SA-4.0`, `CC-BY-ND-3.0-TW`, `BSD-3-Clause`, OGD v1) | Generated in `dist/` |
| `data/english-extra.txt` | Project-authored English casing list plus brand casings from NSI and Wikidata. Compiled into `bopomola-engine`. | `CC0-1.0` + `BSD-3-Clause` (NSI) | Embedded in binary |
| `data/english-brands.txt`, `english-programming.txt`, `english-nopredict.txt` | Upstream build-input English word lists (NSI, Wikidata, GitHub Linguist, Homebrew, and project-authored filter list). | `CC0-1.0` + `BSD-3-Clause` (NSI), `MIT` (Linguist), `BSD-2-Clause` (Homebrew) | Repo only |

## 2. Optional Word Packs (`data/packs/`)

Only each pack's `*-add.tsv` (and optional `*-boost.tsv`, `*-protect.tsv`) is copied into `dist/data/packs/` and loaded when enabled in Settings; remaining files are provenance logs or upstream curation inputs kept in the repository only.

| Pack | Files | Sources | License |
| --- | --- | --- | --- |
| **ACG** (`acg`) | `acg-add.tsv`, `acg-sources.tsv`, `acg.json`, `acg-manual.tsv`, `acg-exclude.tsv`, `acg-collisions.tsv`, `acg-groups.tsv`, `acg-v040-words.txt`, `acg-kept-c.tsv`, `acg-keep-both.tsv`, `acg-removed.tsv`, `acg-counts.tsv`, `acg-yield.tsv` | Chinese Wikipedia conversion groups (`Module:CGroup/*`, `Template:CGroup/*`), anime titles, character lists, and manual entries. | `CC-BY-SA-4.0` |
| **IT & AI** (`it`) | `it-add.tsv`, `it-sources.tsv`, `it.json`, `it-collisions.tsv` (`it-manual.tsv`, `it-readings.tsv`: `CC0-1.0`) | NAER computer-science terminology datasets (15416, 15275), Chinese Wikipedia IT/AI categories & conversion groups, and manual entries. | `CC-BY-SA-4.0` + Taiwan OGD v1 (NAER) |
| **Film Quotes** (`quotes`) | `quotes-add.tsv`, `quotes.json`, `quotes-manual.tsv` | Short verified clauses from public film quotes (2–10 characters). | `CC0-1.0` (list/table; original quote copyrights remain with their rights holders) |
| **Memes & Slang** (`meme`) | `meme-add.tsv`, `meme-sources.tsv`, `meme.json`, `meme-allow.tsv`, `meme-collisions.tsv`, `meme-readings.tsv`, `meme-extra-readings.tsv` | Fandom (迷因 Wiki, PTT 鄉民百科), Chinese Wikipedia, and public forum usage counts (terms & readings only). | `CC-BY-SA-4.0` (Fandom `CC-BY-SA-3.0` via later-version clause) |
| **Beauty** (`beauty`) | `beauty-add.tsv`, `beauty-sources.tsv`, `beauty.json`, `beauty-collisions.tsv`, `beauty-readings.tsv`, `beauty-exclude.tsv` | Term strings filtered by public forum usage counts (no definitions or source prose). | `CC0-1.0` |
| **Medical** (`medical`) | `medical-add.tsv`, `medical-boost.tsv`, `medical-sources.tsv`, `medical.json`, `medical-tfda-split.tsv` (`medical-protect.tsv`, `medical-manual.tsv`, `medical-collisions.tsv`, `medical-readings.tsv`, `medical-exclude.tsv`: `CC0-1.0`) | NAER medical terminology datasets, TFDA drug permit dataset, Chinese Wikipedia medical categories, and public forum usage counts. | `CC-BY-SA-4.0` + Taiwan OGD v1 (NAER, TFDA) |
| **Legal** (`legal`) | `legal-add.tsv`, `legal-boost.tsv`, `legal-sources.tsv`, `legal.json` (`legal-protect.tsv`, `legal-collisions.tsv`, `legal-readings.tsv`, `legal-exclude.tsv`: `CC0-1.0`) | Ministry of Justice statutory/regulatory open-data files, Chinese Wikipedia legal categories, and public forum usage counts. | `CC-BY-SA-4.0` + Taiwan OGD v1 (MOJ) |
| **Astrology** (`astro`) | `astro-add.tsv`, `astro-boost.tsv`, `astro-sources.tsv`, `astro.json` (`astro-protect.tsv`, `astro-manual.tsv`, `astro-collisions.tsv`, `astro-readings.tsv`, `astro-exclude.tsv`: `CC0-1.0`) | Chinese Wikipedia astrology/divination categories & redirects (2026-10-01 dump), public forum usage counts, and manual entries. | `CC-BY-SA-4.0` |
| **Anime Meme Quotes** (`acgmeme`) | `acgmeme-add.tsv`, `acgmeme.json`, `acgmeme-manual.tsv` | Independently verified short clauses (2–10 characters). | `CC0-1.0` (list/table; original quote copyrights remain with their rights holders) |

## 3. Traditional-to-Simplified Conversion Tables (`data/opencc/`)

| Path | Source | License | Shipped |
| --- | --- | --- | --- |
| `TSCharacters.txt`, `TSPhrases.txt`, `CJK_Compatibility_Ideographs.txt`, `TWVariantsRevPhrases.txt`, `TWPhrasesRev.txt` | Unmodified [OpenCC ver.1.4.2 dictionaries](https://github.com/BYVoid/OpenCC/tree/ver.1.4.2/data/dictionary). | `Apache-2.0` | Yes |
| `STCharacters.txt` | Unmodified OpenCC ver.1.4.2 dictionary for optional rerank context normalization. | `Apache-2.0` | Yes |
| `TWVariants.txt` | Unmodified OpenCC ver.1.4.2 source for the reverse table. | `Apache-2.0` | No |
| `TWVariantsRev.txt` | Derived by BopoMola Mini from all `TWVariants.txt` mappings and reverse preferences. Run `python scripts/update-opencc.py <reference>` with the text export of OpenCC ver.1.4.2's `TWVariantsRev.ocd2` to rebuild and compare. | `Apache-2.0` | Yes |

Attribution: OpenCC contributors. The repository includes SHA-256 digests for all eight tables in `data/opencc/SHA256SUMS`.

## 4. Language Models (`data/lm/`)

Binary model files are not tracked in Git; they are downloaded from upstream BopoMola GitHub Releases and verified against `data/models.tsv` (`Apache-2.0` manifest) by `scripts/fetch-models.ps1`. None of the models contain private conversation data or raw source prose.

| File (Upstream Release Tag) | Description and Training Corpus Summary | License |
| --- | --- | --- |
| `bigram.sjlm` (`sj-lm-7-9.7m`) & generated `bigram.sjli` | Primary n-gram model and build-time index. Word counts from Chinese Wikipedia (2026-10-01, 200k articles), Mozilla Common Voice zh-TW (`CC0-1.0`), Tatoeba (`CC-BY-2.0-FR`), synthetic colloquial sentences (`gpt-oss-120b`, `Apache-2.0` weights), public g0v Slack `#rand0m` (`CC0-1.0`), and public Taiwanese forum counts. Vocabulary includes core lexicon and packs. | `CC-BY-SA-4.0` |
| `classes.sjc` (`sj-wc-6-512c`), `kn.sjkn` (`sj-kn-2-397k`) | Word-class clustering and Kneser–Ney continuation counts derived from the same corpus counts as `bigram.sjlm`. | `CC-BY-SA-4.0` |
| `trigram.sjt3` (`sj-cx-3-7.7m`), `trigram-chat.sjt3` (`sj-cx-3-950k`) | Pruned trigram tables for formal (Wikipedia + spoken pool) and chat (full `bigram.sjlm` corpus) profiles. | `CC-BY-SA-4.0` |
| `tinylm.sjtl` (`sj-sr-10-31m`) | Int8 character-level semantic reranker trained on the `bigram.sjlm` corpus sources plus OPUS OpenSubtitles v2018 Traditional Chinese subtitles (training only; no subtitle text stored). | `CC-BY-SA-4.0` |
| `colloquial.sjlm` (`sj-cl-2-69k`) | Colloquial word/pair counts from the spoken pool plus 143,895 public colloquial sentences: WildChat-1M Taiwan subset (`ODC-BY-1.0`), YODAS zh000 subtitles (`CC-BY-3.0`), Tatoeba zh-TW (`CC-BY-2.0-FR`), and MASSIVE zh-TW (`CC-BY-4.0`). Per-video and per-sentence attributions are distributed in `LICENSES/colloquial-attribution.tsv` (fetched from release `sj-cl-2-69k`). | `CC-BY-SA-4.0` |

## 5. Application Assets (`assets/`)

| Path | Description | License |
| --- | --- | --- |
| `assets/profile.ico` | Vermilion "解" seal icon for the Windows input-method list, drawn for BopoMola Mini. The glyph is rasterized from Yuji Boku (Copyright 2021 The Yuji Project Authors, `https://github.com/Kinutafontfactory/Yuji`, `OFL-1.1`); the OFL note for `assets/shanjie.ico` below applies. | `Apache-2.0` |
| `assets/shanjie.ico` | Multi-resolution Windows icon from upstream BopoMola. The "解" glyph outline derives from Noto Serif CJK TC Black (Adobe / Google, `OFL-1.1`). Per SIL OFL 1.1 FAQ 1.1 and 1.13 (`https://openfontlicense.org/ofl-faq/`), rasterized icons and artwork are not Font Software and are not subject to the OFL. (Separately, `bopomola-mini-settings.exe` embeds the Inter font via Slint's `i-slint-common` `shared-fontique` feature; its `OFL-1.1-RFN` license and notice are included in `LICENSES/upstream-rust/slint-inter/` and `LICENSES/THIRD-PARTY-RUST-NOTICES.txt`.) | `Apache-2.0` |

## 6. Required Attributions

### 6.1 Creative Commons and Open Data Corpora

All `CC-BY-SA-4.0` files listed above are licensed under the **Creative Commons Attribution-ShareAlike 4.0 International License** (`https://creativecommons.org/licenses/by-sa/4.0/`). **Indication of changes (per CC BY-SA 4.0 §3(a)(1)(B)):** the distributed lexicons, word packs, and language models are modified/adapted from the upstream sources listed below—specifically, headwords and readings were extracted, filtered, deduplicated, annotated, aggregated into word/n-gram counts, or trained and compiled into BopoMola binary formats (no original Wikipedia/Wiktionary/subtitle prose is redistributed, except the unmodified `萌典補詞` headwords noted in §6.3). Required source attributions:

- **Wikipedia and Wiktionary contributors** (`CC-BY-SA-4.0`, `https://creativecommons.org/licenses/by-sa/4.0/`) — `overlay-add.tsv`, `slang-add.tsv`, `names-add.tsv`, `digits.tsv`, `english.tsv`, `acg`, `it`, `meme`, `medical`, `legal`, `astro` packs, and all `data/lm/` models. (Wikidata structured data is `CC0-1.0`.)
- **CC-CEDICT contributors** (published by MDBG, version 2026-11-30, `https://www.mdbg.net/chinese/dictionary?page=cc-cedict`, `CC-BY-SA-4.0`) — Traditional headwords in `overlay-add.tsv` (`補詞` rows).
- **PTT 鄉民百科 contributors** and **迷因 Wiki contributors** (Fandom, `CC-BY-SA-3.0`, used under `CC-BY-SA-4.0` via the Section 4(b) later-version clause) — `slang-add.tsv`, `overlay-add.tsv`, and `meme` pack.
- **Tatoeba contributors** (`https://tatoeba.org`, `CC-BY-2.0-FR`, `https://creativecommons.org/licenses/by/2.0/fr/`) — `digits.tsv`, `english.tsv`, and `data/lm/` models (36,839 sentences across 208 authors in `colloquial.sjlm`).
- **OPUS OpenSubtitles v2018** (`http://www.opensubtitles.org/`) — training corpus for `tinylm.sjtl`. Citation: P. Lison and J. Tiedemann, *OpenSubtitles2016: Extracting Large Parallel Corpora from Movie and TV Subtitles*, LREC 2016.
- **WildChat-1M (Taiwan subset, 3,491 sentences)** — Allen Institute for AI (`https://huggingface.co/datasets/allenai/WildChat-1M`), **Open Data Commons Attribution License v1.0** (`ODC-BY-1.0`, `https://opendatacommons.org/licenses/by/1-0/`) — `colloquial.sjlm`.
- **YODAS zh000 Traditional subtitles (90,080 sentences from 1,138 videos)** — ESPnet (`https://huggingface.co/datasets/espnet/yodas`), **CC-BY-3.0** (`https://creativecommons.org/licenses/by/3.0/`) — `colloquial.sjlm`. Per-video IDs and URLs are listed in `LICENSES/colloquial-attribution.tsv` (source release: `https://github.com/Nanako0129/BopoMola/releases/tag/sj-cl-2-69k`).
- **MASSIVE zh-TW (13,485 sentences)** — Amazon.com, Inc. (`https://huggingface.co/datasets/AmazonScience/massive`), **CC-BY-4.0** (`https://creativecommons.org/licenses/by/4.0/`) — `colloquial.sjlm`.
- **libchewing-data** (`CC-BY-4.0`) — see [`THIRD-PARTY-NOTICES.txt`](THIRD-PARTY-NOTICES.txt) Section 9 (repo-only `data/lexicon/chewing-symbols.dat`).

### 6.2 Taiwan Open Government Data License v1 Attributions

The datasets listed below are released to the public under the **Open Government Data License, Version 1** (政府資料開放授權條款第 1 版, `https://data.gov.tw/license`) and are used in accordance with its terms.

**`data/lexicon/names-add.tsv`** (per-file hashes and row counts recorded in `data/lexicon/names.json`):
- **Ministry of Education, Department of Statistics (教育部統計處)** (retrieved Oct 2026, Academic Year 115): Directory of Colleges and Universities (〈大專校院名錄〉, Dataset 6091); Directory of Senior Secondary Schools (〈一般高級中等學校名錄〉, Dataset 6089).
- **47 Open Government Datasets across 30 Provider Agencies** (retrieved Nov 2026):
  - **Taiwan Railway Corporation (國營臺灣鐵路股份有限公司):** TRA Official Station Registry (〈臺鐵車站基本資料〉, 33425).
  - **National Land Surveying and Mapping Center, MOI (內政部國土測繪中心):** THSR Stations (〈高鐵車站地標〉, 73225); TRA & Alishan Forest Railway Stations (〈鐵路車站地標〉, 73226); Light Rail Stations (〈輕軌捷運車站地標〉, 73230); Metro Stations & Exits (〈捷運車站地標〉, 73233).
  - **Taipei Rapid Transit Corporation (臺北大眾捷運股份有限公司):** Taipei Metro Station Registry (〈臺北捷運車站基本資料〉, 131734).
  - **Department of Rapid Transit Systems, Taipei City Government (臺北市政府捷運工程局):** Taipei Metro Network Point GeoJSON (〈臺北捷運路網車站點位〉, 121140).
  - **Taoyuan Metro Corporation (桃園市政府桃園捷運公司):** Taoyuan Airport MRT Stations (〈桃園機場捷運車站資料〉, 128394).
  - **Taichung Mass Rapid Transit Corporation (臺中捷運股份有限公司):** Taichung Metro Green Line Stations (〈臺中捷運綠線車站資料〉, 144164).
  - **Mass Rapid Transit Bureau, Kaohsiung City Government (高雄市政府捷運工程局):** Kaohsiung Metro Red/Orange Line Stations (〈高雄捷運紅橘線車站資料〉, 88233); Kaohsiung Circular LRT Stations (〈高雄環狀輕軌車站資料〉, 102184).
  - **National Health Insurance Administration, MOHW (衛生福利部中央健康保險署):** NHI Contracted Medical Centers (〈醫學中心〉, 39280); Regional Hospitals (〈區域醫院〉, 39281); District Hospitals (〈地區醫院〉, 39282).
  - **Bureau of Labor Insurance, MOL (勞動部勞工保險局):** MOHW-Accredited Hospitals & Teaching Hospitals (〈衛生福利部評鑑合格之醫院名單〉, 6271).
  - **Medical Affairs Bureau, MND (國防部軍醫局):** Military Hospitals Directory (〈國軍醫院基本資料〉, 136354).
  - **Financial Supervisory Commission (金融監督管理委員會):** FSC Financial Institutions Headquarters (〈金融機構基本資料（總機構）〉, 6041).
  - **Securities and Futures Bureau, FSC (金融監督管理委員會證券期貨局):** TWSE Listed Companies (〈上市公司基本資料〉, 18419); TPEx OTC Companies (〈上櫃公司基本資料〉, 25036); TPEx Emerging Companies (〈興櫃公司基本資料〉, 28568); Public Reporting Companies (〈公開發行公司基本資料〉, 28567); Securities Firms (〈證券商基本資料〉, 20765); Securities Firm Headquarters (〈證券商總公司基本資料〉, 11545).
  - **Banking Bureau, FSC (金融監督管理委員會銀行局):** Financial Holding Companies & Direct Subsidiaries (〈金融控股公司及直接投資之子公司〉, 28775).
  - **Insurance Bureau, FSC (金融監督管理委員會保險局):** Insurance Companies Directory (〈保險公司基本資料〉, 7186).
  - **Ministry of Culture (文化部):** National Museums Directory (〈全國博物館名錄〉, 6242); Local Cultural Museums Directory (〈全國地方文化館名錄〉, 6244).
  - **Bureau of Audiovisual and Music Industry Development, MOC (文化部影視及流行音樂產業局):** 2025 National Cinema Locations (〈2025年全國電影院位置資料〉, 22213).
  - **Council of Indigenous Peoples (原住民族委員會):** Indigenous Local Cultural Museums (〈臺灣原住民族地方文化館〉, 164242); Indigenous-Related Museums (〈原住民族相關博物館〉, 164266).
  - **Tourism Administration, MOTC (交通部觀光署):** Private Amusement Parks (〈民營遊樂園基本資料〉, 38257); Scenic Spots Database (〈觀光資訊資料庫-景點〉, 7777).
  - **Industrial Development Administration, MOEA (經濟部產業發展署):** National Tourism Factories Directory (〈全國觀光工廠名錄〉, 6848).
  - **Forestry and Nature Conservation Agency, MOA (農業部林業及自然保育署):** Nature Trails Directory (〈自然步道基本資料〉, 71520); National Forest Recreation Areas (〈所轄森林遊樂區基本資料〉, 37675).
  - **National Park Service, MOI (內政部國家公園署):** National Park Trails (〈國家公園內遊憩資訊-步道簡介〉, 9963); National Park Recreation Sites (〈國家公園景點-遊憩據點〉, 9968).
  - **Taipei City Market Administration Office (臺北市市場處):** Taipei Night Markets & Vendor Clusters (〈臺北市攤販集中場〉, 121594).
  - **Department of Economic Development, Taoyuan (桃園市政府經濟發展局):** Taoyuan Tourist Night Markets (〈桃園市內觀光夜市〉, 25965).
  - **Department of Land Administration, Taoyuan (桃園市政府地政局):** Taoyuan Public Land Readjustment Zones (〈桃園市公辦市地重劃區〉, 46397).
  - **Economic Development Bureau, Taichung (臺中市政府經濟發展局):** Taichung Registered Night Markets (〈臺中市列管夜市〉, 85028).
  - **Tainan City Government (臺南市政府):** Tainan Historical Place-Name Crosswalk (〈臺南市地名舊稱對照〉, 140066).
  - **Economic Development Bureau, Tainan (臺南市政府經濟發展局):** Tainan Permitted Night Markets (〈臺南市已取得設置許可夜市名冊〉, 53634).
  - **Land Administration Bureau, Tainan (臺南市政府地政局):** Tainan Public Land Readjustment Projects (〈臺南市政府公辦市地重劃執行情形〉, 53421).
  - **Economic Development Bureau, Kaohsiung (高雄市政府經濟發展局):** Kaohsiung Night Markets Registry (〈高雄市攤集場名冊〉, 47005).
  - **Land Administration Department, New Taipei City (新北市政府地政局):** New Taipei Public Land Readjustment Results (〈新北市公辦市地重劃成果〉, 125432); Private Land Readjustment Results (〈新北市自辦市地重劃成果〉, 123714).

**Optional Word Packs:**
- **`data/packs/it-add.tsv`:** National Academy for Educational Research (國家教育研究院) — Computer Science Terminology (〈電子計算機學術名詞〉, Dataset 15416) and Cross-Strait Computer Science Terminology (〈兩岸對照名詞—計算機學術名詞〉, Dataset 15275).
- **`data/packs/medical-add.tsv`:** National Academy for Educational Research (國家教育研究院) medical terminology datasets; Taiwan Food and Drug Administration, MOHW (衛生福利部食品藥物管理署) All Drug Permits Dataset (〈全部藥品許可證資料集〉); dataset hashes recorded in `data/packs/medical.json`.
- **`data/packs/legal-add.tsv`:** Ministry of Justice (法務部) Chinese Statutes and Regulations Open Data Files (〈中文法規_法律資料檔〉, 〈中文法規_命令資料檔〉); dataset hashes recorded in `data/packs/legal.json`.

### 6.3 Ministry of Education (R.O.C.) Dictionary Notices

Required attributions under Section 1(3) of each dictionary's Public License Notice (`CC-BY-ND-3.0-TW`; full verbatim notices in [`MOE-dict-revised-terms.txt`](MOE-dict-revised-terms.txt) and [`MOE-dict-concised-terms.txt`](MOE-dict-concised-terms.txt)):

- `中華民國教育部（Ministry of Education, R.O.C.）。《重編國語辭典修訂本》（版本編號：dict_revised_2015_20260625）網址：http://dict.revised.moe.edu.tw/`
- `中華民國教育部（Ministry of Education, R.O.C.）。《國語辭典簡編本》（版本編號：dict_concised_2014_20260929）網址：http://dict.concised.moe.edu.tw/`

## 7. Benchmark Datasets (`eval/bench/`)

Frozen benchmark datasets tracked in the repository for reproducible cross-device and cross-version testing (`scripts/pack-bench.ps1` and `scripts/typing-bench.ps1`). Checksums are verified against `eval/bench/SHA256SUMS` (`Apache-2.0`). None of these files are shipped in `dist/` or release installers.

| Path | Description and Sources | License | Shipped |
| --- | --- | --- | --- |
| `eval/bench/suite-v1/dev302.txt`, `typing76.txt`, `probe.txt` | Upstream BopoMola project-authored development, typing, and tone-sandhi probe sentence sets (`suite-v1`). | `CC0-1.0` | Repo / bench kit only |
| `eval/bench/suite-v1/variants.tsv` | Lenient evaluation variant pairs (`也作／亦作` headword pairs from MOE Revised Dictionary via `g0v/moedict-data` `dict-revised`, commit `a6dc997`); contains unmodified dictionary headword strings only (no definitions). Evaluation use only; see §6.3 and [`MOE-dict-revised-terms.txt`](MOE-dict-revised-terms.txt). | `CC-BY-ND-3.0-TW` | Repo / bench kit only |
| `eval/bench/suite-v2/fw.txt`, `user-reported.txt` | Upstream BopoMola project-authored function-word sentences and user-contributed typo sentences (`suite-v2`). | `CC0-1.0` | Repo / bench kit only |
