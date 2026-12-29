# BopoMola Mini 基準測試指南

本文說明如何測量引擎和打字的反應時間、如何打包跨設備測試套件，以及如何與上游 BopoMola 比較。指令都在專案資料夾以 PowerShell 7 執行。公開基準資料集位於 `eval/bench/suite-v1/` 與 `eval/bench/suite-v2/`，雜湊由 `eval/bench/SHA256SUMS` 驗證。測量結果與測試環境見 [Benchmarks](benchmark.md)（英文）。

## 跨設備基準測試（快速建置與可攜套件）

要在多台沒有安裝 Rust、CMake 或 Git 的 Windows x64 電腦上比較效能，先在建置用的電腦執行單一指令打包可攜套件（需要 Rust、Visual Studio C++ Build Tools、CMake，以及已登入的 `gh` CLI 或 `-LocalModelDir`）：

```powershell
pwsh scripts\pack-bench.ps1
```

腳本會依序檢查雜湊、下載缺少的語言模型、建置或驗證 `dnnl.dll`（未安裝 CMake 時可加 `-SkipOneDnn`）、編譯測試程式與預編譯索引，並輸出至 `build\bench-kit\`，不需要先執行 `scripts\build.ps1` 或安裝 32 位元建置目標。可用 `-Target engine` 或 `-Target typing` 只打包其中一種測試。

`build\bench-kit\` 內含：

- `shanjie-bench.exe`、`typing-bench.exe`、測試專用 `bopomola-mini-host.exe` 與 `bopomola_mini_tip.dll`（及 `dnnl.dll`）
- `data\`：語言模型、詞庫、詞包、OpenCC 對照表與預編譯二進位索引
- `datasets\`：`dev302.txt`（預設）、`typing76.txt`、`probe.txt`、`fw.txt`、`user-reported.txt` 與 `variants.tsv`
- `scripts\`：`summarize-bench.py`、`analyze-trace.py`、`bench_compare.py`
- `manifest.json`（SHA-256 校驗清單）、`run-bench.ps1` 與 `run-typing-bench.ps1`

把整個 `build\bench-kit\` 複製到各台測試電腦（只需 PowerShell 7），以**同一份套件與相同選項**執行。腳本開始前會逐一核對 `manifest.json`：

```powershell
cd bench-kit
pwsh run-bench.ps1 -Suite full
pwsh run-typing-bench.ps1 -CleanState
```

- `run-bench.ps1` 預設測 `dev302` 並套用 `variants.tsv`，結果寫入 `results\engine\<電腦名稱>-<時間戳>\`；可用 `-Datasets typing76 -Sentences all` 等切換內附資料集。
- `run-typing-bench.ps1` 預設以產品預設設定打 `dev302` 24 句（240ms 與 120ms 各兩輪），也可指定 `-A backend=onednn -B backend=int8`；加 `-CleanState` 會在結束後清除測試專用的登錄機碼與 `%LOCALAPPDATA%\BopoMolaMiniBench\`。結果寫入 `results\typing\<電腦名稱>-<時間戳>\`。
- 測試電腦若有安裝 Python 3，執行完會直接產生該目錄的 `summary.md` 與 `summary.csv`；未安裝時仍會保留完整原始結果。

將各台電腦的 `results\` 收回有 Python 3 的電腦後，即可彙整跨設備報表：

```powershell
python scripts\summarize-bench.py <engine結果目錄...> --md engine-report.md --csv engine-report.csv
python scripts\analyze-trace.py --typing <typing結果目錄...> --md typing-report.md --csv typing-report.csv
```

若打字測試同時跨電腦又比較不同後端（例如各機皆測 `-A backend=onednn -B backend=int8`），彙整時加上 `--factor cpu --factor method`。

## 效能基準測試（`shanjie-bench`）

`shanjie-bench` 用來比較不同 CPU、指令集（ISA）、推論後端與執行緒數的速度和選字結果。建置前先執行 `pwsh scripts\fetch-models.ps1`。要測試 oneDNN 時，也請先執行 `pwsh scripts\build-onednn.ps1` 或 `pwsh scripts\build.ps1`。

```powershell
cargo build --locked --release -p bopomola-engine --bin shanjie-bench --features bench-isa
```

`shanjie-bench` 提供四個子命令：

- `probe`：顯示 CPU 的核心配置（包含 P/E 核心）、快取大小，以及支援的後端與 ISA。
- `micro`：測量線性層、logits、權重還原與 GELU 等個別運算的時間。
- `replay`：重播按鍵，記錄重排時間、CPU 時間、記憶體用量和延遲分位數，並以 FP32 `plain` 為基準比較 `ΔLL` 與選字結果。
- `matrix`：依 `--suite quick` 或 `--suite full` 執行各種組合，輸出每次的結果與 `<cpu>-bundle.json`。各組會輪流執行，減少溫度和背景程式的影響。

例如比較三種後端，並把結果寫入 `build\bench-results\`：

```powershell
target\release\shanjie-bench.exe matrix --suite quick --skip-micro
```

`replay` 與 `matrix` 的常用選項：

- `--sentences N|all`：從資料集平均取 N 句。`matrix` 預設為 24 句（`quick`）或 100 句（`full`）。
- `--rerank each|final`：每次按鍵解碼後都重排（預設，與實際打字相同），或只在句尾重排一次。
- `--asset-mode speed|memory`：資料載入模式，預設為 `speed`（速度優先）。`matrix` 可用 `--asset-mode speed,memory` 同時測兩種模式，各組輪流執行。
- `--base-exe FILE`（僅 `matrix`）：加入另一個版本的 `shanjie-bench.exe` 一起輪流執行，用來比較程式修改前後的差異。請在修改前先複製一份執行檔。

各後端執行相同的重排工作，請先比較重排的總時間、CPU 時間與記憶體峰值。p50／p90／p95 附樣本數供參考；樣本少時，p95 只由少數幾次決定。

要在多台電腦測試時，請依[跨設備基準測試](#跨設備基準測試快速建置與可攜套件)執行 `pwsh scripts\pack-bench.ps1`，再用 `scripts\summarize-bench.py` 整理報表：

```powershell
python scripts\summarize-bench.py <結果目錄或JSON檔...> --md report.md --csv report.csv
```

報表只對句子與設定相同的結果計算倍率，條件不同時會列出原因。舊格式的 `replay` 結果會略過，需要重新測量。

## 自動打字測試

`shanjie-bench` 只測量引擎。如果要測量經過 TIP DLL 與 host 的反應時間，可以用 `scripts\typing-bench.ps1` 自動打同一組句子，比較 A、B 兩種設定。需要 PowerShell 7、Python 3，並先執行過 `pwsh scripts\build.ps1`：

```powershell
pwsh scripts\typing-bench.ps1 -A backend=onednn -B backend=int8
```

預設打 24 句，依序以下列兩個標準檔位測量。每個檔位依 A、B、B、A 的順序各執行兩輪，比較兩組設定合計約需 20 分鐘。測量期間請避免執行其他耗用 CPU 的工作。

| 檔位 | 每鍵平均間隔 | 約當速度 | 依據 |
| :--- | ---: | ---: | :--- |
| 一般 | 240 毫秒 | 每分鐘 80 字 | [16.9 萬人英文打字研究](https://www.pokristensson.com/pubs/DhakalEtAlCHI2018.pdf)的平均（239 毫秒） |
| 快速 | 120 毫秒 | 每分鐘 159 字 | 同一研究中最快 10% 的平均 |

目前沒有合適的注音按鍵間隔研究，因此參考英文打字的間隔，並以資料集平均每字 3.14 鍵（含聲調）換算字數。各鍵的間隔會隨機增減最多 25%，Enter 則固定在最後一鍵的一個間隔後按下。所有按鍵時間都在開始打字前由亂數種子算出，A、B 完全相同。

結果與 `summary.md` 會寫入 `build\typing-bench\results\<時間戳>\240ms\` 與 `120ms\`，內容包括：

- 按鍵到顯示組字、按鍵到更新候選窗、句尾最後一鍵到文字穩定，以及 Enter 到送出文字的時間。
- 重排時間、取消比例與送出逾時次數。
- host 與應用程式的 CPU 時間，以及 host 的載入時間、私有記憶體峰值、打字期間的工作集與工作集峰值。
- 同一設定重複執行的差距。兩組設定的差異不大於這個差距時，視為無法分辨。

同一資料夾的 `summary.csv` 提供每次執行的完整數值。

`-A` 與 `-B` 以逗號分隔多個設定，未指定的項目使用產品預設值：

| 設定 | 可用的值 |
| :--- | :--- |
| `backend` | `onednn`、`rust`、`int8` |
| `threads` | `1`、`2` |
| `asset` | `speed`、`memory` |
| `kit` | 另一個版本的測試檔案所在資料夾 |

`-B` 可用分號列出多組設定，每組都會和 `-A` 比較。執行順序為正序一輪、反序一輪，時間隨組數增加：

```powershell
pwsh scripts\typing-bench.ps1 -A backend=onednn -B "backend=rust; backend=int8"
```

比較程式修改前後的差異時，先在修改前保存一份測試檔案：

```powershell
pwsh scripts\typing-bench.ps1 -KitOnly -KitDir build\typing-bench\before
```

修改後再執行：

```powershell
pwsh scripts\typing-bench.ps1 -A kit=build\typing-bench\before -B backend=onednn
```

其他常用選項：

- `-Dataset`：指定資料集路徑或內建名稱（`dev302`、`typing76`、`probe`、`fw`、`user-reported`），預設為 `dev302`。
- `-IntervalMs`：只測其中一個檔位，例如 `-IntervalMs 240`，或以逗號列出其他間隔。
- `-Sentences`、`-Rounds`、`-Seed`：調整句數、輪數與節奏的亂數種子。句數或輪數太少時，兩次執行之間的差異可能大於要比較的差異，建議不要低於預設值。
- `-Factor`：A、B 有兩個以上的項目不同時，預設不計算差異。確定要一起比較時，列出這些項目，例如 `-Factor method,threads`。可用的值為 `cpu`、`method`（後端）、`threads`、`asset_mode`、`affinity`、`build` 與 `engine`（上游或 Mini）。

要在沒有開發工具的其他電腦執行打字測試，請使用 `pwsh scripts\pack-bench.ps1` 產生的 `build\bench-kit\run-typing-bench.ps1`（見[跨設備基準測試](#跨設備基準測試快速建置與可攜套件)）。要與其他時間或其他電腦的結果比較時，請維持相同的檔位、句子、句數、種子與文體，並比較按鍵與候選窗的時間、CPU 時間和記憶體；測試的總時間由打字速度決定，不能用來比較。

這項測試不會安裝或註冊任何程式。它使用專用的 host、`HKCU\Software\BopoMolaMiniBench` 設定與 `%LOCALAPPDATA%\BopoMolaMiniBench\` 資料夾，不會讀寫已安裝版本的設定與選字記憶，測試結束後可以刪除。按鍵由工具直接交給 TIP，因此時間不包含 Windows 傳送按鍵與螢幕顯示的延遲。

## 與上游比較

上述兩種測試都可以加入[上游 BopoMola](https://github.com/Nanako0129/BopoMola)，用相同的句子和按鍵進行比較。

### 建置上游

需要 Git，並先執行過 `pwsh scripts\build.ps1`：

```powershell
pwsh scripts\upstream-bench.ps1
```

腳本會從 GitHub 下載上游 v1.3.2 的原始碼到 `build\upstream\src\`，以上游自己的建置選項編譯，並把測試檔案放在 `build\upstream\kit\`。整個 `build\upstream\` 約需 1 GB。語言模型直接使用 `dist\data\lm\` 內的檔案，與上游使用的模型不同時會停止。

為了進行自動打字測試，腳本會套用 [`typing-bench.patch`](../apps/upstream-bench/typing-bench.patch)，只修改下載的副本：

- 改用測試專用的名稱、設定與資料夾，不會碰到已安裝的上游版本。
- 讓未安裝的 TIP DLL 也能由測試工具載入。

要測試其他版本時，先將 `build\upstream\` 改名或移除，再以 `-Version` 指定版本標籤。修補檔與測試程式依 v1.3.2 撰寫，用於其他版本時可能需要修改。

### 比較引擎

先依[效能基準測試](#效能基準測試shanjie-bench)建置 `shanjie-bench`，再執行：

```powershell
target\release\shanjie-bench.exe matrix --suite quick --skip-micro --threads 1 --upstream-exe build\upstream\kit\upstream-bench.exe --upstream-modes memory,speed,speed --out-dir build\bench-results\upstream
```

```powershell
python scripts\summarize-bench.py build\bench-results\upstream --md build\bench-results\upstream\summary.md --csv build\bench-results\upstream\summary.csv
```

`--upstream-modes` 指定上游的資料載入模式，預設為 `memory,speed`。同一模式列兩次時會各測一次，兩者的差距就是這次測量的雜訊。結果在報表的「Upstream Comparison」一節，建議依想回答的問題選擇比較對象：

| 想知道的事 | 上游 | Mini |
| :--- | :--- | :--- |
| 使用者以預設設定得到的差異 | `memory`（上游預設） | `onednn` 1T（Mini 預設） |
| 相同載入模式下，Rust 運算程式的差異 | `speed` | `plain` 1T |
| 更換後端的效果 | 不需要 | `plain`、`onednn` 與 `int8` 互相比較 |

### 比較實際打字

先讓上游和自己比較，了解這台電腦的雜訊：

```powershell
pwsh scripts\typing-bench.ps1 -A kit=build\upstream\kit -B kit=build\upstream\kit
```

再比較兩邊的預設設定：

```powershell
pwsh scripts\typing-bench.ps1 -A kit=build\upstream\kit -B backend=onednn -Factor engine,asset_mode
```

上游只能另外指定 `asset`，例如 `-A kit=build\upstream\kit,asset=speed`；沒有指定時使用上游預設的 `memory`。

### 判讀限制

- 小於雜訊的差異視為無法分辨。雜訊以同一設定重複測量的差距估計。
- 上游的 host 固定使用單一執行緒，請與 Mini 的 1T 比較。
- 兩邊各自使用自己的詞庫與詞包，因此選字結果不同時，原因不一定是引擎。
- 打字報表顯示各次執行送出的文字不同時，先查看各次的候選窗次數（表中的 `n`）與答對句數。同一設定的某一次明顯偏少時，可能是該次執行異常，請重新測量。
- 重排次數或位置不同時，報表不會計算單筆倍率，並會列出不一致的筆數。此時只能比較整體的 CPU 時間與記憶體。
- 記憶體要同時看私有記憶體與工作集。速度優先模式會將較多資料檔映射到記憶體，主要增加工作集，私有記憶體不一定會反映。報表的「WS / Peak WS」分別是使用中的工作集與工作集峰值；記憶體優先模式的峰值多半出現在載入時，之後會下降。
- 打字測試的時間都從應用程式端測量。兩邊都會關閉診斷追蹤，因此報表沒有重排時間、取消比例與逾時次數。
- 候選窗的時間包含 TIP 查詢結果的間隔（上游 30 毫秒、Mini 15 毫秒），不能全部視為引擎速度的差異。
- 結果只代表測試時的 CPU、版本與句子，換一台電腦需要重新測量。

上游的打字測試使用 `HKCU\Software\shanjie-bench` 設定與 `%LOCALAPPDATA%\shanjie-bench\` 資料夾，測試結束後可以刪除。
