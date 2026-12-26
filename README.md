# BopoMola Mini（善解 Mini）

Windows 的智慧注音輸入法。依整句前後文選字，可以直接中英混打，所有運算都在你的電腦上完成。

> **非官方版本。** 本專案修改自 [BopoMola（善解輸入法）](https://github.com/Nanako0129/BopoMola)，與原作者無關。使用上的問題請勿回報給原作者。

## 這是什麼

善解 Mini 是善解輸入法的 Windows 精簡版。它沿用原版的選字核心、詞庫與語言模型，拿掉其他平台的程式和自動更新等周邊功能。

支援標準注音、倚天注音、雙拼和漢語拼音，64 位元與 32 位元的應用程式都能使用。

## 為什麼要用

- **整句選字**：依前後文挑選同音字，打字稍停時再用小型語言模型校正一次。
- **中英混打**：不必切換輸入法就能夾雜英文，並保留你輸入的大小寫。
- **預測與補完**：組字時列出接續的詞和英文單字。
- **台灣用語**：內建台灣常用詞與地名、機構名稱，另有 ACG、資訊科技、醫療、法律等 9 個詞包可以開關。
- **記住你的選字**：改選過的字會依前後文記錄，只存在本機。
- **不需要網路**：選字、預測和記憶都在本機執行，輸入內容不會上傳。
- **可以和原版並存**：設定、選字記憶與安裝位置都各自獨立。

需要 macOS、Linux、ARM64 或自動更新時，請改用[原版善解](https://bopomola.dev/)。

## 系統需求

- Windows 10 22H2 或 Windows 11，x64 處理器
- 約 290 MiB 的安裝空間（若改用量化加速 INT8 推論後端，另需約 30 MiB 本機快取空間）
- 安裝與移除時需要系統管理員權限

## 安裝

先到 [GitHub Releases](https://github.com/possible055/bopomola-mini/releases) 查看版本。若有 `BopoMola-Mini-v版本號-Setup.exe`，安裝前可依發行頁面的指令用 GitHub CLI 驗證建置來源。請以一般使用者身分開啟安裝檔，依提示允許提升權限。安裝時可以選擇匯入原版善解的選字記憶，不會覆寫 Mini 已有的記錄。更新後請登出再登入 Windows。

## 從原始碼建置與安裝

若尚無安裝檔，或要使用自行修改的版本，請依下列步驟建置。

### 1. 準備工具

- [PowerShell 7](https://learn.microsoft.com/powershell/scripting/install/installing-powershell-on-windows)
- [Rust](https://rustup.rs/)，以及 Visual Studio Build Tools 的「使用 C++ 的桌面開發」
- [GitHub CLI](https://cli.github.com/)，用來下載模型，第一次使用前先執行 `gh auth login`
- [CMake](https://cmake.org/)（選用，建議搭配 Ninja），用來建置預設推論後端使用的精簡 `oneDNN` 函式庫；略過時仍可正常建置，常駐服務會改用內建的 Rust 後端

接著加入 32 位元的建置目標：

```powershell
rustup target add i686-pc-windows-msvc
```

### 2. 下載模型並建置

在專案資料夾執行：

```powershell
pwsh scripts\fetch-models.ps1
```

若要啟用預設的 oneDNN 加速後端（或使用 `scripts\setup.iss` 打包安裝檔），先建置 `dnnl.dll`：

```powershell
pwsh scripts\build-onednn.ps1
```

接著建置並整理執行檔、資料與預編譯索引至 `dist\`：

```powershell
pwsh scripts\build.ps1
```

### 3. 安裝

以**系統管理員身分**開啟 PowerShell 7，在專案資料夾執行：

```powershell
pwsh scripts\install.ps1
```

會安裝到 `C:\Program Files\BopoMola Mini`。

要匯入記憶時，請在**一般權限**的 PowerShell 7 執行以下指令，取代上面的安裝指令（只在 Mini 還沒有記憶檔時複製原版記憶）。只有安裝程式檔案與註冊輸入法時會要求提升權限，記憶檔會由原本的使用者複製。

```powershell
pwsh scripts\install.ps1 -CopyUpstreamLearning
```

### 更新

取得新版原始碼後，重新執行步驟 2 和 3，再登出並登入 Windows。設定和選字記憶會保留。

## 使用

按 `Win` + 空白鍵，選擇「善解 Mini」。清單裡沒有的話，到 Windows 設定的「時間與語言 → 語言與地區」，在繁體中文的語言選項裡新增鍵盤。

### 常用按鍵

以下是標準注音搭配預設按鍵習慣（微軟新注音）的操作。

| 按鍵 | 作用 |
| :--- | :--- |
| `↓` | 開啟候選字 |
| `Tab` | 進入預測列，再按 `Enter` 或數字鍵選用 |
| `Enter` | 送出目前的內容，未完成的注音也會一起送出 |
| `Esc` | 取消未完成的注音，或清空正在組的字 |
| 單按 `Shift` | 切換中文與英文 |
| `Ctrl` + `Alt` + `G` | 切換繁體與簡體輸出 |

### 中英混打

直接輸入英文即可，大多數情況會自動判斷。還沒按聲調或空白鍵時，如果輸入的小寫字母正好是英文單字，這個字會出現在預測列的第一項，按 `Tab` 再按 `Enter` 就能選用。

### 調整設定

在工作列的善解 Mini 圖示按右鍵，選「善解 Mini 設定…」（或從「開始」選單開啟）。設定視窗會跟隨 Windows 淺色／深色主題，可調整鍵盤排列、按鍵習慣、標點、模糊音、詞包、候選窗外觀，以及資料載入模式（速度優先、記憶體優先）、推論後端（oneDNN、Rust、量化加速 INT8）與重排執行緒（1T／2T）等效能選項，也可以查詢目前啟用的後端狀態或清除選字記憶。效能選項需重新啟動常駐服務後生效。

## 移除

使用安裝檔安裝的版本，請從 Windows「設定 → 應用程式」移除 BopoMola Mini。使用 PowerShell 安裝的版本，請依下列步驟移除：

1. 以**系統管理員身分**開啟 PowerShell 7，在專案資料夾執行：

   ```powershell
   pwsh scripts\install.ps1 -Uninstall
   ```

   這會移除輸入法的註冊並取消開機啟動。

2. 重新啟動電腦，再以系統管理員身分刪除安裝資料夾：

   ```powershell
   Remove-Item -Recurse -Force "C:\Program Files\BopoMola Mini"
   ```

3. 以上步驟會保留個人資料。不打算再使用的話，可以刪除選字記憶、快取和設定，**刪除後無法復原**：

   ```powershell
   Remove-Item -Recurse -Force "$env:LOCALAPPDATA\BopoMolaMini"
   ```

   ```powershell
   Remove-Item -Recurse -Force "HKCU:\Software\BopoMolaMini"
   ```

移除善解 Mini 不會影響原版善解。

## 隱私

- 輸入內容只在本機處理。只有建置時下載模型和套件需要連線。
- 選字記憶存放在 `%LOCALAPPDATA%\BopoMolaMini\learning\`，隨時可以從設定程式清除。
- 密碼欄不顯示候選，也不記憶。登入、電子郵件和私密欄位，以及常見的密碼管理程式，同樣不記憶。
- 除錯追蹤預設關閉。開啟後會在 `%LOCALAPPDATA%\BopoMolaMini\debug\` 記錄處理時間、長度、數量和資源用量，不記錄按鍵內容、文字、候選詞或應用程式名稱。舊版追蹤檔可能含明文，更新不會改寫這些檔案。

## 已知限制

- 程式沒有數位簽章，也不會自動更新。
- 不支援 ARM64 和 32 位元的 Windows。

## 參與開發

開發文件位於 `docs/`：

- [架構與修改指引](docs/architecture.md)
- [輸入與選字行為](docs/behavior.md)
- [資料、模型與載入模式](docs/data.md)
- [安全性與隱私](docs/security.md)

提交前的檢查使用 [prek](https://github.com/j178/prek)，需要另外安裝 `gitleaks`，clone 後執行一次：

```powershell
prek install --force
```

提交前的檢查與測試不需要語言模型。推送前會執行 32 位元 TIP 的 Clippy 與 host 測試，請先執行 `pwsh scripts\fetch-models.ps1`。CI 另會平行執行 `cargo-deny`、全歷史密鑰掃描、引擎單元與模型測試，以及 32 位元 TIP 測試；發行流程會對打包二進位檔執行 Defender 與 BinSkim 掃描並驗證安裝升降級。

### 效能基準測試（`shanjie-bench`）

量測不同 CPU、指令集（ISA）、推論後端與執行緒數的效能與正確性時，可建置 `bopomola-engine` 內的 `shanjie-bench` 工具（需啟用 `bench-isa` feature，並先執行 `pwsh scripts\fetch-models.ps1`；若要包含 oneDNN 後端，請先執行 `pwsh scripts\build-onednn.ps1` 或 `pwsh scripts\build.ps1`）：

```powershell
cargo build --locked --release -p bopomola-engine --bin shanjie-bench --features bench-isa
```

`shanjie-bench` 提供四個子命令：

- `probe`：偵測本機 CPU 拓樸（含 P/E 混合核心）、快取大小與支援的後端／ISA 路徑。
- `micro`：量測線性層、logits、權重還原與 GELU 等單一算子延遲與吞吐。
- `replay`：執行端對端按鍵重播，記錄重排總耗時、CPU 時間、記憶體用量、延遲分位數，以及相對於 FP32 `plain` 基準的 `ΔLL`／選字正確性。
- `matrix`：依 `--suite quick` 或 `--suite full` 自動跑完整組合，輸出個別執行結果與 `<cpu>-bundle.json`。各組輪流執行，避免溫度或背景程式只影響其中一組。

例如只比較三種後端的端對端效能，並把結果寫入 `build\bench-results\`：

```powershell
target\release\shanjie-bench.exe matrix --suite quick --skip-micro
```

`replay` 與 `matrix` 的常用選項：

- `--sentences N|all`：從資料集平均取 N 句。`matrix` 預設為 24 句（`quick`）或 100 句（`full`）。
- `--rerank each|final`：每次按鍵解碼後都重排（預設，與實際打字相同），或只在句尾重排一次。
- `--asset-mode speed|memory`：資料載入模式，預設為 `speed`（速度優先）。`matrix` 可用 `--asset-mode speed,memory` 同時測兩種模式，各組輪流執行。
- `--base-exe FILE`（僅 `matrix`）：加入另一個版本的 `shanjie-bench.exe` 一起輪流執行，用來比較程式修改前後的差異。請在修改前先複製一份執行檔。

各後端執行相同的重排工作，請先比較重排總耗時、CPU 時間與記憶體峰值。p50／p90／p95 附樣本數供參考；樣本少時，p95 只由少數幾次決定。

若要在其他未安裝 Rust 工具鏈的 Windows 機器上測試，可先打包可攜式測試套件（預設輸出至 `build\bench-kit\`，內含執行檔、模型與預編譯索引、可選 `dnnl.dll`、資料集、`manifest.json` 與 `run-bench.ps1`）：

```powershell
pwsh scripts\pack-bench.ps1
```

將 `build\bench-kit\` 複製到目標機後執行（執行前會自動驗證 `manifest.json` 的 SHA-256，結果寫入 `results\<時間戳>\`）：

```powershell
pwsh run-bench.ps1 -Suite full
```

`run-bench.ps1` 可用 `-Sentences` 與 `-Rerank` 指定相同的選項。比較多台機器時，請使用同一份測試套件與相同選項。

收集多台機器的輸出目錄或 JSON bundle 後，可用 Python 3 彙整為 Markdown 與 CSV 報表：

```powershell
python scripts\summarize-bench.py <結果目錄或JSON檔...> --md report.md --csv report.csv
```

報表只對句子與設定相同的結果計算倍率，條件不同時會列出原因。舊格式的 `replay` 結果會略過，需要重新測量。

### 自動打字測試

`shanjie-bench` 只量測引擎。若要量測經過 TIP DLL 與 host 的實際反應時間，可用 `scripts\typing-bench.ps1` 自動打同一組句子，比較 A、B 兩種設定。需要 PowerShell 7、Python 3，並先執行過 `pwsh scripts\build.ps1`：

```powershell
pwsh scripts\typing-bench.ps1 -A backend=onednn -B backend=int8
```

預設打 24 句，依序以下列兩個標準檔位測量。每個檔位依 A、B、B、A 的順序各執行兩輪，比較兩組設定合計約需 20 分鐘。測量期間請避免執行其他耗用 CPU 的工作。

| 檔位 | 每鍵平均間隔 | 約當速度 | 依據 |
| :--- | ---: | ---: | :--- |
| 一般 | 240 毫秒 | 每分鐘 80 字 | [16.9 萬人英文打字研究](https://www.pokristensson.com/pubs/DhakalEtAlCHI2018.pdf)的平均（239 毫秒） |
| 快速 | 120 毫秒 | 每分鐘 159 字 | 同一研究中最快 10% 的平均 |

目前沒有注音使用者按鍵間隔的可靠研究，因此以英文打字的間隔為準，並以資料集平均每字 3.14 鍵（含聲調）換算字數。各鍵的間隔會隨機增減最多 25%，Enter 則固定在最後一鍵的一個間隔後按下。所有按鍵時間都在開始打字前由亂數種子算出，A、B 完全相同。

結果與 `summary.md` 會寫入 `build\typing-bench\results\<時間戳>\240ms\` 與 `120ms\`，內容包括：

- 按鍵到顯示組字、按鍵到更新候選窗、句尾最後一鍵到文字穩定，以及 Enter 到送出文字的時間。
- 重排耗時、取消比例與送出逾時次數。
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

- `-IntervalMs`：只測其中一個檔位，例如 `-IntervalMs 240`，或以逗號列出其他間隔。
- `-Sentences`、`-Rounds`、`-Seed`：調整句數、輪數與節奏的亂數種子。句數或輪數太少時，兩次執行之間的差異可能大於要比較的差異，建議不要低於預設值。
- `-Factor`：A、B 有兩個以上的項目不同時，預設不計算差異。確定要一起比較時，列出這些項目，例如 `-Factor method,threads`。可用的值為 `method`（後端）、`threads`、`asset_mode`、`build` 與 `engine`（上游或 Mini）。

要與其他時間或其他電腦的結果比較時，請使用相同的檔位、句子、句數、種子與文體，也就是維持預設值，並比較按鍵與候選窗的時間、CPU 時間和記憶體。測試的總時間由打字速度決定，不能用來比較。

這項測試不會安裝或註冊任何程式。它使用專用的 host、`HKCU\Software\BopoMolaMiniBench` 設定與 `%LOCALAPPDATA%\BopoMolaMiniBench\` 資料夾，不會讀寫已安裝版本的設定與選字記憶，測試結束後可以刪除。按鍵由工具直接交給 TIP，因此時間不包含 Windows 傳送按鍵與螢幕顯示的延遲。

### 與上游比較

上述兩種測試都可以加入[上游 BopoMola](https://github.com/Nanako0129/BopoMola)，用相同的句子和按鍵比較速度、資源用量與選字結果。

#### 建置上游

需要 Git，並先執行過 `pwsh scripts\build.ps1`：

```powershell
pwsh scripts\upstream-bench.ps1
```

腳本會從 GitHub 下載上游 v1.3.2 的原始碼到 `build\upstream\src\`，以上游自己的建置選項編譯，並把測試檔案放在 `build\upstream\kit\`。整個 `build\upstream\` 約需 1 GB。語言模型直接使用 `dist\data\lm\` 內的檔案，與上游使用的模型不同時會停止。

為了進行自動打字測試，腳本會套用 [`typing-bench.patch`](apps/upstream-bench/typing-bench.patch)，只修改下載的副本：

- 改用測試專用的名稱、設定與資料夾，不會碰到已安裝的上游版本。
- 讓未安裝的 TIP DLL 也能由測試工具載入。

要測試其他版本時，先將 `build\upstream\` 改名或移除，再以 `-Version` 指定版本標籤。修補檔與測試程式依 v1.3.2 撰寫，用於其他版本時可能需要修改。

#### 比較引擎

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

#### 比較實際打字

先讓上游和自己比較，了解這台電腦的雜訊：

```powershell
pwsh scripts\typing-bench.ps1 -A kit=build\upstream\kit -B kit=build\upstream\kit
```

再比較兩邊的預設設定：

```powershell
pwsh scripts\typing-bench.ps1 -A kit=build\upstream\kit -B backend=onednn -Factor engine,asset_mode
```

上游只能另外指定 `asset`，例如 `-A kit=build\upstream\kit,asset=speed`；沒有指定時使用上游預設的 `memory`。

#### 判讀限制

- 小於雜訊的差異視為無法分辨。雜訊以同一設定重複測量的差距估計。
- 上游的 host 固定使用單一執行緒，請與 Mini 的 1T 比較。
- 兩邊各自使用自己的詞庫與詞包，因此選字結果不同時，原因不一定是引擎。
- 打字報表顯示各次執行送出的文字不同時，先查看各次的候選窗次數（表中的 `n`）與答對句數。同一設定的某一次明顯偏少，代表該次執行異常，請重新測量。
- 重排次數或位置不同時，報表不會計算單筆倍率，並會列出不一致的筆數。此時只能比較整體的 CPU 時間與記憶體。
- 記憶體要同時看私有記憶體與工作集。速度優先模式會將較多資料檔映射到記憶體，主要增加工作集，私有記憶體不一定會反映。報表的「WS / Peak WS」分別是使用中的工作集與工作集峰值；記憶體優先模式的峰值多半出現在載入時，之後會下降。
- 打字測試的時間都從應用程式端量測，兩邊相同；為了公平，兩邊都會關閉診斷追蹤，因此報表沒有重排耗時、取消比例與逾時次數。
- 候選窗的時間包含 TIP 查詢結果的間隔（上游 30 毫秒、Mini 15 毫秒），不能全部視為引擎速度的差異。
- 結果只代表測試時的 CPU、版本與句子，換一台電腦需要重新測量。

上游的打字測試使用 `HKCU\Software\shanjie-bench` 設定與 `%LOCALAPPDATA%\shanjie-bench\` 資料夾，測試結束後可以刪除。

## 授權與致謝

本專案的程式碼採用 [Apache License 2.0](LICENSE)，與上游相同。

**上游專案：** [BopoMola（善解輸入法）](https://github.com/Nanako0129/BopoMola)，Copyright 2026 Nanako0129 and BopoMola contributors。選字核心、語言模型、詞庫與詞包都來自上游，感謝原作者與所有貢獻者。

詞庫、模型和其他元件**不全是 Apache-2.0**，再散布時請遵守各自的條款：

| 內容 | 授權 |
| :--- | :--- |
| 語言模型 | CC BY-SA 4.0 |
| 詞庫與詞包 | 依檔案而異，包括 MIT、CC BY-SA 4.0、CC0 1.0、CC BY-ND 3.0 TW 和政府資料開放授權條款 |
| OpenCC 繁簡對照表 | Apache-2.0 |
| [oneDNN](https://github.com/uxlfoundation/oneDNN)（語意重排加速，選用打包） | [Apache-2.0](LICENSES/oneDNN-LICENSE.txt)（另附 [第三方程式聲明](LICENSES/oneDNN-THIRD-PARTY-PROGRAMS.txt)） |
| [Slint](https://slint.dev/)（設定程式的介面） | [Slint Royalty-free License 2.0](LICENSES/Slint-Royalty-free-2.0.md) |

資料來源包括小麥注音、libtabe、新酷音、OpenCC、CC-CEDICT、教育部辭典，以及 Wikipedia 與 Wiktionary 的貢獻者。完整清單與署名見 [LICENSES/data.md](LICENSES/data.md)，第三方授權全文見 [LICENSES/THIRD-PARTY-NOTICES.txt](LICENSES/THIRD-PARTY-NOTICES.txt)；建置時另會將 Rust 依賴聲明與口語語料署名打包進 `dist\LICENSES\`。
