# BopoMola Mini（善解 Mini）

Windows 注音輸入法，依整句前後文選字，支援中英混打，在本機執行。

> 本專案是修改自 [BopoMola（善解輸入法）](https://github.com/Nanako0129/BopoMola)的非官方版本，與原作者無關。使用上的問題請不要回報給原作者。

## 簡介

善解 Mini 沿用原版的選字核心、詞庫與語言模型，只支援 Windows，不包含自動更新等周邊功能。

可以使用標準注音、倚天注音、雙拼和漢語拼音，支援 64 位元與 32 位元的應用程式。

![在「我用excel計算公式」句尾開啟候選窗，列出「式」的同音字](docs/images/candidates.png)

## 功能

- **整句選字**：依前後文選擇同音字，打字停頓時再用小型語言模型調整一次（會意重排）。
- **中英混打**：標準注音和雙拼可以直接夾雜英文，並保留輸入的大小寫。
- **預測與補完**：組字時列出可能的詞和英文單字。雙拼只提供英文補完，漢語拼音不適用。
- **詞庫**：包含台灣常用詞、地名與機構名稱，另有 9 個可以開關的詞包。
- **選字記憶**：記錄改選過的字，可以隨時清除。
- **自訂詞**：在設定中加入詞和注音，之後打這串注音就能選到這個詞。漢語拼音不適用。
- **與原版並存**：設定、選字記憶、自訂詞和安裝位置各自獨立。

如果需要 macOS、Linux、ARM64 或自動更新，請使用[原版善解](https://bopomola.dev/)。

### 與原版比較

| 項目 | 原版 | Mini 標準（預設） | Mini 量化 |
| :--- | ---: | ---: | ---: |
| 整句正確 | 703／756 | 703／756 | 702／756 |
| 打 24 句的 CPU 時間 | 10.86 秒 | 3.18 秒 | 2.55 秒 |
| 工作集記憶體 | 124.7 MiB | 131.1 MiB | 127.0 MiB |

「標準」使用 oneDNN 進行 FP32 運算，「量化」使用 INT8 運算，可以在設定中切換。

三者都使用速度優先模式，在同一台電腦（Ryzen 5 5600X）上測量。原版預設為記憶體優先，CPU 時間為 16.02 秒，工作集為 32.9 MiB。其他結果見 [Benchmarks](docs/benchmark.md)（英文）。

## 系統需求

- Windows 10 22H2 或 Windows 11，x64 處理器
- 約 290 MiB 的安裝空間
- 安裝與移除時需要系統管理員權限

## 安裝

1. 到 [GitHub Releases](https://github.com/possible055/bopomola-mini/releases) 下載 `BopoMola-Mini-v版本號-Setup.exe`。沒有安裝檔時，請[從原始碼建置](#從原始碼建置與安裝)。
2. 以一般使用者身分開啟安裝檔，依提示允許提升權限。
3. 如果有原版善解的選字記憶，可以選擇匯入。Mini 已有的記錄不會被覆寫。

安裝檔沒有數位簽章，Windows 可能會顯示提示。發行頁面附有確認檔案來源的方法。

### 更新

在設定的「關於」分頁按「檢查更新」，可以查詢有沒有新版本，並開啟下載頁面。

下載後執行新版安裝檔即可，設定、選字記憶和自訂詞會保留。如果原本開著的程式無法正常輸入，請重新開啟該程式，或登出再登入 Windows。

## 使用

按 `Win` + 空白鍵，選擇「善解 Mini 輸入法」。如果清單裡沒有，請到 Windows 設定的「時間與語言 → 語言與地區」，在繁體中文的語言選項裡新增鍵盤。

### 常用按鍵

以下是標準注音搭配預設按鍵習慣（微軟新注音）的操作。

| 按鍵 | 作用 |
| :--- | :--- |
| `↓` | 開啟候選字 |
| `Tab` | 進入預測列，再按 `Enter` 或數字鍵選用 |
| `Enter` | 送出目前的內容，包含未完成的注音 |
| `Esc` | 取消未完成的注音，或清空正在組的字 |
| 單按 `Shift` | 切換中文與英文 |
| `Ctrl` + `Alt` + `G` | 切換繁體與簡體輸出 |

### 中英混打

使用標準注音或雙拼時，可以直接輸入英文，多數情況會自動判斷。

使用標準注音且沒有開啟「簡碼輸入」時，也可以從預測列選用英文。在按聲調或空白鍵之前，如果輸入的小寫字母是英文單字，這個字會列在預測列的第一項，按 `Tab` 再按 `Enter` 即可選用。

### 調整設定

在工作列的善解 Mini 圖示按右鍵，選「善解 Mini 設定…」，或從「開始」選單開啟。

| 分頁 | 可以調整的項目 |
| :--- | :--- |
| 一般 | 鍵盤排列、按鍵習慣、標點、中英混打、繁簡輸出、效能、除錯追蹤 |
| 選字 | 聯想預測列、會意重排、模糊音、擴充詞包、語境模式 |
| 外觀 | 候選窗的方向與字級、輸入模式提示 |
| 選字記憶 | 查看狀態與存放位置、清除記憶 |
| 自訂詞 | 新增、搜尋、刪除、清空 |

「效能」的項目通常使用預設值即可，更改後需要登出再登入 Windows 才會生效。其中「量化（INT8）」需要支援 AVX2 的處理器和約 30 MiB 的額外空間，選字結果可能略有不同。

### 加入自訂詞

人名、店名等詞庫沒有的詞，可以自己加入：

1. 在設定的「自訂詞」分頁輸入詞，長度為 2 到 8 個漢字。
2. 在「注音」欄直接按注音鍵，每個字輸入一個音節。一聲按空白鍵，也可以貼上注音。使用雙拼時，這一欄仍按標準注音的鍵位輸入。
3. 按「新增」。不需要重新啟動，就能用標準注音、倚天注音或雙拼打出這個詞。

最多可以加入 5,000 個詞，同一組注音最多 32 個。

刪除自訂詞不會清除選字記憶。如果輸入法已經學過這個詞，它可能仍會出現。

## 移除

移除後會保留設定、選字記憶和自訂詞，也不會影響原版善解。

### 使用安裝檔安裝的版本

從 Windows「設定 → 應用程式」移除 BopoMola Mini。

### 從原始碼安裝的版本

1. 以系統管理員身分開啟 PowerShell 7，在專案資料夾執行以下指令，移除輸入法的註冊和開機啟動：

   ```powershell
   pwsh scripts\install.ps1 -Uninstall
   ```

2. 重新啟動電腦，再以系統管理員身分刪除安裝資料夾：

   ```powershell
   Remove-Item -Recurse -Force "C:\Program Files\BopoMola Mini"
   ```

### 刪除個人資料

如果不再使用，可以執行以下指令刪除選字記憶、自訂詞、快取和設定。刪除後無法復原。

```powershell
Remove-Item -Recurse -Force "$env:LOCALAPPDATA\BopoMolaMini"
```

```powershell
Remove-Item -Recurse -Force "HKCU:\Software\BopoMolaMini"
```

## 隱私

- 輸入內容在本機處理，不會上傳。
- 選字記憶存放在 `%LOCALAPPDATA%\BopoMolaMini\learning\`，可以從設定視窗清除。
- 自訂詞存放在 `%LOCALAPPDATA%\BopoMolaMini\user-words.tsv`，是未加密的文字檔。清除選字記憶時不會刪除自訂詞。
- 在密碼、登入、電子郵件和私密欄位，以及常見的密碼管理程式中，不會記錄選字。密碼欄也不顯示候選。
- 只有按下「檢查更新」時，設定程式才會連線到 GitHub 查詢最新版本，不會傳送輸入內容、設定或目前的版本。
- 除錯追蹤預設關閉。開啟後會在 `%LOCALAPPDATA%\BopoMolaMini\debug\` 記錄處理時間、長度、數量和資源用量，不包含輸入內容或應用程式名稱。舊版產生的追蹤檔可能含有輸入內容，更新時不會修改。

## 已知限制

- 不會自動更新，可以在「關於」分頁檢查新版本。
- 不支援 ARM64 和 32 位元的 Windows。

## 從原始碼建置與安裝

### 1. 準備工具

- [Git](https://git-scm.com/)
- [PowerShell 7](https://learn.microsoft.com/powershell/scripting/install/installing-powershell-on-windows)
- [Rust](https://rustup.rs/)，以及 Visual Studio Build Tools 的「使用 C++ 的桌面開發」
- [GitHub CLI](https://cli.github.com/)，用來下載模型，第一次使用前先執行 `gh auth login`
- [CMake](https://cmake.org/)（選用，建議搭配 Ninja），用來建置 oneDNN 函式庫。沒有安裝時會改用內建的 Rust 後端

接著加入 32 位元的建置目標：

```powershell
rustup target add i686-pc-windows-msvc
```

### 2. 取得原始碼

```powershell
git clone https://github.com/possible055/bopomola-mini.git
```

```powershell
cd bopomola-mini
```

後續指令都在這個專案資料夾執行。

### 3. 下載模型並建置

下載模型：

```powershell
pwsh scripts\fetch-models.ps1
```

建置 oneDNN 函式庫。沒有安裝 CMake 時可以略過，但使用 `scripts\setup.iss` 打包安裝檔時需要執行：

```powershell
pwsh scripts\build-onednn.ps1
```

建置程式與索引，並整理到 `dist\`：

```powershell
pwsh scripts\build.ps1
```

### 4. 安裝

以系統管理員身分開啟 PowerShell 7，在專案資料夾執行以下指令，安裝到 `C:\Program Files\BopoMola Mini`：

```powershell
pwsh scripts\install.ps1
```

如果要匯入原版善解的選字記憶，請改用一般權限的 PowerShell 7 執行以下指令，並依提示允許提升權限。Mini 已有記憶檔時不會匯入。

```powershell
pwsh scripts\install.ps1 -CopyUpstreamLearning
```

### 更新原始碼版本

取得新版原始碼後，重新執行步驟 3 和 4。設定、選字記憶和自訂詞會保留。如果更新時有程式開著，請登出再登入 Windows。

## 參與開發

開發文件位於 `docs/`，除基準測試指南外都是英文：

- [架構與修改指引](docs/architecture.md)
- [輸入與選字行為](docs/behavior.md)
- [資料、模型與載入模式](docs/data.md)
- [安全性與隱私](docs/security.md)
- [基準測試結果](docs/benchmark.md)
- [基準測試指南](docs/benchmark-guide.md)（中文）

### 提交前檢查

檢查使用 [prek](https://github.com/j178/prek)，另外需要安裝 `gitleaks`。取得原始碼後執行一次：

```powershell
prek install --force
```

提交前的檢查不需要語言模型。推送前會執行 32 位元 TIP（輸入法 DLL）的 Clippy 與 host（常駐服務）的測試，請先執行 `pwsh scripts\fetch-models.ps1`。

## 授權與致謝

程式碼採用 [Apache License 2.0](LICENSE)，與上游相同。

上游專案是 [BopoMola（善解輸入法）](https://github.com/Nanako0129/BopoMola)，Copyright 2026 Nanako0129 and BopoMola contributors。選字核心、語言模型、詞庫與詞包都來自上游，感謝原作者與所有貢獻者。

詞庫、模型和其他元件的授權各不相同，再散布時請依照各自的條款：

| 內容 | 授權 |
| :--- | :--- |
| 語言模型 | CC BY-SA 4.0 |
| 詞庫與詞包 | 依檔案而異，包括 MIT、CC BY-SA 4.0、CC0 1.0、CC BY-ND 3.0 TW 和政府資料開放授權條款 |
| OpenCC 繁簡對照表 | Apache-2.0 |
| [oneDNN](https://github.com/uxlfoundation/oneDNN)（用於會意重排，選用） | [Apache-2.0](LICENSES/oneDNN-LICENSE.txt)（另附 [第三方程式聲明](LICENSES/oneDNN-THIRD-PARTY-PROGRAMS.txt)） |
| [Slint](https://slint.dev/)（設定程式的介面） | [Slint Royalty-free License 2.0](LICENSES/Slint-Royalty-free-2.0.md) |

資料來源包括小麥注音、libtabe、新酷音、OpenCC、CC-CEDICT、教育部辭典，以及 Wikipedia 與 Wiktionary 的貢獻者。完整清單與署名見 [LICENSES/data.md](LICENSES/data.md)，第三方授權全文見 [LICENSES/THIRD-PARTY-NOTICES.txt](LICENSES/THIRD-PARTY-NOTICES.txt)；建置時另會將 Rust 依賴聲明與口語語料署名打包進 `dist\LICENSES\`。
