#define AppVersion GetStringFileInfo("..\dist\bopomola-mini-host.exe", "FileVersion")
#if AppVersion == "" || AppVersion == "0.0.0"
  #error Set SHANJIE_VERSION before running scripts\build.ps1 so the installer has a release version
#endif
#if !FileExists("..\dist\data\models.tsv") || !FileExists("..\dist\data\lexicon\lexicon-core.sjlx") || !FileExists("..\dist\data\lexicon\predidx-core.sjpi") || !FileExists("..\dist\data\lexicon\packs-default.sjpk") || !FileExists("..\dist\dnnl.dll")
  #error Build the full distribution (including scripts\build-onednn.ps1 and scripts\build.ps1) before packaging
#endif
#if FileExists("..\dist\data\lexicon\english.tsv") && !FileExists("..\dist\data\lexicon\english-auto.sjea")
  #error Build the English auto-index before packaging the English lexicon
#endif

[Setup]
AppId=BopoMolaMini
AppName=BopoMola Mini
AppVersion={#AppVersion}
VersionInfoVersion={#AppVersion}.0
SetupArchitecture=x64
ArchitecturesAllowed=x64os
ArchitecturesInstallIn64BitMode=x64os
MinVersion=10.0.19045
PrivilegesRequired=admin
DefaultDirName={commonpf64}\BopoMola Mini
DisableWelcomePage=no
DisableDirPage=yes
UsePreviousAppDir=no
UsePreviousTasks=no
SetupMutex=Global\BopoMolaMiniSetup
SetupIconFile=..\assets\shanjie.ico
UninstallDisplayIcon={app}\bopomola-mini-settings.exe
CloseApplicationsFilter=bopomola-mini-settings.exe
RestartApplications=no
OutputDir=..\build
OutputBaseFilename=BopoMola-Mini-v{#AppVersion}-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern dynamic
WizardImageFile=..\assets\wizard-side-light.png
WizardImageFileDynamicDark=..\assets\wizard-side-dark.png
WizardSmallImageFile=..\assets\wizard-small.png
WizardSmallImageFileDynamicDark=..\assets\wizard-small.png
WizardImageBackColor=#eceef2
WizardImageBackColorDynamicDark=#191919

[Languages]
Name: "zhTW"; MessagesFile: "compiler:Languages\ChineseTraditional.isl"

[Tasks]
Name: "import"; Description: "從原版善解複製選字記憶（不覆寫 Mini 現有的記錄）"; Flags: unchecked; Check: CanImportLearning

[Dirs]
Name: "{app}"; Flags: uninsalwaysuninstall

[Files]
Source: "..\dist\data\*"; DestDir: "{app}\data"; Flags: ignoreversion recursesubdirs
Source: "..\dist\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\dist\LICENSES\*"; DestDir: "{app}\LICENSES"; Flags: ignoreversion recursesubdirs
Source: "..\dist\bopomola-mini-settings.exe"; DestDir: "{app}"; Flags: ignoreversion restartreplace uninsrestartdelete
Source: "..\dist\bopomola-mini-switch.exe"; DestDir: "{app}"; Flags: ignoreversion restartreplace uninsrestartdelete
Source: "..\dist\bopomola_mini_tip.dll"; DestDir: "{app}"; Flags: ignoreversion 64bit regserver restartreplace uninsrestartdelete
Source: "..\dist\bopomola_mini_tip32.dll"; DestDir: "{app}"; Flags: ignoreversion 32bit regserver restartreplace uninsrestartdelete
Source: "..\dist\bopomola-mini-host.exe"; DestDir: "{app}"; Flags: ignoreversion restartreplace uninsrestartdelete
Source: "..\dist\dnnl.dll"; DestDir: "{app}"; Flags: ignoreversion 64bit restartreplace uninsrestartdelete

[Registry]
Root: HKLM64; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "BopoMolaMiniHost"; ValueData: """{app}\bopomola-mini-host.exe"" --resident --logon"; Flags: uninsdeletevalue

[Icons]
Name: "{commonprograms}\善解 Mini 設定"; Filename: "{app}\bopomola-mini-settings.exe"

[Run]
Filename: "{app}\bopomola-mini-host.exe"; Parameters: "--resident --logon"; Flags: runasoriginaluser nowait postinstall skipifsilent; Description: "啟動善解 Mini 常駐程式"

[Code]
const
  Tip64 = 'bopomola_mini_tip.dll';
  Tip32 = 'bopomola_mini_tip32.dll';
  SwitchTool = 'bopomola-mini-switch.exe';
  ReloadHint = '新開啟的程式會使用新版輸入法。若原本開啟的程式無法正常輸入，請重開該程式，或登出再登入 Windows。';

type
  TInstallMode = (imFresh, imSame, imUpgrade, imDowngrade);

var
  InstallMode: TInstallMode;
  InstalledVersionStr: String;
  UninstallerPath: String;
  MaintenancePage: TWizardPage;
  RemoveConfirmPage: TWizardPage;
  RemoveDonePage: TWizardPage;
  RemoveProgressPage: TOutputMarqueeProgressWizardPage;
  ActionRepairRadio: TNewRadioButton;
  ActionRemoveRadio: TNewRadioButton;
  RemoveDoneLabel: TNewStaticText;
  RemovedByWizard: Boolean;
  SavedData, SavedLicenses: Boolean;
  Installed, ImportFailed, CleanupFailed: Boolean;
  BackupDir: String;
  SavedFiles: TStringList;

function FormatDisplayVersion(const Raw: String): String;
var
  P1, P2, P3: Integer;
  Rest: String;
begin
  Result := Raw;
  P1 := Pos('.', Raw);
  if P1 = 0 then Exit;
  Rest := Copy(Raw, P1 + 1, Length(Raw));
  P2 := Pos('.', Rest);
  if P2 = 0 then Exit;
  Rest := Copy(Rest, P2 + 1, Length(Rest));
  P3 := Pos('.', Rest);
  if (P3 > 0) and (Copy(Rest, P3 + 1, Length(Rest)) = '0') then
    Result := Copy(Raw, 1, P1 + P2 + P3 - 1);
end;

function FindExistingUninstaller(const InstallDir: String): String;
var
  Raw, Candidate: String;
begin
  Result := '';
  if RegQueryStringValue(HKLM64, 'SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\BopoMolaMini_is1', 'UninstallString', Raw) then begin
    Candidate := RemoveQuotes(Trim(Raw));
    if (Candidate <> '') and FileExists(Candidate) and
       (CompareText(ExtractFileDir(Candidate), InstallDir) = 0) and
       (CompareText(Copy(ExtractFileName(Candidate), 1, 5), 'unins') = 0) and
       (CompareText(ExtractFileExt(Candidate), '.exe') = 0) then begin
      Result := Candidate;
      Exit;
    end;
  end;
  Candidate := InstallDir + '\unins000.exe';
  if FileExists(Candidate) then
    Result := Candidate;
end;

procedure DetectExistingInstall;
var
  InstallDir, HostPath, RawVer: String;
  InstalledVer, NewVer: Int64;
  Cmp: Integer;
begin
  InstallMode := imFresh;
  InstalledVersionStr := '';
  InstallDir := ExpandConstant('{commonpf64}\BopoMola Mini');
  UninstallerPath := FindExistingUninstaller(InstallDir);
  HostPath := InstallDir + '\bopomola-mini-host.exe';
  if FileExists(HostPath) and GetPackedVersion(HostPath, InstalledVer) and StrToVersion('{#AppVersion}.0', NewVer) then begin
    if GetVersionNumbersString(HostPath, RawVer) then
      InstalledVersionStr := FormatDisplayVersion(RawVer);
    Cmp := ComparePackedVersion(InstalledVer, NewVer);
    if Cmp > 0 then
      InstallMode := imDowngrade
    else if Cmp < 0 then
      InstallMode := imUpgrade
    else
      InstallMode := imSame;
  end else if UninstallerPath <> '' then begin
    InstallMode := imSame;
  end;
end;

function IsRemoveSelected: Boolean;
begin
  Result := (not WizardSilent) and ((InstallMode = imSame) or (InstallMode = imUpgrade)) and
    (ActionRemoveRadio <> nil) and ActionRemoveRadio.Checked;
end;

procedure CreateMaintenancePages;
var
  InstallDir, Title, Subtitle, RepairTitle, RepairDesc, RemoveDesc: String;
  RepairDescLabel, RemoveDescLabel, ConfirmLabel: TNewStaticText;
begin
  InstallDir := ExpandConstant('{commonpf64}\BopoMola Mini');
  if InstallMode = imUpgrade then begin
    Title := '選擇操作';
    Subtitle := '選擇要將善解 Mini 更新至 {#AppVersion}，或移除現有版本。';
    RepairTitle := '升級至善解 Mini {#AppVersion} (&U)';
    if InstalledVersionStr <> '' then
      RepairDesc := '將目前安裝的 ' + InstalledVersionStr + ' 更新至 {#AppVersion}，並重新註冊 64 位元與 32 位元輸入法元件。你的設定與選字記憶會完整保留。'
    else
      RepairDesc := '更新程式檔案、語言模型與輸入法元件至 {#AppVersion}。你的設定與選字記憶會完整保留。';
  end else begin
    Title := '選擇維護操作';
    Subtitle := '選擇要對已安裝的善解 Mini 執行的動作。';
    RepairTitle := '修復善解 Mini（重新安裝）(&R)';
    RepairDesc := '重新寫入所有程式檔案、語言模型與預編譯索引，並重新註冊 64 位元與 32 位元輸入法元件。你的設定與選字記憶不會受到影響。';
  end;

  if UninstallerPath <> '' then
    RemoveDesc := '從這台電腦移除善解 Mini 程式檔案、輸入法註冊、開機自動啟動與「開始」功能表捷徑。你的設定與選字記憶會保留。'
  else
    RemoveDesc := '找不到既有的解除安裝程式（unins000.exe），無法直接移除。請先選擇上方項目修復後再移除。';

  MaintenancePage := CreateCustomPage(wpWelcome, Title, Subtitle);

  ActionRepairRadio := TNewRadioButton.Create(MaintenancePage);
  ActionRepairRadio.Parent := MaintenancePage.Surface;
  ActionRepairRadio.Left := 0;
  ActionRepairRadio.Top := ScaleY(8);
  ActionRepairRadio.Width := MaintenancePage.SurfaceWidth;
  ActionRepairRadio.Height := ScaleY(20);
  ActionRepairRadio.Caption := RepairTitle;
  ActionRepairRadio.Font.Style := [fsBold];
  ActionRepairRadio.Checked := True;

  RepairDescLabel := TNewStaticText.Create(MaintenancePage);
  RepairDescLabel.Parent := MaintenancePage.Surface;
  RepairDescLabel.Left := ScaleX(20);
  RepairDescLabel.Top := ActionRepairRadio.Top + ActionRepairRadio.Height + ScaleY(4);
  RepairDescLabel.Width := MaintenancePage.SurfaceWidth - ScaleX(20);
  RepairDescLabel.WordWrap := True;
  RepairDescLabel.AutoSize := True;
  RepairDescLabel.Caption := RepairDesc;

  ActionRemoveRadio := TNewRadioButton.Create(MaintenancePage);
  ActionRemoveRadio.Parent := MaintenancePage.Surface;
  ActionRemoveRadio.Left := 0;
  ActionRemoveRadio.Top := RepairDescLabel.Top + RepairDescLabel.Height + ScaleY(20);
  ActionRemoveRadio.Width := MaintenancePage.SurfaceWidth;
  ActionRemoveRadio.Height := ScaleY(20);
  ActionRemoveRadio.Caption := '移除善解 Mini (&M)';
  ActionRemoveRadio.Font.Style := [fsBold];
  ActionRemoveRadio.Enabled := UninstallerPath <> '';

  RemoveDescLabel := TNewStaticText.Create(MaintenancePage);
  RemoveDescLabel.Parent := MaintenancePage.Surface;
  RemoveDescLabel.Left := ScaleX(20);
  RemoveDescLabel.Top := ActionRemoveRadio.Top + ActionRemoveRadio.Height + ScaleY(4);
  RemoveDescLabel.Width := MaintenancePage.SurfaceWidth - ScaleX(20);
  RemoveDescLabel.WordWrap := True;
  RemoveDescLabel.AutoSize := True;
  RemoveDescLabel.Caption := RemoveDesc;

  RemoveConfirmPage := CreateCustomPage(MaintenancePage.ID, '準備移除', '請確認要從這台電腦移除善解 Mini。');
  ConfirmLabel := TNewStaticText.Create(RemoveConfirmPage);
  ConfirmLabel.Parent := RemoveConfirmPage.Surface;
  ConfirmLabel.Left := 0;
  ConfirmLabel.Top := ScaleY(4);
  ConfirmLabel.Width := RemoveConfirmPage.SurfaceWidth;
  ConfirmLabel.WordWrap := True;
  ConfirmLabel.AutoSize := True;
  ConfirmLabel.Caption :=
    '即將移除以下項目：' + #13#10 +
    '  • 程式與語言模型（' + InstallDir + '）' + #13#10 +
    '  • 64 位元與 32 位元輸入法註冊（TSF）' + #13#10 +
    '  • 開機自動啟動與「開始」功能表捷徑' + #13#10 + #13#10 +
    '以下個人資料會保留，不會刪除：' + #13#10 +
    '  • 選字記憶與快取（%LOCALAPPDATA%\BopoMolaMini）' + #13#10 +
    '  • 個人設定（HKCU\Software\BopoMolaMini）' + #13#10 + #13#10 +
    '按「移除」開始解除安裝，或按「上一步」返回。';

  RemoveDonePage := CreateCustomPage(RemoveConfirmPage.ID, '已完成移除', '善解 Mini 已從這台電腦移除。');
  RemoveDoneLabel := TNewStaticText.Create(RemoveDonePage);
  RemoveDoneLabel.Parent := RemoveDonePage.Surface;
  RemoveDoneLabel.Left := 0;
  RemoveDoneLabel.Top := ScaleY(4);
  RemoveDoneLabel.Width := RemoveDonePage.SurfaceWidth;
  RemoveDoneLabel.WordWrap := True;
  RemoveDoneLabel.AutoSize := True;
  RemoveDoneLabel.Caption := '';

  RemoveProgressPage := CreateOutputMarqueeProgressPage('移除善解 Mini', '正在從這台電腦移除善解 Mini，請稍候…');
end;

procedure InitializeWizard;
var
  VerText: String;
begin
  DetectExistingInstall;
  CreateMaintenancePages;

  case InstallMode of
    imFresh: begin
      WizardForm.WelcomeLabel1.Caption := '歡迎安裝善解 Mini';
      WizardForm.WelcomeLabel2.Caption :=
        '這個安裝程式將在你的電腦上安裝善解 Mini {#AppVersion}（Windows 智慧注音輸入法）。' + #13#10 + #13#10 +
        '安裝位置固定為 ' + ExpandConstant('{commonpf64}\BopoMola Mini') + '，供這台電腦的所有使用者使用。' + #13#10 + #13#10 +
        '按「下一步」繼續，或按「取消」離開。';
    end;
    imSame: begin
      WizardForm.WelcomeLabel1.Caption := '維護善解 Mini';
      if InstalledVersionStr <> '' then
        VerText := '善解 Mini ' + InstalledVersionStr
      else
        VerText := '善解 Mini';
      WizardForm.WelcomeLabel2.Caption :=
        '這台電腦已安裝 ' + VerText + '。' + #13#10 + #13#10 +
        '你可以使用這個精靈修復程式檔案與輸入法註冊，或從電腦中移除善解 Mini。' + #13#10 + #13#10 +
        '按「下一步」選擇要執行的操作。';
    end;
    imUpgrade: begin
      WizardForm.WelcomeLabel1.Caption := '更新善解 Mini';
      if InstalledVersionStr <> '' then
        VerText := '（' + InstalledVersionStr + '）'
      else
        VerText := '';
      WizardForm.WelcomeLabel2.Caption :=
        '這台電腦已安裝舊版善解 Mini' + VerText + '。' + #13#10 + #13#10 +
        '你可以使用這個精靈將它更新至 {#AppVersion}，或移除現有版本。更新會保留你的設定與選字記憶。' + #13#10 + #13#10 +
        '按「下一步」繼續。';
    end;
    imDowngrade: begin
      WizardForm.WelcomeLabel1.Caption := '無法降級善解 Mini';
      if InstalledVersionStr <> '' then
        VerText := InstalledVersionStr
      else
        VerText := '較新版本';
      WizardForm.WelcomeLabel2.Caption :=
        '這台電腦已安裝較新版本的善解 Mini（' + VerText + '），無法降級至 {#AppVersion}。' + #13#10 + #13#10 +
        '若要改用較舊版本，請先從 Windows「設定 → 應用程式」移除現有版本後，再重新執行此安裝程式。';
    end;
  end;
end;

function ShouldSkipPage(PageID: Integer): Boolean;
begin
  Result := False;
  if PageID = MaintenancePage.ID then
    Result := WizardSilent or (InstallMode = imFresh) or (InstallMode = imDowngrade)
  else if PageID = RemoveConfirmPage.ID then
    Result := not IsRemoveSelected
  else if PageID = RemoveDonePage.ID then
    Result := not RemovedByWizard
  else if (PageID = wpSelectTasks) or (PageID = wpReady) then
    Result := IsRemoveSelected or RemovedByWizard;
end;

function UpdateReadyMemo(Space, NewLine, MemoUserInfoInfo, MemoDirInfo, MemoTypeInfo,
  MemoComponentsInfo, MemoGroupInfo, MemoTasksInfo: String): String;
var
  ActionLine, S: String;
begin
  case InstallMode of
    imSame:
      ActionLine := '修復善解 Mini {#AppVersion}（重新安裝並重新註冊輸入法）';
    imUpgrade: begin
      if InstalledVersionStr <> '' then
        ActionLine := '升級善解 Mini（' + InstalledVersionStr + ' → {#AppVersion}）'
      else
        ActionLine := '升級善解 Mini 至 {#AppVersion}';
    end;
  else
    ActionLine := '安裝善解 Mini {#AppVersion}';
  end;

  S := '執行操作：' + NewLine + Space + ActionLine + NewLine + NewLine +
    '目的資料夾：' + NewLine + Space + ExpandConstant('{app}');

  if (InstallMode = imSame) or (InstallMode = imUpgrade) then
    S := S + NewLine + NewLine + '個人資料：' + NewLine + Space + '保留現有設定與選字記憶';

  if MemoTasksInfo <> '' then
    S := S + NewLine + NewLine + MemoTasksInfo;

  Result := S;
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if CurPageID = wpWelcome then begin
    WizardForm.NextButton.Visible := True;
    WizardForm.CancelButton.Visible := True;
    WizardForm.CancelButton.Caption := SetupMessage(msgButtonCancel);
    WizardForm.CancelButton.Default := False;
    WizardForm.NextButton.Caption := SetupMessage(msgButtonNext);
    if (not WizardSilent) and (InstallMode = imDowngrade) then
      WizardForm.NextButton.Enabled := False
    else
      WizardForm.NextButton.Enabled := True;
  end else if CurPageID = MaintenancePage.ID then begin
    WizardForm.BackButton.Visible := True;
    WizardForm.NextButton.Visible := True;
    WizardForm.CancelButton.Visible := True;
    WizardForm.CancelButton.Caption := SetupMessage(msgButtonCancel);
    WizardForm.CancelButton.Default := False;
    WizardForm.NextButton.Enabled := True;
    WizardForm.NextButton.Caption := SetupMessage(msgButtonNext);
  end else if CurPageID = RemoveConfirmPage.ID then begin
    WizardForm.BackButton.Visible := True;
    WizardForm.NextButton.Visible := True;
    WizardForm.CancelButton.Visible := True;
    WizardForm.CancelButton.Caption := SetupMessage(msgButtonCancel);
    WizardForm.CancelButton.Default := False;
    WizardForm.NextButton.Enabled := True;
    WizardForm.NextButton.Caption := '移除 (&R)';
  end else if CurPageID = RemoveDonePage.ID then begin
    WizardForm.BackButton.Visible := False;
    WizardForm.NextButton.Visible := False;
    WizardForm.CancelButton.Visible := True;
    WizardForm.CancelButton.Enabled := True;
    WizardForm.CancelButton.Caption := SetupMessage(msgButtonFinish);
    WizardForm.CancelButton.Default := True;
    WizardForm.ActiveControl := WizardForm.CancelButton;
  end else if CurPageID = wpSelectTasks then begin
    WizardForm.BackButton.Visible := True;
    WizardForm.NextButton.Visible := True;
    WizardForm.CancelButton.Visible := True;
    WizardForm.CancelButton.Caption := SetupMessage(msgButtonCancel);
    WizardForm.CancelButton.Default := False;
    WizardForm.NextButton.Enabled := True;
    WizardForm.NextButton.Caption := SetupMessage(msgButtonNext);
  end else if CurPageID = wpReady then begin
    WizardForm.BackButton.Visible := True;
    WizardForm.NextButton.Visible := True;
    WizardForm.CancelButton.Visible := True;
    WizardForm.CancelButton.Caption := SetupMessage(msgButtonCancel);
    WizardForm.CancelButton.Default := False;
    WizardForm.NextButton.Enabled := True;
    if InstallMode = imSame then
      WizardForm.NextButton.Caption := '修復 (&I)'
    else if InstallMode = imUpgrade then
      WizardForm.NextButton.Caption := '升級 (&I)'
    else
      WizardForm.NextButton.Caption := SetupMessage(msgButtonInstall);
  end else if CurPageID = wpFinished then begin
    case InstallMode of
      imSame: begin
        WizardForm.FinishedHeadingLabel.Caption := '已完成善解 Mini 修復';
        if not WizardForm.YesRadio.Visible then
          WizardForm.FinishedLabel.Caption :=
            '已修復善解 Mini {#AppVersion} 並重新註冊輸入法元件。' + #13#10 + #13#10 +
            ReloadHint;
      end;
      imUpgrade: begin
        WizardForm.FinishedHeadingLabel.Caption := '已完成善解 Mini 更新';
        if not WizardForm.YesRadio.Visible then
          WizardForm.FinishedLabel.Caption :=
            '已將善解 Mini 更新至 {#AppVersion}，原有的設定與選字記憶已保留。' + #13#10 + #13#10 +
            ReloadHint;
      end;
    else begin
      WizardForm.FinishedHeadingLabel.Caption := '已完成善解 Mini 安裝';
      if not WizardForm.YesRadio.Visible then
        WizardForm.FinishedLabel.Caption :=
          '已安裝善解 Mini {#AppVersion}。按 Win + 空白鍵切換輸入法。如果清單裡沒有善解 Mini，請到 Windows 繁體中文的語言選項新增鍵盤。' + #13#10 + #13#10 +
          ReloadHint;
    end;
    end;
  end;
end;

function RunExistingUninstaller: Boolean;
var
  ResultCode: Integer;
  ExecOk: Boolean;
  InstallDir: String;
begin
  Result := False;
  if (UninstallerPath = '') or (not FileExists(UninstallerPath)) then begin
    MsgBox('找不到解除安裝程式，無法繼續移除。請改從 Windows「設定 → 應用程式」移除。', mbError, MB_OK);
    Exit;
  end;

  RemoveProgressPage.SetText('正在確認使用中的輸入法並移除善解 Mini…', '');
  RemoveProgressPage.Show;
  RemoveProgressPage.Animate;
  try
    ExecOk := Exec(UninstallerPath, '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /MiniInteractive=1',
      ExpandConstant('{sys}'), SW_HIDE, ewWaitUntilTerminated, ResultCode);
  finally
    RemoveProgressPage.Hide;
  end;

  if (not ExecOk) or (ResultCode <> 0) then begin
    if not ExecOk then
      MsgBox('無法啟動解除安裝程式：' + SysErrorMessage(ResultCode), mbError, MB_OK)
    else
      MsgBox('無法完成移除（錯誤碼 ' + IntToStr(ResultCode) + '）。請關閉正在使用輸入法的程式，或改從 Windows「設定 → 應用程式」解除安裝。', mbError, MB_OK);
    Exit;
  end;

  RemovedByWizard := True;
  InstallDir := ExpandConstant('{commonpf64}\BopoMola Mini');
  if FileExists(InstallDir + '\' + Tip64) or FileExists(InstallDir + '\' + Tip32) or
     FileExists(InstallDir + '\bopomola-mini-host.exe') or FileExists(InstallDir + '\bopomola-mini-settings.exe') or
     FileExists(InstallDir + '\' + SwitchTool) or FileExists(InstallDir + '\dnnl.dll') then
    RemoveDoneLabel.Caption :=
      '部分程式檔案仍在安裝位置。請先重新啟動 Windows，再重新安裝。'
  else if DirExists(InstallDir) then
    RemoveDoneLabel.Caption := '已解除安裝，但安裝資料夾仍有殘留項目：' + InstallDir
  else
    RemoveDoneLabel.Caption :=
      '已移除善解 Mini，可以立即重新安裝。若舊檔仍在使用中，Windows 會在程式釋放檔案後或下次重新啟動時清除。';
  RemoveDoneLabel.Caption := RemoveDoneLabel.Caption + #13#10 + #13#10 +
    '你的設定（HKCU\Software\BopoMolaMini）與選字記憶（%LOCALAPPDATA%\BopoMolaMini）已保留。';
  Result := True;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if CurPageID = RemoveConfirmPage.ID then
    Result := RunExistingUninstaller;
end;

procedure CancelButtonClick(CurPageID: Integer; var Cancel, Confirm: Boolean);
begin
  if RemovedByWizard then begin
    Cancel := True;
    Confirm := False;
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  InstalledVer, NewVer: Int64;
  InstalledPath, InstalledStr: String;
begin
  Result := '';
  if CompareText(ExpandConstant('{app}'), ExpandConstant('{commonpf64}\BopoMola Mini')) <> 0 then begin
    Result := '輸入法只能安裝在 Program Files 下的 BopoMola Mini 資料夾。';
    Exit;
  end;
  InstalledPath := ExpandConstant('{app}\bopomola-mini-host.exe');
  if FileExists(InstalledPath) and GetPackedVersion(InstalledPath, InstalledVer) and StrToVersion('{#AppVersion}.0', NewVer) then begin
    if ComparePackedVersion(InstalledVer, NewVer) > 0 then begin
      if not GetVersionNumbersString(InstalledPath, InstalledStr) then InstalledStr := '較新版本';
      Result := '這台電腦已安裝較新版本的善解 Mini（' + InstalledStr + '），無法降級至 {#AppVersion}。';
    end;
  end;
end;

function CanImportLearning: Boolean;
var
  Code: Integer;
  Command: String;
begin
  Result := False;
  Command := '-NoProfile -NonInteractive -Command "' +
    '$user = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent()); ' +
    'if ($user.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { exit 1 }; ' +
    '$base = [Environment]::GetFolderPath(''LocalApplicationData''); ' +
    '$src = [IO.Path]::Combine($base, ''Shanjie\learning\learning.tsv''); ' +
    '$dst = [IO.Path]::Combine($base, ''BopoMolaMini\learning\learning.tsv''); ' +
    'if ([IO.File]::Exists($src) -and -not [IO.File]::Exists($dst)) { exit 0 } else { exit 1 }"';
  if ExecAsOriginalUser(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
      Command, ExpandConstant('{sys}'), SW_HIDE, ewWaitUntilTerminated, Code) then
    Result := Code = 0;
end;

procedure StopHost;
var
  Locator, Service, Processes, Process: Variant;
  I, Count: Integer;
  HostPath: String;
  HadTerminateError: Boolean;
begin
  HostPath := ExpandConstant('{app}\bopomola-mini-host.exe');
  if not FileExists(HostPath) then Exit;
  Locator := CreateOleObject('WbemScripting.SWbemLocator');
  Service := Locator.ConnectServer('.', 'root\CIMV2');
  Processes := Service.ExecQuery('SELECT * FROM Win32_Process WHERE Name = ''bopomola-mini-host.exe''');
  Count := Processes.Count;
  HadTerminateError := False;
  for I := 0 to Count - 1 do begin
    Process := Processes.ItemIndex(I);
    if VarIsNull(Process.ExecutablePath) then Continue;
    if CompareText(Process.ExecutablePath, HostPath) <> 0 then Continue;
    if Process.Terminate(0) <> 0 then
      HadTerminateError := True;
  end;
  if HadTerminateError then begin
    Sleep(100);
    Processes := Service.ExecQuery('SELECT * FROM Win32_Process WHERE Name = ''bopomola-mini-host.exe''');
    Count := Processes.Count;
    for I := 0 to Count - 1 do begin
      Process := Processes.ItemIndex(I);
      if VarIsNull(Process.ExecutablePath) then Continue;
      if CompareText(Process.ExecutablePath, HostPath) = 0 then
        RaiseException('無法停止善解 Mini 常駐程式。請登出再登入後重試。');
    end;
  end;
end;

function SaveDirectory(const Name: String): Boolean;
var
  Path, PreviousPath: String;
  Attempt: Integer;
begin
  Result := False;
  Path := ExpandConstant('{app}\') + Name;
  PreviousPath := Path + '.previous';
  if not DirExists(Path) then Exit;
  if DirExists(PreviousPath) and not DelTree(PreviousPath, True, True, True) then
    RaiseException('無法清除上次安裝留下的資料夾：' + PreviousPath);
  for Attempt := 1 to 5 do begin
    StopHost;
    Sleep(300);
    if RenameFile(Path, PreviousPath) then begin
      Result := True;
      Exit;
    end;
  end;
  RaiseException('無法備份 ' + Path + '。請確認檔案未被使用，或登出再登入後重試。');
end;

procedure FinishDirectory(const Name: String);
var
  Path: String;
begin
  Path := ExpandConstant('{app}\') + Name;
  if Installed then begin
    if not DelTree(Path + '.previous', True, True, True) then
      RaiseException('無法清除舊版資料夾：' + Path + '.previous');
  end else begin
    if not RenameFile(Path + '.previous', Path) then
      RaiseException('無法還原 ' + Path + '。原始資料保留在 ' + Path + '.previous。');
  end;
end;

const
  DeleteAccess = $00010000;
  ShareReadWriteDelete = $00000007;
  OpenExisting = 3;
  OpenReparsePoint = $00200000;
  FileDispositionInfo = 4;
  FileDispositionInfoEx = 21;
  DispositionDelete = $01;
  DispositionPosixSemantics = $02;
  BackupSuffix = '.BopoMolaMini.pending';

function OpenBackup(const FileName: String; Access, Share: DWORD; Security: NativeInt;
  Creation, Flags: DWORD; Template: NativeInt): NativeInt;
  external 'CreateFileW@kernel32.dll stdcall';
function SetDispositionEx(FileHandle: NativeInt; InfoClass: DWORD; var Flags: DWORD; Size: DWORD): BOOL;
  external 'SetFileInformationByHandle@kernel32.dll stdcall';
function SetDisposition(FileHandle: NativeInt; InfoClass: DWORD; var Delete: Byte; Size: DWORD): BOOL;
  external 'SetFileInformationByHandle@kernel32.dll stdcall';
function CloseHandle(FileHandle: NativeInt): BOOL;
  external 'CloseHandle@kernel32.dll stdcall';

function TryDeleteBackup(const Path: String): Boolean;
var
  FileHandle: NativeInt;
  Flags: DWORD;
  DeleteOnClose: Byte;
begin
  Result := DeleteFile(Path);
  if Result then Exit;
  FileHandle := OpenBackup(Path, DeleteAccess, ShareReadWriteDelete, 0, OpenExisting, OpenReparsePoint, 0);
  if FileHandle = -1 then begin
    Log('無法開啟舊檔供刪除：' + SysErrorMessage(DLLGetLastError));
    Exit;
  end;
  try
    Flags := DispositionDelete or DispositionPosixSemantics;
    Result := SetDispositionEx(FileHandle, FileDispositionInfoEx, Flags, SizeOf(Flags));
    if not Result then begin
      DeleteOnClose := 1;
      Result := SetDisposition(FileHandle, FileDispositionInfo, DeleteOnClose, SizeOf(DeleteOnClose));
      if not Result then Log('無法標記舊檔供刪除：' + SysErrorMessage(DLLGetLastError));
    end;
  finally
    if not CloseHandle(FileHandle) then
      RaiseException('無法關閉舊檔：' + SysErrorMessage(DLLGetLastError));
  end;
end;

procedure DeleteBackup(const Path: String);
begin
  if not TryDeleteBackup(Path) then RestartReplace(Path, '');
end;

procedure ReadQueuedDeletes(const ValueName: String; Paths: TStringList);
var
  Raw, Source: String;
  Entries: TArrayOfString;
  I: Integer;
begin
  if not RegQueryMultiStringValue(HKLM64, 'SYSTEM\CurrentControlSet\Control\Session Manager', ValueName, Raw) then Exit;
  Entries := StringSplit(Raw, [#0], stAll);
  I := 0;
  while I + 1 < GetArrayLength(Entries) do begin
    Source := Entries[I];
    if Copy(Source, 1, 2) = '*1' then Delete(Source, 1, 2);
    if (Entries[I + 1] = '') and (Copy(Source, 1, 4) = '\??\') then
      Paths.Add(Copy(Source, 5, Length(Source)));
    I := I + 2;
  end;
end;

procedure CleanQueuedBackups;
var
  Root, Dir, Path: String;
  Folder, Item: TFindRec;
  Pending: TStringList;
begin
  Root := ExpandConstant('{commonpf64}\');
  if not FindFirst(Root + 'is-??????????' + BackupSuffix, Folder) then Exit;
  Pending := TStringList.Create;
  try
    ReadQueuedDeletes('PendingFileRenameOperations', Pending);
    ReadQueuedDeletes('PendingFileRenameOperations2', Pending);
    repeat
      Dir := Root + Folder.Name;
      { Unscheduled backups may be the only remaining copy after a failed rollback. }
      if ((Folder.Attributes and (FILE_ATTRIBUTE_DIRECTORY or FILE_ATTRIBUTE_REPARSE_POINT)) = FILE_ATTRIBUTE_DIRECTORY)
         and (Pending.IndexOf(Dir) >= 0) then begin
        if FindFirst(Dir + '\*', Item) then begin
          try
            repeat
              Path := Dir + '\' + Item.Name;
              if ((Item.Attributes and (FILE_ATTRIBUTE_DIRECTORY or FILE_ATTRIBUTE_REPARSE_POINT)) = 0)
                 and (Pending.IndexOf(Path) >= 0) then
                TryDeleteBackup(Path);
            until not FindNext(Item);
          finally
            FindClose(Item);
          end;
        end;
        if not RemoveDir(Dir) then Log('舊檔暫存目錄仍待 Windows 清除：' + Dir);
      end;
    until not FindNext(Folder);
  finally
    Pending.Free;
    FindClose(Folder);
  end;
end;

procedure MoveAside(const Name: String; Legacy: Boolean);
var
  Path, Backup: String;
begin
  Path := ExpandConstant('{app}\') + Name;
  if not FileExists(Path) then Exit;
  if BackupDir = '' then begin
    BackupDir := GenerateUniqueName(ExpandConstant('{commonpf64}'), BackupSuffix);
    if not CreateDir(BackupDir) then
      RaiseException('無法建立舊版檔案暫存目錄：' + BackupDir);
    SavedFiles := TStringList.Create;
  end;
  Backup := BackupDir + '\' + Name + '.tmp';
  if not RenameFile(Path, Backup) then begin
    if Legacy then
      DeleteBackup(Path)
    else
      Log('無法搬移，交由安裝程式處理使用中的檔案：' + Path);
    Exit;
  end;
  SavedFiles.Add(Name);
  { Inno replays regserver entries by their original paths after usUninstall. }
  if IsUninstaller and ((Name = Tip64) or (Name = Tip32)) then
    if not CopyFile(Backup, Path, True) then
      RaiseException('無法建立取消註冊所需的輸入法元件副本：' + Path);
end;

procedure SaveBinary(const Name: String);
var
  Found: TFindRec;
begin
  if FindFirst(ExpandConstant('{app}\') + Name + '.old-*', Found) then begin
    try
      repeat
        if (Found.Attributes and FILE_ATTRIBUTE_DIRECTORY) = 0 then
          MoveAside(Found.Name, True);
      until not FindNext(Found);
    finally
      FindClose(Found);
    end;
  end;
  MoveAside(Name, False);
end;

procedure SwitchBeforeUninstall;
var
  Code: Integer;
  Warning: String;
begin
  if not Exec(ExpandConstant('{app}\') + SwitchTool, '--before-uninstall',
      ExpandConstant('{sys}'), SW_HIDE, ewWaitUntilTerminated, Code) then
    Warning := '無法啟動輸入法切換工具：' + SysErrorMessage(Code)
  else begin
    Log('Mini input profile switch result: ' + IntToStr(Code));
    case Code of
      0, 10: Exit;
      11: Warning := '找不到其他已啟用的輸入法或鍵盤。';
      13: Warning := '無法確認目前桌面使用者的輸入法。';
    else
      Warning := '無法確認輸入法是否已切換。';
    end;
  end;
  Log(Warning);
  if not UninstallSilent or (ExpandConstant('{param:MiniInteractive|0}') = '1') then
    MsgBox(Warning + #13#10 + '若仍在使用善解 Mini，請先按 Win + 空白鍵切換至其他輸入法，再按「確定」繼續移除。',
      mbInformation, MB_OK);
end;

procedure SaveBinaries;
begin
  CleanQueuedBackups;
  StopHost;
  SaveBinary(Tip64);
  SaveBinary(Tip32);
  SaveBinary('bopomola-mini-settings.exe');
  SaveBinary(SwitchTool);
  SaveBinary('bopomola-mini-host.exe');
  SaveBinary('dnnl.dll');
end;

procedure FinishBinaries(Committed: Boolean);
var
  I: Integer;
  Name, Path, Backup, Errors: String;
begin
  if SavedFiles = nil then Exit;
  Errors := '';
  for I := 0 to SavedFiles.Count - 1 do begin
    Name := SavedFiles[I];
    Path := ExpandConstant('{app}\') + Name;
    Backup := BackupDir + '\' + Name + '.tmp';
    try
      if Committed then begin
        DeleteBackup(Backup);
      end else begin
        if FileExists(Path) and not RenameFile(Path, Backup + '.failed') then
          RaiseException('無法移除未完成安裝的檔案：' + Path);
        if not RenameFile(Backup, Path) then
          RaiseException('無法還原檔案：' + Path);
        if not IsUninstaller and ((Name = Tip64) or (Name = Tip32)) then
          RegisterServer(Name = Tip64, Path, False);
        if FileExists(Backup + '.failed') then DeleteBackup(Backup + '.failed');
      end;
    except
      Errors := Errors + GetExceptionMessage + #13#10;
    end;
  end;
  SavedFiles.Free;
  SavedFiles := nil;
  if Errors <> '' then
    RaiseException(Errors + '請檢查備份目錄：' + BackupDir);
  if not RemoveDir(BackupDir) then RestartReplace(BackupDir, '');
end;

procedure ImportLearning;
var
  Code: Integer;
  Command: String;
begin
  Command := '-NoProfile -NonInteractive -Command "' +
    '$ErrorActionPreference = ''Stop''; ' +
    '$user = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent()); ' +
    'if ($user.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { exit 1 }; ' +
    '$base = [Environment]::GetFolderPath(''LocalApplicationData''); ' +
    '$src = [IO.Path]::Combine($base, ''Shanjie\learning\learning.tsv''); ' +
    '$dir = [IO.Path]::Combine($base, ''BopoMolaMini\learning''); ' +
    '$dst = [IO.Path]::Combine($dir, ''learning.tsv''); ' +
    'if ([IO.File]::Exists($dst)) { exit 0 }; ' +
    '[IO.Directory]::CreateDirectory($dir) | Out-Null; [IO.File]::Copy($src, $dst, $false)"';
  ImportFailed := True;
  if ExecAsOriginalUser(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
      Command, ExpandConstant('{sys}'), SW_HIDE, ewWaitUntilTerminated, Code) then
    ImportFailed := Code <> 0;
  if ImportFailed then
    RaiseException('善解 Mini 已安裝，但無法匯入選字記憶。請確認原版有記錄，並以一般使用者身分啟動安裝程式。');
end;

function GetCustomSetupExitCode: Integer;
begin
  Result := 0;
  if ImportFailed then Result := 10;
  if CleanupFailed then Result := 11;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssInstall then begin
    SavedData := SaveDirectory('data');
    SavedLicenses := SaveDirectory('LICENSES');
    SaveBinaries;
  end else if CurStep = ssPostInstall then begin
    Installed := True;
    CleanupFailed := True;
    FinishBinaries(True);
    CleanupFailed := False;
    if WizardIsTaskSelected('import') then
      ImportLearning;
  end;
end;

procedure DeinitializeSetup;
begin
  try
    if SavedData then FinishDirectory('data');
  finally
    try
      if SavedLicenses then FinishDirectory('LICENSES');
    finally
      if not Installed then FinishBinaries(False);
    end;
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Path32, Path64: String;
  Removed32, Removed64: Boolean;
begin
  if CurUninstallStep = usUninstall then begin
    SwitchBeforeUninstall;
    Path32 := ExpandConstant('{app}\') + Tip32;
    Path64 := ExpandConstant('{app}\') + Tip64;
    Removed32 := False;
    Removed64 := False;
    try
      { Disconnect TSF before stopping the host. The regserver entries also cover older installs. }
      if FileExists(Path32) then begin
        Removed32 := UnregisterServer(False, Path32, False);
        if not Removed32 then Log('無法預先取消 32 位元輸入法註冊，將由解除安裝程式重試。');
      end;
      if FileExists(Path64) then begin
        Removed64 := UnregisterServer(True, Path64, False);
        if not Removed64 then Log('無法預先取消 64 位元輸入法註冊，將由解除安裝程式重試。');
      end;
      SaveBinaries;
    except
      try
        FinishBinaries(False);
      finally
        try
          if Removed64 then RegisterServer(True, Path64, False);
        finally
          if Removed32 then RegisterServer(False, Path32, False);
        end;
      end;
      RaiseException(GetExceptionMessage);
    end;
  end else if CurUninstallStep = usPostUninstall then
    FinishBinaries(True);
end;
