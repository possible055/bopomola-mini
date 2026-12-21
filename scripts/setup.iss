#define AppVersion GetStringFileInfo("..\dist\bopomola-mini-host.exe", "FileVersion")
#if AppVersion == "" || AppVersion == "0.0.0"
  #error Set SHANJIE_VERSION before running scripts\build.ps1 so the installer has a release version
#endif
#if !FileExists("..\dist\data\lm\bigram.sjli") || !FileExists("..\dist\data\lexicon\lexicon-core.sjlx") || !FileExists("..\dist\data\lexicon\predidx-core.sjpi") || !FileExists("..\dist\dnnl.dll")
  #error Build the full distribution (including scripts\build-onednn.ps1 and scripts\build.ps1) before packaging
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
WizardStyle=modern

[Languages]
Name: "zhTW"; MessagesFile: "compiler:Languages\ChineseTraditional.isl"

[Messages]
FinishedLabel=已安裝善解 Mini。按 Win + 空白鍵切換輸入法。如果清單裡沒有善解 Mini，請到 Windows 繁體中文的語言選項新增鍵盤。%n%n更新後請登出再登入，讓已開啟的程式載入新版輸入法。

[Tasks]
Name: "import"; Description: "從原版善解複製選字記憶（不覆寫 Mini 現有的記錄）"; Flags: unchecked; Check: CanImportLearning

[Files]
Source: "..\dist\data\*"; DestDir: "{app}\data"; Flags: ignoreversion recursesubdirs
Source: "..\dist\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\dist\LICENSES\*"; DestDir: "{app}\LICENSES"; Flags: ignoreversion recursesubdirs
Source: "..\dist\bopomola-mini-settings.exe"; DestDir: "{app}"; Flags: ignoreversion restartreplace uninsrestartdelete
Source: "..\dist\bopomola_mini_tip.dll"; DestDir: "{app}"; Flags: ignoreversion 64bit regserver restartreplace uninsrestartdelete
Source: "..\dist\bopomola_mini_tip32.dll"; DestDir: "{app}"; Flags: ignoreversion 32bit regserver restartreplace uninsrestartdelete
Source: "..\dist\bopomola-mini-host.exe"; DestDir: "{app}"; Flags: ignoreversion restartreplace uninsrestartdelete; BeforeInstall: StopHost
Source: "..\dist\dnnl.dll"; DestDir: "{app}"; Flags: ignoreversion 64bit restartreplace uninsrestartdelete

[Registry]
Root: HKLM64; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "BopoMolaMiniHost"; ValueData: """{app}\bopomola-mini-host.exe"" --resident --logon"; Flags: uninsdeletevalue

[Icons]
Name: "{commonprograms}\善解 Mini 設定"; Filename: "{app}\bopomola-mini-settings.exe"

[Run]
Filename: "{app}\bopomola-mini-host.exe"; Parameters: "--resident --logon"; Flags: runasoriginaluser nowait postinstall skipifsilent; Description: "啟動善解 Mini 常駐程式"

[Code]
var
  SavedData, SavedLicenses: Boolean;
  Installed, ImportFailed: Boolean;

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
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssInstall then begin
    SavedData := SaveDirectory('data');
    SavedLicenses := SaveDirectory('LICENSES');
  end else if CurStep = ssPostInstall then begin
    Installed := True;
    if WizardIsTaskSelected('import') then
      ImportLearning;
  end;
end;

procedure DeinitializeSetup;
begin
  try
    if SavedData then FinishDirectory('data');
  finally
    if SavedLicenses then FinishDirectory('LICENSES');
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then StopHost;
end;
