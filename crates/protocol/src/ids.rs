pub const BUILTIN_CHAT_APPS: [&str; 14] = [
    "discord.exe",
    "line.exe",
    "slack.exe",
    "telegram.exe",
    "whatsapp.exe",
    "whatsapp.root.exe",
    "wechat.exe",
    "weixin.exe",
    "messenger.exe",
    "signal.exe",
    "element.exe",
    "teams.exe",
    "ms-teams.exe",
    "qq.exe",
];

pub const PASSWORD_MANAGERS: [&str; 10] = [
    "1password.exe",
    "bitwarden.exe",
    "keepassxc.exe",
    "keepass.exe",
    "enpass.exe",
    "dashlane.exe",
    "lastpass.exe",
    "protonpass.exe",
    "roboform.exe",
    "nordpass.exe",
];

pub const CANDIDATE_CLASS: &str = "BopoMolaMiniCandidate";
pub const CANDIDATE_DESCRIPTION: &str = "善解 Mini 候選字";
pub const ACTIVE_DESCRIPTION: &str = "善解 Mini 作用中範圍";
pub const COMPOSITION_DESCRIPTION: &str = "善解 Mini 組字";

pub struct Ids {
    /// The text service's COM class.
    pub clsid: u128,
    /// The language profile (zh-TW, 0x0404).
    pub profile: u128,
    /// The display attribute of the composition (dashed underline).
    pub display_attr: u128,
    /// The display attribute of the active word/span or open English run (solid underline + highlight).
    pub display_attr_active: u128,
    /// The `ITfCandidateListUIElement` GUID for UILess mode.
    pub ui_element_cand: u128,
    /// The profile's name in the Windows input-method list, language bar, and COM class key.
    pub profile_name: &'static str,
    /// The start of the pipe name, up to the user SID: `\\.\pipe\<prefix><user SID>-<session id>`.
    pub pipe_prefix: &'static str,
    /// The `HKCU` subkey of the user's settings.
    pub settings_key: &'static str,
    /// The folder under `%LOCALAPPDATA%` (holds `learning\`, `shuangpin-custom.dat`, `host.lock`).
    pub data_dir: &'static str,
    /// Executable file names.
    pub host_exe: &'static str,
    pub tip_dll: &'static str,
    pub tip32_dll: &'static str,
    pub settings_exe: &'static str,
}

/// Benchmark builds use their own pipe, settings and data, so a run never reaches the installed host or the user's learning.
pub const BENCH_BUILD: bool = cfg!(feature = "bench-identity");

/// The single identity of BopoMola Mini.
/// All 5 GUIDs were generated with PowerShell `[guid]::NewGuid()`.
pub const IDS: Ids = Ids {
    clsid: 0x4a3fea83_c797_4c97_9afc_8bb44b6fbbb9,
    profile: 0x1e024a78_0d20_4ee9_8e9d_80bde4f726de,
    display_attr: 0x09c75422_7f0f_45a7_aaba_e3226c6f895d,
    display_attr_active: 0x5daccff3_ce91_4e01_b98f_caa6dd9fd11f,
    ui_element_cand: 0x57921c2c_6a54_4335_8cf4_e6e41533e230,
    profile_name: "善解 Mini 輸入法",
    pipe_prefix: if BENCH_BUILD { "bopomola-bench-" } else { "bopomola-mini-" },
    settings_key: if BENCH_BUILD { r"Software\BopoMolaMiniBench" } else { r"Software\BopoMolaMini" },
    data_dir: if BENCH_BUILD { "BopoMolaMiniBench" } else { "BopoMolaMini" },
    host_exe: "bopomola-mini-host.exe",
    tip_dll: "bopomola_mini_tip.dll",
    tip32_dll: "bopomola_mini_tip32.dll",
    settings_exe: "bopomola-mini-settings.exe",
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guids_and_identity_are_valid_and_distinct_from_upstream() {
        let guids = [IDS.clsid, IDS.profile, IDS.display_attr, IDS.display_attr_active, IDS.ui_element_cand];
        for i in 0..guids.len() {
            assert_ne!(guids[i], 0, "GUID {i} must be non-zero");
            for j in (i + 1)..guids.len() {
                assert_ne!(guids[i], guids[j], "GUIDs at {i} and {j} must be distinct");
            }
        }
        assert_ne!(IDS.clsid, 0xcff5e6bc_dcce_4b58_8b53_fd7e67c8d182);
        assert_ne!(IDS.clsid, 0x3e71b7b0_e549_4c6e_b73b_36ddce57fb30);
    }
}
