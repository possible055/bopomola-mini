use bopomola_winutil::pipeio;
use std::ffi::c_void;
use std::ptr::{null, null_mut};
use windows::Win32::Networking::WinHttp::{
    INTERNET_DEFAULT_HTTPS_PORT, WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_DISABLE_COOKIES,
    WINHTTP_DISABLE_REDIRECTS, WINHTTP_FLAG_SECURE, WINHTTP_OPTION_DISABLE_FEATURE, WINHTTP_QUERY_FLAG_NUMBER,
    WINHTTP_QUERY_LOCATION, WINHTTP_QUERY_STATUS_CODE, WinHttpCloseHandle, WinHttpConnect, WinHttpOpen,
    WinHttpOpenRequest, WinHttpQueryHeaders, WinHttpReceiveResponse, WinHttpSendRequest, WinHttpSetOption,
    WinHttpSetTimeouts,
};
use windows::core::{Error, PCWSTR, Result, w};

const USER_AGENT: PCWSTR = w!("BopoMola-Mini");
const HOST: PCWSTR = w!("github.com");
const LATEST_PATH: PCWSTR = w!("/possible055/bopomola-mini/releases/latest");
const RELEASES_URL: &str = "https://github.com/possible055/bopomola-mini/releases";
const TIMEOUT_MS: i32 = 5_000;

type Version = (u16, u16, u16);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckResult {
    UpToDate,
    Available(Version),
    NoRelease,
    Offline(u32),
    Unexpected,
}

impl CheckResult {
    pub fn message(self) -> String {
        match self {
            Self::UpToDate => "目前已是最新版本。".into(),
            Self::Available((major, minor, patch)) => format!("有新版本 v{major}.{minor}.{patch}。"),
            Self::NoRelease => "目前沒有可下載的版本。".into(),
            Self::Offline(code) => format!("無法連線到 GitHub（錯誤碼 {code}）。"),
            Self::Unexpected => "無法判斷最新版本，請到下載頁面確認。".into(),
        }
    }

    pub fn offers_download(self) -> bool {
        matches!(self, Self::Available(_) | Self::Offline(_) | Self::Unexpected)
    }
}

pub fn check() -> CheckResult {
    let current = parse_version(env!("SHANJIE_BUILD_VERSION")).expect("build.rs validates the version");
    match request_latest() {
        Ok((status, location)) => interpret(status, &location, current),
        Err(e) => CheckResult::Offline(pipeio::win32(&e)),
    }
}

fn interpret(status: u32, location: &str, current: Version) -> CheckResult {
    let Some(rest) = location.strip_prefix(RELEASES_URL).filter(|_| status == 302) else {
        return CheckResult::Unexpected;
    };
    if rest.is_empty() {
        return CheckResult::NoRelease;
    }
    match rest.strip_prefix("/tag/v").and_then(parse_version) {
        Some(latest) if latest > current => CheckResult::Available(latest),
        Some(_) => CheckResult::UpToDate,
        None => CheckResult::Unexpected,
    }
}

fn parse_version(text: &str) -> Option<Version> {
    // `u16::from_str` also accepts "+1" and "01"; only the canonical spelling is a release tag.
    let mut parts = text.split('.').map(|part| part.parse::<u16>().ok().filter(|n| n.to_string() == part));
    let version = (parts.next()??, parts.next()??, parts.next()??);
    parts.next().is_none().then_some(version)
}

struct Internet(*mut c_void);

impl Internet {
    fn new(raw: *mut c_void) -> Result<Self> {
        if raw.is_null() { Err(Error::from_thread()) } else { Ok(Self(raw)) }
    }
}

impl Drop for Internet {
    fn drop(&mut self) {
        // SAFETY: owned WinHTTP handle, closed once.
        unsafe {
            let _ = WinHttpCloseHandle(self.0);
        }
    }
}

/// Returns the status code and the `Location` header, empty when the header is missing or does not fit the buffer.
fn request_latest() -> Result<(u32, String)> {
    // SAFETY: constant NUL-terminated strings; each handle outlives the handles and calls that use it.
    let (_session, _connection, request) = unsafe {
        let session = Internet::new(WinHttpOpen(
            USER_AGENT,
            WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
            PCWSTR::null(),
            PCWSTR::null(),
            0,
        ))?;
        WinHttpSetTimeouts(session.0, TIMEOUT_MS, TIMEOUT_MS, TIMEOUT_MS, TIMEOUT_MS)?;
        let connection = Internet::new(WinHttpConnect(session.0, HOST, INTERNET_DEFAULT_HTTPS_PORT, 0))?;
        let request = Internet::new(WinHttpOpenRequest(
            connection.0,
            w!("HEAD"),
            LATEST_PATH,
            PCWSTR::null(),
            PCWSTR::null(),
            null(),
            WINHTTP_FLAG_SECURE,
        ))?;
        let disabled = WINHTTP_DISABLE_COOKIES | WINHTTP_DISABLE_REDIRECTS;
        WinHttpSetOption(Some(request.0), WINHTTP_OPTION_DISABLE_FEATURE, Some(&disabled.to_ne_bytes()))?;
        WinHttpSendRequest(request.0, None, None, 0, 0, 0)?;
        WinHttpReceiveResponse(request.0, null_mut())?;
        (session, connection, request)
    };

    let mut status = 0u32;
    let mut size = size_of_val(&status) as u32;
    // SAFETY: `size` is the byte length of the writable `status`.
    unsafe {
        WinHttpQueryHeaders(
            request.0,
            WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
            PCWSTR::null(),
            Some((&raw mut status).cast()),
            &mut size,
            null_mut(),
        )?;
    }

    let mut buffer = [0u16; 256];
    let mut size = size_of_val(&buffer) as u32;
    // SAFETY: `size` is the byte length of the writable `buffer`.
    let found = unsafe {
        WinHttpQueryHeaders(
            request.0,
            WINHTTP_QUERY_LOCATION,
            PCWSTR::null(),
            Some(buffer.as_mut_ptr().cast()),
            &mut size,
            null_mut(),
        )
    };
    let location = match found {
        Ok(()) => String::from_utf16_lossy(&buffer[..size as usize / size_of::<u16>()]),
        Err(_) => String::new(),
    };
    Ok((status, location))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpret_accepts_only_this_repository_release_redirects() {
        use CheckResult::{Available, NoRelease, Unexpected, UpToDate};

        const BASE: &str = "https://github.com/possible055/bopomola-mini/releases";
        let cases = [
            (302, format!("{BASE}/tag/v0.3.0"), Available((0, 3, 0))),
            (302, format!("{BASE}/tag/v0.2.10"), Available((0, 2, 10))),
            (302, format!("{BASE}/tag/v0.2.9"), UpToDate),
            (302, format!("{BASE}/tag/v0.1.12"), UpToDate),
            (302, BASE.to_owned(), NoRelease),
            (404, String::new(), Unexpected),
            (301, "https://github.com/possible055/renamed/releases/latest".to_owned(), Unexpected),
            (301, format!("{BASE}/tag/v0.3.0"), Unexpected),
            (302, String::new(), Unexpected),
            (302, "https://github.com/someone/bopomola-mini/releases/tag/v0.3.0".to_owned(), Unexpected),
            (302, "http://github.com/possible055/bopomola-mini/releases/tag/v0.3.0".to_owned(), Unexpected),
            (302, format!("{BASE}-old/tag/v0.3.0"), Unexpected),
            (302, format!("{BASE}/tag/0.3.0"), Unexpected),
            (302, format!("{BASE}/tag/v0.3"), Unexpected),
            (302, format!("{BASE}/tag/v0.3.0.1"), Unexpected),
            (302, format!("{BASE}/tag/v0.3.0-rc1"), Unexpected),
            (302, format!("{BASE}/tag/v0.+3.0"), Unexpected),
            (302, format!("{BASE}/tag/v0.03.0"), Unexpected),
            (302, format!("{BASE}/tag/v0.3.65536"), Unexpected),
        ];
        for (status, location, expected) in cases {
            assert_eq!(interpret(status, &location, (0, 2, 9)), expected, "{status} {location}");
        }
    }
}
