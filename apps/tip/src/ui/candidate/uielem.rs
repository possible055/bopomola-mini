use crate::guard;
use crate::guids::UI_ELEMENT_CAND;
use crate::tsf::{com_identity_key, same_com_identity};
use std::cell::RefCell;
use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG, E_NOTIMPL, E_POINTER, HWND, TRUE};
use windows::Win32::UI::TextServices::{
    ITfCandidateListUIElement, ITfCandidateListUIElement_Impl, ITfDocumentMgr, ITfUIElement, ITfUIElement_Impl,
    ITfUIElementMgr, TF_CLUIE_COUNT, TF_CLUIE_CURRENTPAGE, TF_CLUIE_DOCUMENTMGR, TF_CLUIE_PAGEINDEX,
    TF_CLUIE_SELECTION, TF_CLUIE_STRING,
};
use windows::Win32::UI::WindowsAndMessaging::{KillTimer, SetTimer, USER_TIMER_MINIMUM};
use windows::core::{BOOL, BSTR, GUID};
use windows_core::{ComObject, Error, Result, implement};

/// `TF_INVALID_UIELEMENTID` (`msctf.h`, `(DWORD)-1`).
pub const TF_INVALID_UIELEMENTID: u32 = u32::MAX;

const ALL_CLUIE_FLAGS: u32 = TF_CLUIE_DOCUMENTMGR
    | TF_CLUIE_COUNT
    | TF_CLUIE_SELECTION
    | TF_CLUIE_STRING
    | TF_CLUIE_PAGEINDEX
    | TF_CLUIE_CURRENTPAGE;

/// Constant UIElement description (R2 / W8-04: NEVER contains candidate text).
pub(super) const DESCRIPTION: &str = bopomola_protocol::ids::CANDIDATE_DESCRIPTION;

/// Overwrites every `u16` in `buf` with `0` using volatile writes so R2 zeroing cannot be elided.
pub(crate) fn zero_u16_slice(buf: &mut [u16]) {
    for slot in buf.iter_mut() {
        // SAFETY: `slot` is a valid, aligned mutable reference inside `buf`.
        unsafe { std::ptr::write_volatile(slot, 0u16) };
    }
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

/// Computes the visible-page group starts (max 5 groups of stride 9) and count for `GetPageIndex`.
fn page_starts_for(item_count: usize, columns: u8) -> ([u32; 5], usize) {
    let mut starts = [0u32; 5];
    if item_count == 0 {
        return (starts, 0);
    }
    if columns == 0 {
        starts[0] = 0;
        return (starts, 1);
    }
    let page_cnt = item_count.div_ceil(9).clamp(1, 5);
    for (i, slot) in starts.iter_mut().take(page_cnt).enumerate() {
        *slot = (i * 9) as u32;
    }
    (starts, page_cnt)
}

/// Visible-page candidate cache for `ITfCandidateListUIElement`. Intentionally does NOT derive `Debug` (R2 / W8-04).
struct Cache {
    items: Vec<Vec<u16>>,
    selected: Option<usize>,
    columns: u8,
    doc_mgr: Option<ITfDocumentMgr>,
    shown: bool,
    updated_flags: u32,
}

impl Cache {
    fn empty() -> Self {
        Self { items: Vec::new(), selected: None, columns: 0, doc_mgr: None, shown: false, updated_flags: 0 }
    }

    fn clear_and_zero(&mut self) {
        for item in &mut self.items {
            zero_u16_slice(item.as_mut_slice());
            item.clear();
            item.shrink_to_fit();
        }
        self.items.clear();
        self.items.shrink_to_fit();
        self.selected = None;
        self.columns = 0;
        self.doc_mgr = None;
        self.shown = false;
        self.updated_flags = 0;
    }

    /// Updates the cache from the new visible page and computes the exact `TF_CLUIE_*` change bitmask.
    fn update(&mut self, items: &[Vec<u16>], selected: usize, columns: u8, doc_mgr: Option<ITfDocumentMgr>) -> u32 {
        let mut flags = 0u32;
        let old_dm = self.doc_mgr.as_ref().map(com_identity_key);
        let new_dm = doc_mgr.as_ref().map(com_identity_key);
        if old_dm != new_dm {
            flags |= TF_CLUIE_DOCUMENTMGR;
        }
        if self.items.len() != items.len() {
            flags |= TF_CLUIE_COUNT;
        }
        if self.selected != Some(selected) {
            flags |= TF_CLUIE_SELECTION;
        }
        if self.items != items {
            flags |= TF_CLUIE_STRING;
        }
        let old_pages = page_starts_for(self.items.len(), self.columns);
        let new_pages = page_starts_for(items.len(), columns);
        if old_pages != new_pages {
            flags |= TF_CLUIE_PAGEINDEX;
        }
        let old_cur = self.selected.map(|s| if self.columns == 0 { 0 } else { s / 9 });
        let new_cur = Some(if columns == 0 { 0 } else { selected / 9 });
        if old_cur != new_cur {
            flags |= TF_CLUIE_CURRENTPAGE;
        }

        for old in &mut self.items {
            zero_u16_slice(old.as_mut_slice());
        }
        self.items = items.to_vec();
        self.selected = Some(selected);
        self.columns = columns;
        self.doc_mgr = doc_mgr;
        self.updated_flags = if flags == 0 { TF_CLUIE_SELECTION } else { flags };
        self.updated_flags
    }
}

impl Drop for Cache {
    fn drop(&mut self) {
        self.clear_and_zero();
    }
}

/// COM implementation of `ITfCandidateListUIElement` (and its parent `ITfUIElement`).
#[implement(ITfCandidateListUIElement)]
pub struct CandUIElement {
    cache: RefCell<Cache>,
}

impl CandUIElement {
    pub(super) fn new_with(
        items: &[Vec<u16>],
        selected: usize,
        columns: u8,
        doc_mgr: Option<ITfDocumentMgr>,
    ) -> ComObject<Self> {
        let mut cache = Cache::empty();
        cache.items = items.to_vec();
        cache.selected = Some(selected);
        cache.columns = columns;
        cache.doc_mgr = doc_mgr;
        cache.shown = true;
        cache.updated_flags = ALL_CLUIE_FLAGS;
        Self { cache: RefCell::new(cache) }.into()
    }

    pub fn clear_cache(&self) {
        if let Ok(mut c) = self.cache.try_borrow_mut() {
            c.clear_and_zero();
        }
    }
}

impl ITfUIElement_Impl for CandUIElement_Impl {
    fn GetDescription(&self) -> Result<BSTR> {
        guard::com_with(|| guard::alloc_bstr_str(DESCRIPTION), || self.clear_cache())
    }

    fn GetGUID(&self) -> Result<GUID> {
        guard::com_with(|| Ok(UI_ELEMENT_CAND), || self.clear_cache())
    }

    fn Show(&self, bshow: BOOL) -> Result<()> {
        guard::com_with(
            || {
                let Ok(mut c) = self.cache.try_borrow_mut() else {
                    return Err(Error::from_hresult(E_FAIL));
                };
                c.shown = bshow.as_bool();
                Ok(())
            },
            || self.clear_cache(),
        )
    }

    fn IsShown(&self) -> Result<BOOL> {
        guard::com_with(
            || {
                let Ok(c) = self.cache.try_borrow() else {
                    return Err(Error::from_hresult(E_FAIL));
                };
                Ok(BOOL::from(c.shown))
            },
            || self.clear_cache(),
        )
    }
}

impl ITfCandidateListUIElement_Impl for CandUIElement_Impl {
    fn GetUpdatedFlags(&self) -> Result<u32> {
        guard::com_with(
            || {
                let Ok(c) = self.cache.try_borrow() else {
                    return Err(Error::from_hresult(E_FAIL));
                };
                Ok(c.updated_flags)
            },
            || self.clear_cache(),
        )
    }

    fn GetDocumentMgr(&self) -> Result<ITfDocumentMgr> {
        guard::com_with(
            || {
                let Ok(c) = self.cache.try_borrow() else {
                    return Err(Error::from_hresult(E_FAIL));
                };
                c.doc_mgr.clone().ok_or_else(|| Error::from_hresult(E_FAIL))
            },
            || self.clear_cache(),
        )
    }

    fn GetCount(&self) -> Result<u32> {
        guard::com_with(
            || {
                let Ok(c) = self.cache.try_borrow() else {
                    return Err(Error::from_hresult(E_FAIL));
                };
                Ok(c.items.len() as u32)
            },
            || self.clear_cache(),
        )
    }

    fn GetSelection(&self) -> Result<u32> {
        guard::com_with(
            || {
                let Ok(c) = self.cache.try_borrow() else {
                    return Err(Error::from_hresult(E_FAIL));
                };
                match c.selected {
                    Some(sel) if sel < c.items.len() => Ok(sel as u32),
                    _ => Err(Error::from_hresult(E_FAIL)),
                }
            },
            || self.clear_cache(),
        )
    }

    fn GetString(&self, uindex: u32) -> Result<BSTR> {
        guard::com_with(
            || {
                let Ok(c) = self.cache.try_borrow() else {
                    return Err(Error::from_hresult(E_FAIL));
                };
                let idx = uindex as usize;
                if idx >= c.items.len() {
                    return Err(Error::from_hresult(E_INVALIDARG));
                }
                guard::alloc_bstr_units(&c.items[idx])
            },
            || self.clear_cache(),
        )
    }

    fn GetPageIndex(&self, pindex: *mut u32, usize_cap: u32, pupagecnt: *mut u32) -> Result<()> {
        guard::com_with(
            || {
                if pupagecnt.is_null() {
                    return Err(Error::from_hresult(E_POINTER));
                }
                let Ok(c) = self.cache.try_borrow() else {
                    return Err(Error::from_hresult(E_FAIL));
                };
                let (starts, page_cnt) = page_starts_for(c.items.len(), c.columns);
                // SAFETY: checked non-null above.
                unsafe { *pupagecnt = page_cnt as u32 };
                if pindex.is_null() {
                    // TSF standard two-phase length query: `pIndex == NULL` returns `S_OK` with `*puPageCnt`.
                    return Ok(());
                }
                if usize_cap < page_cnt as u32 {
                    return Err(Error::from_hresult(E_INVALIDARG));
                }
                for (i, &start) in starts.iter().take(page_cnt).enumerate() {
                    // SAFETY: `pindex` is non-null and caller declared capacity `usize_cap >= page_cnt`.
                    unsafe { pindex.add(i).write(start) };
                }
                Ok(())
            },
            || self.clear_cache(),
        )
    }

    fn SetPageIndex(&self, _pindex: *const u32, _upagecnt: u32) -> Result<()> {
        guard::com_with(|| Err(Error::from_hresult(E_NOTIMPL)), || self.clear_cache())
    }

    fn GetCurrentPage(&self) -> Result<u32> {
        guard::com_with(
            || {
                let Ok(c) = self.cache.try_borrow() else {
                    return Err(Error::from_hresult(E_FAIL));
                };
                if c.items.is_empty() {
                    return Err(Error::from_hresult(E_FAIL));
                }
                let Some(sel) = c.selected.filter(|&s| s < c.items.len()) else {
                    return Err(Error::from_hresult(E_FAIL));
                };
                Ok(if c.columns == 0 { 0 } else { (sel / 9) as u32 })
            },
            || self.clear_cache(),
        )
    }
}

/// Outcome of presenting a candidate window to `ITfUIElementMgr`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Decision {
    /// Draw the DLL's own D2D layered popup window (`bshow == TRUE`, no `ITfUIElementMgr`, or fallback on failure).
    DrawD2D,
    /// Host owns candidate rendering (`bshow == FALSE`); hide D2D popup while keeping UIElement active.
    HostDraws,
    /// A nested call replaced or ended the element while the host was running; its result stands.
    Stale,
}

struct Active {
    mgr: ITfUIElementMgr,
    elem: ComObject<CandUIElement>,
    elem_id: u32,
    host_hides_d2d: bool,
}

struct HideLater {
    /// Monotonic generation bumped on every `show` / `BeginUIElement` / `hide_now` / `destroy`.
    generation: u64,
    /// Active HWND-independent `SetTimer(None, ...)` ID, the generation it was scheduled for, and D2D hide hook.
    pending: Option<(usize, u64, fn())>,
}

thread_local! {
    static ACTIVE: RefCell<Option<Active>> = const { RefCell::new(None) };
    static HIDE_LATER: RefCell<HideLater> = const { RefCell::new(HideLater { generation: 0, pending: None }) };
}

/// Bumps the monotonic `hide_later` generation and cancels any pending `SetTimer(None, ...)`.
pub fn bump_hide_gen_and_cancel() {
    let old_timer = HIDE_LATER
        .try_with(|cell| {
            cell.try_borrow_mut().ok().and_then(|mut h| {
                h.generation = h.generation.wrapping_add(1);
                h.pending.take().map(|(id, _, _)| id)
            })
        })
        .ok()
        .flatten();
    if let Some(id) = old_timer {
        // SAFETY: a thread timer set by this thread.
        unsafe {
            let _ = KillTimer(None, id);
        }
    }
}

fn hide_generation() -> u64 {
    HIDE_LATER.try_with(|cell| cell.try_borrow().map_or(0, |h| h.generation)).unwrap_or(0)
}

/// Schedules an HWND-independent UI thread timer (`SetTimer(None, ...)`) bound to the current generation
/// so `OnCompositionTerminated` and `PollSession::give_up` always call `EndUIElement` (and `d2d_hide`)
/// once outside the edit session, even when `bshow == FALSE` and no D2D `HWND` exists.
pub fn schedule_hide_later(d2d_hide: fn()) {
    let _ = HIDE_LATER.try_with(|cell| {
        let Ok(mut h) = cell.try_borrow_mut() else { return };
        let existing = h.pending.map_or(0, |(id, _, _)| id);
        let generation = h.generation;
        // SAFETY: HWND-independent thread timer (`SetTimer(None, ...)`); procedure is wrapped in `guard::run`.
        let id = unsafe { SetTimer(None, existing, USER_TIMER_MINIMUM, Some(hide_later_timer_proc)) };
        if id != 0 {
            crate::com::timers::mark_touched();
            h.pending = Some((id, generation, d2d_hide));
        }
    });
}

unsafe extern "system" fn hide_later_timer_proc(_hwnd: HWND, _msg: u32, id: usize, _time: u32) {
    guard::run(
        (),
        || {
            // SAFETY: timer of this thread.
            unsafe {
                let _ = KillTimer(None, id);
            }
            let due_cb = HIDE_LATER
                .try_with(|cell| {
                    cell.try_borrow_mut().ok().and_then(|mut h| match h.pending {
                        Some((tid, scheduled_gen, cb)) if tid == id => {
                            h.pending = None;
                            (scheduled_gen == h.generation).then_some(cb)
                        }
                        _ => None,
                    })
                })
                .ok()
                .flatten();
            if let Some(d2d_hide) = due_cb {
                end_active();
                d2d_hide();
            }
        },
        || {
            clear_cache_now();
        },
    );
}

/// Whether an active UIElement currently exists on this thread and awaits `EndUIElement`.
pub fn has_active() -> bool {
    ACTIVE.try_with(|cell| cell.try_borrow().ok().is_some_and(|g| g.is_some())).unwrap_or(false)
}

/// Synchronously zeroes and clears the active UIElement's candidate cache without calling `EndUIElement`
/// (safe to invoke inside an edit session such as `OnCompositionTerminated` or `PollSession::give_up`, W8-04).
pub fn clear_cache_now() {
    let _ = ACTIVE.try_with(|cell| {
        if let Ok(g) = cell.try_borrow()
            && let Some(active) = g.as_ref()
        {
            active.elem.clear_cache();
        }
    });
}

/// Ends the active UIElement (if any) strictly outside any `RefCell` borrow: zeroes its cache first,
/// removes it from `ACTIVE`, and invokes `ITfUIElementMgr::EndUIElement` exactly once.
pub fn end_active() {
    bump_hide_gen_and_cancel();
    let taken = ACTIVE.try_with(|cell| cell.try_borrow_mut().ok().and_then(|mut g| g.take())).ok().flatten();
    if let Some(active) = taken {
        active.elem.clear_cache();
        // SAFETY: `ACTIVE` borrow is already dropped; `elem_id` was validated != `TF_INVALID_UIELEMENTID`.
        unsafe {
            let _ = active.mgr.EndUIElement(active.elem_id);
        }
    }
}

/// Begins or updates the thread's `ITfCandidateListUIElement` strictly outside an edit session and
/// with ZERO `RefCell` borrows held across COM calls (W8-04, W8-07).
pub fn update_or_begin(
    mgr: Option<&ITfUIElementMgr>,
    items: &[Vec<u16>],
    selected: usize,
    columns: u8,
    doc_mgr: Option<ITfDocumentMgr>,
) -> Decision {
    bump_hide_gen_and_cancel();
    let Some(mgr) = mgr else {
        end_active();
        return Decision::DrawD2D;
    };
    if items.is_empty() || selected >= items.len() {
        end_active();
        return Decision::DrawD2D;
    }

    enum Existing {
        Same { elem: ComObject<CandUIElement>, elem_id: u32, host_hides_d2d: bool },
        Different,
        None,
    }
    let existing = ACTIVE
        .try_with(|cell| match cell.try_borrow() {
            Ok(g) => match g.as_ref() {
                Some(a) if same_com_identity(&a.mgr, mgr) => {
                    Existing::Same { elem: a.elem.clone(), elem_id: a.elem_id, host_hides_d2d: a.host_hides_d2d }
                }
                Some(_) => Existing::Different,
                None => Existing::None,
            },
            Err(_) => Existing::None,
        })
        .unwrap_or(Existing::None);

    match existing {
        Existing::Same { elem, elem_id, host_hides_d2d } => {
            let generation = hide_generation();
            let updated = elem.cache.try_borrow_mut().map(|mut c| c.update(items, selected, columns, doc_mgr)).is_ok();
            if !updated {
                end_active();
                return Decision::DrawD2D;
            }
            // SAFETY: zero `RefCell` borrows held; `elem_id` is a valid active UIElement ID.
            let ok = unsafe { mgr.UpdateUIElement(elem_id) }.is_ok();
            if hide_generation() != generation {
                return Decision::Stale;
            }
            if !ok {
                end_active();
                return Decision::DrawD2D;
            }
            return if host_hides_d2d { Decision::HostDraws } else { Decision::DrawD2D };
        }
        Existing::Different => {
            end_active();
        }
        Existing::None => {}
    }

    let elem = CandUIElement::new_with(items, selected, columns, doc_mgr);
    let cand_iface: ITfCandidateListUIElement = elem.to_interface();
    let iface: ITfUIElement = cand_iface.into();
    let generation = hide_generation();
    let mut bshow = TRUE;
    let mut elem_id = TF_INVALID_UIELEMENTID;
    // SAFETY: ZERO `RefCell` borrows held (`ACTIVE` and `elem.cache` are both unborrowed).
    let res = unsafe { mgr.BeginUIElement(&iface, &mut bshow, &mut elem_id) };
    let begun = res.is_ok() && elem_id != TF_INVALID_UIELEMENTID;
    let stale = hide_generation() != generation;
    if stale || !begun {
        elem.clear_cache();
        if begun {
            // SAFETY: zero `RefCell` borrows held; `elem_id` was just handed out by this manager.
            unsafe {
                let _ = mgr.EndUIElement(elem_id);
            }
        }
        return if stale { Decision::Stale } else { Decision::DrawD2D };
    }
    let host_hides_d2d = !bshow.as_bool();
    if let Ok(mut c) = elem.cache.try_borrow_mut() {
        c.shown = !host_hides_d2d;
    }
    crate::com::timers::mark_touched();
    let _ = ACTIVE.try_with(|cell| {
        if let Ok(mut g) = cell.try_borrow_mut() {
            *g = Some(Active { mgr: mgr.clone(), elem, elem_id, host_hides_d2d });
        }
    });
    if !host_hides_d2d {
        return Decision::DrawD2D;
    }
    // SAFETY: zero `RefCell` borrows held; `elem_id` is a valid active UIElement ID.
    let ok = unsafe { mgr.UpdateUIElement(elem_id) }.is_ok();
    if hide_generation() != generation {
        return Decision::Stale;
    }
    if !ok {
        end_active();
        return Decision::DrawD2D;
    }
    Decision::HostDraws
}

/// For tests: clones the currently active `ITfCandidateListUIElement` COM reference (if any).
#[cfg(test)]
pub(crate) fn active_element_for_test() -> Option<ITfCandidateListUIElement> {
    ACTIVE
        .try_with(|cell| cell.try_borrow().ok().and_then(|g| g.as_ref().map(|a| a.elem.to_interface())))
        .ok()
        .flatten()
}
