use crate::user_words::{self, reading};
use crate::{SettingsWindow, UserWordCheck, UserWordRow, show_status};
use slint::{ComponentHandle, ModelRc, SharedString, Timer, VecModel};
use std::rc::Rc;

const LAYOUT_ETEN: i32 = 1;

/// Reads the file again and shows the words that match the search, newest first.
pub(crate) fn refresh(win: &SettingsWindow) {
    let loaded = user_words::load();
    let filter = win.get_user_words_filter();
    let filter = filter.trim();
    let entries = loaded.words.entries();
    let rows: Vec<UserWordRow> = entries
        .iter()
        .rev()
        .map(|e| (e.word.as_str(), e.reading.join(" ")))
        .filter(|(word, reading)| word.contains(filter) || reading.contains(filter))
        .map(|(word, reading)| UserWordRow { word: word.into(), reading: reading.into() })
        .collect();
    win.set_user_words_total(entries.len() as i32);
    win.set_user_words(ModelRc::new(VecModel::from(rows)));
    win.set_user_words_can_clear(match loaded.problem {
        Some(problem) => problem.can_clear(),
        None => !entries.is_empty(),
    });
    win.set_user_words_problem(loaded.problem.map(|p| p.message()).unwrap_or_default().into());
}

pub(crate) fn connect(win: &SettingsWindow, timer: &Rc<Timer>) {
    let weak = win.as_weak();
    win.on_refresh_user_words(move || {
        if let Some(w) = weak.upgrade() {
            refresh(&w);
        }
    });

    let weak = win.as_weak();
    win.on_type_user_word_key(move |text, key| {
        let eten = weak.upgrade().is_some_and(|w| w.get_layout_idx() == LAYOUT_ETEN);
        reading::type_key(&text, &key, eten).into()
    });
    win.on_paste_user_word_reading(|text, pasted| reading::paste(&text, &pasted).into());
    win.on_check_user_word(|word, reading| {
        let (ok, message) = user_words::check(&word, &reading);
        UserWordCheck { ok, message: message.into() }
    });

    let report = {
        let (weak, timer) = (win.as_weak(), Rc::clone(timer));
        Rc::new(move |result: Result<String, String>| {
            if let Some(w) = weak.upgrade() {
                refresh(&w);
            }
            let ok = result.is_ok();
            show_status(&weak, &timer, SharedString::from(result.unwrap_or_else(|e| e)), !ok);
            ok
        })
    };
    let done = Rc::clone(&report);
    win.on_add_user_word(move |word, reading| {
        done(user_words::add(&word, &reading).map(|word| format!("已加入「{word}」。")))
    });
    let done = Rc::clone(&report);
    win.on_remove_user_word(move |word, reading| {
        done(user_words::remove(&word, &reading).map(|()| format!("已刪除「{word}」。")));
    });
    win.on_clear_user_words(move || {
        report(user_words::clear().map(|()| "已清空自訂詞。".to_owned()));
    });
}
