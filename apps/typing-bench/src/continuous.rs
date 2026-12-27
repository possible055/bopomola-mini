use bopomola_engine::engine::{Key, KeyKind, Layout};
use bopomola_engine::flypy::{ShuangpinScheme, pinyin_table::CANONICAL_SYLLABLES, strip_tone};

#[derive(Clone, Copy)]
pub enum Edit {
    Article,
    Field,
    Next,
    Line,
    Paste(&'static str),
    Left(usize),
    End,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Commit {
    First,
    Partial,
    ManualAt(usize),
}

#[derive(Clone)]
pub struct Segment {
    pub edit: Edit,
    pub commit: Commit,
    pub traditional: &'static str,
    pub simplified: &'static str,
    pub regional: &'static str,
    pub keys: Vec<Key>,
}

pub fn segments(layout: Layout) -> Result<Vec<Segment>, &'static str> {
    let scheme = ShuangpinScheme::builtin_microsoft();
    let mut rows = Vec::new();
    for line in include_str!("../fixtures/mini.txt").lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<_> = line.split('|').collect();
        let [edit, unit, traditional, simplified, regional, readings] = fields[..] else {
            return Err("invalid continuous fixture");
        };
        let edit = match edit {
            "article" => Edit::Article,
            "field" => Edit::Field,
            "next" => Edit::Next,
            "line" => Edit::Line,
            "end" => Edit::End,
            _ if let Some(s) = edit.strip_prefix("paste:") => Edit::Paste(s),
            _ if let Some(n) = edit.strip_prefix("left:") => {
                Edit::Left(n.parse().ok().filter(|&n| n > 0).ok_or("bad caret offset")?)
            }
            _ => return Err("unrecognized edit"),
        };
        let zhuyin = matches!(layout, Layout::Standard | Layout::Eten);
        if unit == "partial" && !zhuyin {
            continue;
        }
        if traditional.chars().count() != readings.split_whitespace().count() || simplified.is_empty() {
            return Err("invalid reading count or answer");
        }
        let mut row = Segment {
            edit,
            commit: if unit == "partial" { Commit::Partial } else { Commit::First },
            traditional,
            simplified,
            regional: if regional == "=" { simplified } else { regional },
            keys: input_keys(layout, readings, &scheme)?,
        };
        if unit == "manual" {
            // Probe the second item separately, then commit the first choice from the same context.
            let mut probe = row.clone();
            if zhuyin {
                probe.keys.push(Key::new(KeyKind::Down));
            }
            probe.commit = Commit::ManualAt(probe.keys.len());
            probe.keys.push(Key::ch('2', 0));
            if zhuyin {
                probe.keys.push(Key::new(KeyKind::Enter));
            }
            rows.push(probe);
            row.edit = Edit::Next;
        }
        row.keys.push(Key::new(if zhuyin { KeyKind::Enter } else { KeyKind::Space }));
        rows.push(row);
    }
    if !matches!(rows.first().map(|row| row.edit), Some(Edit::Article)) {
        return Err("continuous fixture must start in an empty field");
    }
    Ok(rows)
}

pub fn input_keys(layout: Layout, readings: &str, scheme: &ShuangpinScheme) -> Result<Vec<Key>, &'static str> {
    let mut keys = Vec::new();
    for syl in readings.split_whitespace() {
        let body = strip_tone(syl);
        match layout {
            Layout::Standard | Layout::Eten => {
                for ch in body.chars() {
                    keys.push(Key::ch(layout.key_of_symbol(ch).ok_or("invalid phonetic symbol")?, 0));
                }
                let tone = match syl[body.len()..].chars().next() {
                    Some(ch) => Key::ch(layout.key_of_tone(ch).ok_or("invalid tone")?, 0),
                    None => Key::new(KeyKind::Space),
                };
                keys.push(tone);
            }
            Layout::Pinyin => {
                let syl = CANONICAL_SYLLABLES.iter().find(|s| s.bodies.contains(&body)).ok_or("no pinyin spelling")?;
                keys.extend(syl.pinyin.chars().map(|ch| Key::ch(ch, 0)));
            }
            Layout::Flypy => {
                let ((a, b), _) = scheme.iter_pairs().find(|(_, bodies)| bodies.contains(&body)).ok_or("no pair")?;
                keys.extend([Key::ch(a, 0), Key::ch(b, 0)]);
            }
        }
    }
    Ok(keys)
}
