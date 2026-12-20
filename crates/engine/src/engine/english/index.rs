use crate::engine::Engine;
use crate::english_auto::AutoTable;
use std::collections::HashMap;
use std::sync::Arc;

/// docs/spec/prediction.md §3.5: the English words the completions of an open run come from, sorted by the word, in one arena. A `String`
/// per word cost about 56 bytes a word, and building it through a map of cloned words left more behind: with the 200,000-word table the
/// footprint after typing English grew 21.9 MiB (ENGLISH-LEX-200K §3.6, AWS EC2 mac2); here an entry is 16 bytes and the words are not cloned.
pub(crate) struct EnIndex {
    pub(in crate::engine) arena: String,
    /// (offset in `arena`, length, whether the word has an `E` row, its count): no `E` row = only in the lists of official writings.
    pub(in crate::engine) items: Vec<(u32, u16, bool, u64)>,
}

impl EnIndex {
    /// The words of the lists of official writings (no count) and the `E` rows of `table` that start with a letter (their count; a word in
    /// both takes the count), less every word the table marks `nopredict`.
    pub(crate) fn build<'a>(writings: impl Iterator<Item = &'a str>, table: Option<&'a AutoTable>) -> EnIndex {
        let mut v: Vec<(&str, Option<u64>)> = writings.map(|w| (w, None)).collect();
        let mut marked: Vec<&str> = Vec::new();
        if let Some(t) = table {
            v.extend(t.words().filter(|(w, _)| w.as_bytes()[0].is_ascii_alphabetic()).map(|(w, n)| (w, Some(n))));
            // A word marked `nopredict` is no completion, from any of the three sources (it is still typed and decided as before).
            marked.extend(t.no_predict_words());
        }
        marked.sort_unstable();
        // By the word, and within one word the count first, so that `dedup` keeps it.
        v.sort_unstable_by(|a, b| a.0.cmp(b.0).then(b.1.cmp(&a.1)));
        v.dedup_by(|b, a| a.0 == b.0);
        v.retain(|(w, _)| marked.binary_search(w).is_err());
        let mut arena = String::with_capacity(v.iter().map(|(w, _)| w.len()).sum());
        let mut items = Vec::with_capacity(v.len());
        for (w, n) in v {
            let off = u32::try_from(arena.len()).expect("the English completion words fit in 4 GiB");
            let len = u16::try_from(w.len()).expect("an English word is shorter than 64 KiB");
            arena.push_str(w);
            items.push((off, len, n.is_some(), n.unwrap_or(0)));
        }
        EnIndex { arena, items }
    }

    pub(in crate::engine) fn get(&self, i: usize) -> (&str, Option<u64>) {
        let (off, len, has, n) = self.items[i];
        (&self.arena[off as usize..off as usize + len as usize], has.then_some(n))
    }

    /// The words that start with `lower` and are longer than it, in the order of the words, with their counts.
    pub(crate) fn completions<'s>(&'s self, lower: &'s str) -> impl Iterator<Item = (&'s str, Option<u64>)> + 's {
        let from = self
            .items
            .partition_point(|&(off, len, ..)| &self.arena[off as usize..off as usize + len as usize] < lower);
        (from..self.items.len())
            .map(|i| self.get(i))
            .take_while(move |(w, _)| w.starts_with(lower))
            .filter(move |(w, _)| w.len() > lower.len())
    }
}

/// docs/spec/english-mixed.md §4.4: the table of official writings, lower case -> the line. Two files, both compiled in: products,
/// brands and abbreviations (`data/english-extra.txt`) and the English writings of the names layer
/// (`data/lexicon/names-english.txt`, docs/spec/lexicon-and-packs.md §3). A lower case in both is an error like one twice in a file.
pub(in crate::engine) fn english_table() -> &'static HashMap<String, &'static str> {
    static TABLE: std::sync::OnceLock<HashMap<String, &'static str>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        english_table_of(&ENGLISH_FILES).expect("data/english-extra.txt and data/lexicon/names-english.txt")
    })
}
pub(in crate::engine) const ENGLISH_FILES: [&str; 2] = [
    include_str!("../../../../../data/english-extra.txt"),
    include_str!("../../../../../data/lexicon/names-english.txt"),
];

/// The table's rules: a line is `[A-Za-z]{3,32}` with an upper case letter (an all lower case line would change nothing), `#` lines and
/// blank lines are skipped, and no two lines share a lower case.
pub(in crate::engine) fn english_table_of(texts: &[&'static str]) -> Result<HashMap<String, &'static str>, String> {
    let mut table = HashMap::new();
    for line in texts.iter().flat_map(|t| t.lines()).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let ok = (3..=32).contains(&line.len())
            && line.bytes().all(|b| b.is_ascii_alphabetic())
            && line.bytes().any(|b| b.is_ascii_uppercase());
        if !ok || table.insert(line.to_ascii_lowercase(), line).is_some() {
            return Err(format!("bad or repeated line: {line}"));
        }
    }
    Ok(table)
}

/// BopoMola Mini: keep the exact casing the user typed without auto-recasing from the official writings table.
pub fn english_writing(typed: &str) -> String {
    typed.to_string()
}

impl Engine {
    /// docs/spec/prediction.md §3.5: the English words completions come from (see the field).
    pub(in crate::engine) fn english_index(&mut self) -> Arc<EnIndex> {
        if let Some(i) = &self.en_index {
            return i.clone();
        }
        let i = Arc::new(EnIndex::build(english_table().keys().map(String::as_str), self.auto_table.as_deref()));
        self.en_index = Some(i.clone());
        i
    }
}
