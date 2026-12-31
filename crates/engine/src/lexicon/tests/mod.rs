mod fullmap;
mod oracle;
mod overlay;
mod parsing;

use crate::lexicon::{Lexicon, NoLearning, decode};
use std::path::PathBuf;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("shanjie-lexicon-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_dir_all(&self.0) {
            if std::thread::panicking() {
                eprintln!("could not remove test directory: {err}");
            } else {
                panic!("could not remove test directory: {err}");
            }
        }
    }
}

fn lex(s: &str) -> Lexicon {
    Lexicon::parse(s).unwrap()
}

fn v(s: &[&str]) -> Vec<String> {
    s.iter().map(|x| x.to_string()).collect()
}

fn top(l: &Lexicon, syls: &[&str]) -> Vec<String> {
    decode(l, &v(syls), &mut NoLearning).unwrap().iter().map(|(_, w)| w.concat()).collect()
}

fn data_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
}

/// Every field of two lexicons, the scores bit for bit.
fn assert_same_lexicon(a: &Lexicon, b: &Lexicon, what: &str) {
    assert_eq!(a.max_len, b.max_len, "{what}: max_len");
    assert_eq!(*a.manual, *b.manual, "{what}: manual set");
    assert!(a.layer.is_none() && b.layer.is_none(), "{what}: no layer");
    let (a, b) = (&a.core.to_parts(), &b.core.to_parts());
    assert_eq!(a.syl_ids, b.syl_ids, "{what}: syl_ids");
    assert_eq!(a.syl_names, b.syl_names, "{what}: syl_names");
    assert_eq!(a.key_pool, b.key_pool, "{what}: key_pool");
    assert_eq!(a.readings.len(), b.readings.len(), "{what}: reading count");
    for (i, (x, y)) in a.readings.iter().zip(&b.readings).enumerate() {
        assert_eq!((x.key_off, x.key_len, x.start), (y.key_off, y.key_len, y.start), "{what}: reading {i}");
    }
    assert_eq!(a.ents.len(), b.ents.len(), "{what}: entry count");
    for (i, (x, y)) in a.ents.iter().zip(&b.ents).enumerate() {
        assert_eq!((x.off, x.len, x.score.to_bits()), (y.off, y.len, y.score.to_bits()), "{what}: entry {i}");
    }
    assert_eq!(a.words, b.words, "{what}: words");
    assert_eq!(a.by_word, b.by_word, "{what}: by_word");
    assert_eq!(a.colloq.len(), b.colloq.len(), "{what}: colloquial reading count");
    for (i, (x, y)) in a.colloq.iter().zip(&b.colloq).enumerate() {
        assert_eq!((x.key_off, x.key_len, x.start), (y.key_off, y.key_len, y.start), "{what}: colloquial reading {i}");
    }
    assert_eq!(a.colloq_syls, b.colloq_syls, "{what}: colloquial syllables");
    assert_eq!(a.main_ents, b.main_ents, "{what}: main_ents");
    assert_eq!(a.overlay_bits, b.overlay_bits, "{what}: overlay_bits");
    assert_eq!(a.overlay_extra, b.overlay_extra, "{what}: overlay_extra");
    assert_eq!(a.variants, b.variants, "{what}: variant rows");
}
