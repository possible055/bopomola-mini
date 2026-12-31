// Adapted from Nanako0129/BopoMola v1.4.0 core/src/lib.rs (Apache-2.0) for Mini's lexicon storage and pack builder.
use super::layer::{Layer, bit, key_hash};
use super::{
    Ent, KeyIds, Reading, Tab, WordBuf, key_at, key_at_cached, le32, le64, read_word_buf_from_block_file, search_range,
};
use crate::{block_cache, lexbin, packimg, predidx};

#[derive(Default)]
pub(super) struct LayerTables {
    pub(super) key_pool: Vec<[u8; 4]>,
    pub(super) readings: Vec<Reading>,
    pub(super) ents: Vec<Ent>,
    pub(super) src: Vec<u32>,
    pub(super) words: String,
    pub(super) by_word: Vec<u32>,
    pub(super) flags: Vec<u8>,
}

pub(super) enum LayerBig {
    Built(LayerTables),
    Image(packimg::LayerImage),
}

#[derive(Clone, Copy)]
enum BigRef<'a> {
    Built(&'a LayerTables),
    Bytes(&'a packimg::LayerImage, &'a [u8]),
    File(&'a packimg::LayerImage, &'a block_cache::BlockFile),
}

#[derive(Clone, Copy)]
pub(super) struct LayerView<'a> {
    pub(super) l: &'a Layer,
    big: BigRef<'a>,
}

impl Layer {
    #[inline]
    pub(super) fn view(&self) -> LayerView<'_> {
        self.view_with(None)
    }
    #[inline]
    pub(super) fn view_with<'a>(&'a self, map: Option<&'a [u8]>) -> LayerView<'a> {
        let big = match &self.big {
            LayerBig::Built(t) => BigRef::Built(t),
            LayerBig::Image(m) => match (map.or_else(|| m.pack.image.mapped_bytes()), &*m.pack.image) {
                (Some(b), _) => BigRef::Bytes(m, b),
                (None, predidx::Image::Owned(b)) => BigRef::Bytes(m, b),
                (None, predidx::Image::Cached(file)) => BigRef::File(m, file),
            },
        };
        LayerView { l: self, big }
    }
}

#[inline]
fn elem<const N: usize>(b: &[u8], t: Tab, i: usize) -> [u8; N] {
    assert!(i < t.n, "a table index out of bounds");
    let at = t.off + i * N;
    b[at..at + N].try_into().expect("N bytes")
}
#[inline]
fn elem_cached<const N: usize>(bf: &block_cache::BlockFile, t: Tab, i: usize) -> [u8; N] {
    assert!(i < t.n, "{}", block_cache::IO_PANIC_MSG);
    bf.read_array::<N>(t.off + i * N)
}

impl<'a> LayerView<'a> {
    #[inline]
    pub(super) fn n_ents(self) -> usize {
        match self.big {
            BigRef::Built(t) => t.ents.len(),
            BigRef::Bytes(m, _) | BigRef::File(m, _) => m.tabs.ents.n,
        }
    }
    #[inline]
    pub(super) fn n_readings(self) -> usize {
        match self.big {
            BigRef::Built(t) => t.readings.len(),
            BigRef::Bytes(m, _) | BigRef::File(m, _) => m.tabs.readings.n,
        }
    }
    #[inline]
    pub(super) fn n_words(self) -> usize {
        match self.big {
            BigRef::Built(t) => t.by_word.len(),
            BigRef::Bytes(m, _) | BigRef::File(m, _) => m.tabs.by_word.n,
        }
    }
    #[inline]
    pub(super) fn ent(self, q: usize) -> Ent {
        let b: [u8; 16] = match self.big {
            BigRef::Built(t) => return t.ents[q],
            BigRef::Bytes(m, b) => elem(b, m.tabs.ents, q),
            BigRef::File(m, f) => elem_cached(f, m.tabs.ents, q),
        };
        Ent { off: le32(&b, 0), len: le32(&b, 4), score: f64::from_bits(le64(&b, 8)) }
    }
    #[inline]
    pub(super) fn src(self, q: usize) -> u32 {
        match self.big {
            BigRef::Built(t) => t.src[q],
            BigRef::Bytes(m, b) => u32::from_le_bytes(elem(b, m.tabs.src, q)),
            BigRef::File(m, f) => u32::from_le_bytes(elem_cached(f, m.tabs.src, q)),
        }
    }
    #[inline]
    pub(super) fn flags(self, q: usize) -> u8 {
        match self.big {
            BigRef::Built(t) => t.flags[q],
            BigRef::Bytes(m, b) => elem::<1>(b, m.tabs.flags, q)[0],
            BigRef::File(m, f) => elem_cached::<1>(f, m.tabs.flags, q)[0],
        }
    }
    #[inline]
    pub(super) fn by_word(self, j: usize) -> u32 {
        match self.big {
            BigRef::Built(t) => t.by_word[j],
            BigRef::Bytes(m, b) => u32::from_le_bytes(elem(b, m.tabs.by_word, j)),
            BigRef::File(m, f) => u32::from_le_bytes(elem_cached(f, m.tabs.by_word, j)),
        }
    }
    #[inline]
    pub(super) fn str_at(self, off: u32, len: u32) -> WordBuf<'a> {
        let range = off as usize..off as usize + len as usize;
        match self.big {
            BigRef::Built(t) => WordBuf::Borrowed(&t.words[range]),
            BigRef::Bytes(m, b) => {
                assert!(range.end <= m.tabs.words.n, "a string past the layer's pool");
                let at = m.tabs.words.off;
                WordBuf::Borrowed(
                    std::str::from_utf8(&b[at + range.start..at + range.end])
                        .unwrap_or_else(|_| panic!("{}", block_cache::IO_PANIC_MSG)),
                )
            }
            BigRef::File(m, f) => {
                read_word_buf_from_block_file(f, m.tabs.words.off, m.tabs.words.n, off, len, lexbin::MAX_WORD_BYTES)
            }
        }
    }
    pub(super) fn row_pool(self) -> &'a str {
        match self.big {
            BigRef::Built(t) => &t.words,
            BigRef::Bytes(m, bytes) => {
                let t = m.tabs.words;
                std::str::from_utf8(&bytes[t.off..t.off + t.n])
                    .unwrap_or_else(|_| panic!("{}", block_cache::IO_PANIC_MSG))
            }
            BigRef::File(m, file) => m.row_words.get_or_init(|| {
                let t = m.tabs.words;
                let mut buf = vec![0; t.n];
                file.read_direct_exact_at(t.off, &mut buf);
                String::from_utf8(buf).unwrap_or_else(|_| panic!("{}", block_cache::IO_PANIC_MSG)).into_boxed_str()
            }),
        }
    }
    #[inline]
    pub(super) fn reading(self, i: usize) -> Reading {
        let b: [u8; 12] = match self.big {
            BigRef::Built(t) => return t.readings[i],
            BigRef::Bytes(m, b) => elem(b, m.tabs.readings, i),
            BigRef::File(m, f) => elem_cached(f, m.tabs.readings, i),
        };
        Reading { key_off: le32(&b, 0), key_len: le32(&b, 4), start: le32(&b, 8) }
    }
    #[inline]
    pub(super) fn key(self, i: usize) -> KeyIds<'a> {
        let x = self.reading(i);
        match self.big {
            BigRef::Built(t) => KeyIds::Slice(&t.key_pool[x.key_off as usize..(x.key_off + x.key_len) as usize]),
            BigRef::Bytes(m, b) => key_at(b, m.tabs.key_pool, &x),
            BigRef::File(m, f) => key_at_cached(f, m.tabs.key_pool, &x),
        }
    }
    #[inline]
    pub(super) fn start(self, i: usize) -> usize {
        self.reading(i).start as usize
    }
    #[inline]
    pub(super) fn own_range(self, i: usize) -> std::ops::Range<usize> {
        self.start(i)..if i + 1 < self.n_readings() { self.start(i + 1) } else { self.n_ents() }
    }
    #[inline]
    pub(super) fn over_range(self, r: usize) -> Option<std::ops::Range<usize>> {
        bit(&self.l.over_bits, r).then(|| {
            let (_, s, k) =
                self.l.over[self.l.over.binary_search_by_key(&(r as u32), |o| o.0).expect("a replaced reading")];
            s as usize..(s + k) as usize
        })
    }
    pub(super) fn find(self, ids: &[u32]) -> Option<usize> {
        if !bit(&self.l.filter, key_hash(ids)) {
            return None;
        }
        // On an image the first syllable narrows the search to a few readings.
        let range = match self.big {
            BigRef::Built(_) => 0..self.n_readings(),
            BigRef::Bytes(m, _) | BigRef::File(m, _) => m.starting_with(*ids.first()?)?,
        };
        search_range(range.start, range.end, |i| self.key(i).cmp_ids(ids)).ok()
    }
    pub(super) fn word_place<'w>(self, w: &str, word: impl Fn(usize) -> WordBuf<'w>) -> Option<usize> {
        let range = match self.big {
            BigRef::Built(_) => 0..self.n_words(),
            BigRef::Bytes(m, _) | BigRef::File(m, _) => m.places_of(w)?,
        };
        search_range(range.start, range.end, |j| word(self.by_word(j) as usize).as_str().cmp(w)).ok()
    }
}
