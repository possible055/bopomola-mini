/// Where the `.sjtl` bytes live (`docs/spec/semantic-rerank.md` §2.2, Slice 3B-1 Mode A):
/// - `File(BlockFile)`: open regular file handle read via positioned I/O (`read_direct_exact_at`,
///   bypassing `BlockCache` so hot bigram/lexicon/predidx blocks are never evicted; 0 persistent VMA).
/// - `Mem(Vec<u8>)`: in-memory copy constructed by `TinyLm::parse`.
/// - `Map(Mapped)`: speed first (docs/spec/c-abi.md §5.6): the checked read-only mapping `load_mode` keeps for the model's life, read in place
///   (the int8 matrices from the mapping, on Apple restored into per-matrix `PurgeableSlab`s; `TinyLm::slabs`).
pub(in crate::tinylm) enum SjtlBytes {
    File(crate::block_cache::BlockFile),
    Mem(Vec<u8>),
    Map(crate::mmap::Mapped),
}

impl SjtlBytes {
    #[inline]
    pub(in crate::tinylm) fn is_file(&self) -> bool {
        matches!(self, SjtlBytes::File(_))
    }

    /// The whole file when it is kept mapped (speed first); `None` for the streamed and in-memory forms.
    #[inline]
    pub(in crate::tinylm) fn mapped(&self) -> Option<&[u8]> {
        match self {
            SjtlBytes::Map(m) => Some(m),
            SjtlBytes::File(_) | SjtlBytes::Mem(_) => None,
        }
    }

    #[cfg(test)]
    #[inline]
    pub(in crate::tinylm) fn len(&self) -> usize {
        match self {
            SjtlBytes::File(bf) => bf.len(),
            SjtlBytes::Mem(v) => v.len(),
            SjtlBytes::Map(m) => m.len(),
        }
    }

    #[inline]
    pub(in crate::tinylm) fn read_exact_at(&self, off: usize, dst: &mut [u8]) {
        match self {
            SjtlBytes::File(bf) => bf.read_direct_exact_at(off, dst),
            SjtlBytes::Mem(v) => {
                let Some(slice) = off.checked_add(dst.len()).and_then(|end| v.get(off..end)) else {
                    panic!("{}", crate::block_cache::IO_PANIC_MSG);
                };
                dst.copy_from_slice(slice);
            }
            SjtlBytes::Map(m) => {
                let Some(slice) = off.checked_add(dst.len()).and_then(|end| m.get(off..end)) else {
                    panic!("{}", crate::block_cache::IO_PANIC_MSG);
                };
                dst.copy_from_slice(slice);
            }
        }
    }

    #[cfg(test)]
    pub(in crate::tinylm) fn read_vec(&self, off: usize, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        self.read_exact_at(off, &mut out);
        out
    }
}

/// A 2-D weight matrix as the file stores it, `rows` x `cols` row-major.
pub(in crate::tinylm) struct Matrix {
    pub(in crate::tinylm) rows: usize,
    pub(in crate::tinylm) cols: usize,
    pub(in crate::tinylm) w: Weights,
}

pub(in crate::tinylm) enum Weights {
    /// wtype 0 (test and golden files, never shipped): the f32 values, copied out of the file and checked finite.
    F32(Vec<f32>),
    /// wtype 1: the int8 rows stay in the file (`at`, rows * cols bytes into `TinyLm::raw`, read on demand
    /// via positioned I/O into `WeightScratchSlot`); the per-row scales are copied to the heap (never a `&[f32]`
    /// cast of the bytes, which need not be aligned) and were checked so that every int8 value restores finite.
    Q8 { at: usize, scales: Vec<f32> },
}

pub(in crate::tinylm) struct Layer {
    pub(in crate::tinylm) ln1_w: Vec<f32>,
    pub(in crate::tinylm) ln1_b: Vec<f32>,
    pub(in crate::tinylm) qkv_w: Matrix,
    pub(in crate::tinylm) qkv_b: Vec<f32>,
    pub(in crate::tinylm) proj_w: Matrix,
    pub(in crate::tinylm) proj_b: Vec<f32>,
    pub(in crate::tinylm) ln2_w: Vec<f32>,
    pub(in crate::tinylm) ln2_b: Vec<f32>,
    pub(in crate::tinylm) fc1_w: Matrix,
    pub(in crate::tinylm) fc1_b: Vec<f32>,
    pub(in crate::tinylm) fc2_w: Matrix,
    pub(in crate::tinylm) fc2_b: Vec<f32>,
}
