/// Owned set of strings backed by one contiguous UTF-8 arena and 8 open-addressed shards,
/// keeping every shard allocation far below macOS's 2 MiB `Malloc Large` threshold with zero per-word heap allocs.
pub(crate) struct ShardedWords {
    arena: String,
    spans: Vec<(u32, u32)>,
    shards: [Vec<u32>; 8],
    shard_lens: [usize; 8],
}

impl ShardedWords {
    pub(crate) fn new() -> ShardedWords {
        ShardedWords {
            arena: String::new(),
            spans: Vec::new(),
            shards: std::array::from_fn(|_| Vec::new()),
            shard_lens: [0; 8],
        }
    }

    #[inline]
    fn hash_str(w: &str) -> u64 {
        w.bytes().fold(0xcbf2_9ce4_8422_2325u64, |a, b| (a ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3))
    }

    #[inline]
    fn span_str(&self, slot_val: u32) -> &str {
        let (off, len) = self.spans[(slot_val - 1) as usize];
        &self.arena[off as usize..off as usize + len as usize]
    }

    fn grow_shard(&mut self, si: usize) {
        let new_cap = if self.shards[si].is_empty() { 16 } else { self.shards[si].len() * 2 };
        let mask = new_cap - 1;
        let mut table = vec![0u32; new_cap];
        for &slot_val in &self.shards[si] {
            if slot_val == 0 {
                continue;
            }
            let (off, len) = self.spans[(slot_val - 1) as usize];
            let h = Self::hash_str(&self.arena[off as usize..off as usize + len as usize]);
            let mut b = ((h >> 3) as usize) & mask;
            while table[b] != 0 {
                b = (b + 1) & mask;
            }
            table[b] = slot_val;
        }
        self.shards[si] = table;
    }

    pub(crate) fn insert(&mut self, w: &str) -> bool {
        let h = Self::hash_str(w);
        let si = (h as usize) & 7;
        if !self.shards[si].is_empty() {
            let mask = self.shards[si].len() - 1;
            let mut b = ((h >> 3) as usize) & mask;
            loop {
                let slot_val = self.shards[si][b];
                if slot_val == 0 {
                    break;
                }
                if self.span_str(slot_val) == w {
                    return false;
                }
                b = (b + 1) & mask;
            }
        }
        if (self.shard_lens[si] + 1) * 10 >= self.shards[si].len() * 7 {
            self.grow_shard(si);
        }
        let off = u32::try_from(self.arena.len()).expect("ShardedWords arena overflow");
        let len = u32::try_from(w.len()).expect("ShardedWords word length overflow");
        self.arena.push_str(w);
        self.spans.push((off, len));
        let slot_val = u32::try_from(self.spans.len()).expect("ShardedWords count overflow");
        let mask = self.shards[si].len() - 1;
        let mut b = ((h >> 3) as usize) & mask;
        while self.shards[si][b] != 0 {
            b = (b + 1) & mask;
        }
        self.shards[si][b] = slot_val;
        self.shard_lens[si] += 1;
        true
    }

    #[inline]
    pub(crate) fn contains(&self, w: &str) -> bool {
        let h = Self::hash_str(w);
        let si = (h as usize) & 7;
        let table = &self.shards[si];
        if table.is_empty() {
            return false;
        }
        let mask = table.len() - 1;
        let mut b = ((h >> 3) as usize) & mask;
        loop {
            let slot_val = table[b];
            if slot_val == 0 {
                return false;
            }
            if self.span_str(slot_val) == w {
                return true;
            }
            b = (b + 1) & mask;
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.spans.len()
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &str> + Clone + '_ {
        self.spans.iter().map(|&(off, len)| &self.arena[off as usize..off as usize + len as usize])
    }
}
