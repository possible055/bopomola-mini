use super::{K, N, Packet};
use crate::block_cache::BlockFile;
use crate::mmap::MapError;
use crate::storage::backing::{AssetMode, MappedBytes, StagedBytes};
use crate::storage::sha256::{Sha256, sha256};
use crate::tinylm::weights::{Matrix, SjtlBytes, Weights};
use crate::tinylm::{BackendFallback, TinyLm, TinyLmError, cancel, trace};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::ops::Range;
use std::os::windows::fs::MetadataExt;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Duration;
use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;

const MAGIC: &[u8; 8] = b"SJTP0001";
const SIZE: usize = size_of::<Packet>();
const _: () = assert!(SIZE == K * N + 4 * N);
const RETRY_MS: [u64; 5] = [2, 5, 10, 20, 40];

fn is_transient_sharing(e: &io::Error) -> bool {
    e.kind() == io::ErrorKind::PermissionDenied || e.raw_os_error() == Some(32)
}

fn retry_sharing<T>(mut op: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    for delay in RETRY_MS {
        match op() {
            Err(e) if is_transient_sharing(&e) => thread::sleep(Duration::from_millis(delay)),
            other => return other,
        }
    }
    op()
}

struct Section {
    source: usize,
    k: usize,
    n: usize,
    first: usize,
    count: usize,
}

impl Section {
    fn range(&self) -> Range<usize> {
        self.first..self.first + self.count
    }

    fn values<'a>(&self, bytes: &'a [u8]) -> &'a [u8] {
        &bytes[self.source..self.source + self.k * self.n]
    }

    fn visit(
        &self,
        bytes: &[u8],
        transpose: bool,
        mut visit: impl FnMut(&[u8; SIZE]) -> io::Result<()>,
    ) -> io::Result<()> {
        let raw = self.values(bytes);
        for p in (0..self.k).step_by(K) {
            for j in (0..self.n).step_by(N) {
                let mut packet = [0; SIZE];
                let mut corr = [0i32; N];
                for l in 0..K / 4 {
                    let r = p + l * 4;
                    for (col, correction) in corr.iter_mut().enumerate() {
                        let v = if transpose {
                            if j + col < self.n {
                                let start = (j + col) * self.k + r;
                                raw[start..start + 4].try_into().unwrap()
                            } else {
                                [0; 4]
                            }
                        } else {
                            std::array::from_fn(|h| raw[(r + h) * self.n + j + col])
                        };
                        let offset = (l * N + col) * 4;
                        packet[offset..offset + 4].copy_from_slice(&v);
                        *correction -= 128 * v.iter().map(|&b| b as i8 as i32).sum::<i32>();
                    }
                }
                for (dst, c) in packet[K * N..].chunks_exact_mut(4).zip(corr) {
                    dst.copy_from_slice(&c.to_le_bytes());
                }
                visit(&packet)?;
            }
        }
        Ok(())
    }
}

struct Layout {
    mode: AssetMode,
    header: Vec<u8>,
    sections: Vec<Section>,
    size: usize,
}

impl Layout {
    fn new(model: &TinyLm) -> Option<Self> {
        if model.d != 512 || model.file_sha256().len() != 64 {
            return None;
        }
        let mut header = MAGIC.to_vec();
        header.extend_from_slice(model.file_sha256().as_bytes());
        let mut sections = Vec::new();
        let mut first = 0;
        let matrices = model.layers.iter().flat_map(|l| [&l.qkv_w, &l.proj_w, &l.fc1_w, &l.fc2_w]);
        for matrix in std::iter::once(&model.emb).chain(matrices) {
            let Matrix { rows, cols, w: Weights::Q8 { at, .. } } = matrix else { return None };
            let (k, n) = if sections.is_empty() { (*cols, *rows) } else { (*rows, *cols) };
            let count = k / K * n.div_ceil(N);
            for value in [k, n, first, count] {
                header.extend_from_slice(&(value as u32).to_le_bytes());
            }
            sections.push(Section { source: *at, k, n, first, count });
            first += count;
        }
        header.resize(header.len().next_multiple_of(32), 0);
        let mode = if model.raw.is_file() { AssetMode::MemoryFirst } else { AssetMode::SpeedFirst };
        Some(Self { mode, size: header.len() + SIZE * first, header, sections })
    }

    fn open_checked(&self, path: &Path) -> Option<StagedBytes> {
        let meta = retry_sharing(|| fs::symlink_metadata(path)).ok()?;
        if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return None;
        }
        let mut map = None;
        for delay in RETRY_MS.into_iter().map(Some).chain(std::iter::once(None)) {
            // SAFETY: the read-only mapping excludes writers. Cache publication uses rename, never in-place edits.
            match unsafe { StagedBytes::open_staged_mode(path, Some(self.size as u64), self.mode) } {
                Ok(m) => {
                    map = Some(m);
                    break;
                }
                Err(MapError::Io) => {
                    if let Some(ms) = delay {
                        thread::sleep(Duration::from_millis(ms));
                    }
                }
                Err(_) => return None,
            }
        }
        let map = map?;
        (map.len() == self.size && map.starts_with(&self.header)).then_some(map)
    }

    fn seal_aligned(&self, map: StagedBytes) -> Option<BlockFile> {
        if !map[self.header.len()..].as_ptr().cast::<Packet>().is_aligned() {
            return None;
        }
        let MappedBytes::Cached(file) = map.into_cached() else { unreachable!() };
        Some(file)
    }

    fn verify(&self, path: &Path, bytes: &[u8]) -> Option<BlockFile> {
        let map = self.open_checked(path)?;
        let mut packets = map[self.header.len()..].chunks_exact(SIZE);
        for (index, section) in self.sections.iter().enumerate() {
            section
                .visit(bytes, index == 0, |expected| {
                    if packets.next() != Some(expected.as_slice()) {
                        return Err(io::ErrorKind::InvalidData.into());
                    }
                    Ok(())
                })
                .ok()?;
        }
        self.seal_aligned(map)
    }

    fn verify_digest(&self, path: &Path, expected: &[u8; 32]) -> Option<BlockFile> {
        let map = self.open_checked(path)?;
        if &sha256(&map) != expected {
            return None;
        }
        self.seal_aligned(map)
    }

    fn write(&self, out: &mut impl Write, bytes: &[u8]) -> io::Result<()> {
        out.write_all(&self.header)?;
        for (index, section) in self.sections.iter().enumerate() {
            section.visit(bytes, index == 0, |packet| out.write_all(packet))?;
        }
        Ok(())
    }
}

pub(super) struct Cache {
    file: BlockFile,
    start: usize,
    sections: Vec<Section>,
}

impl Cache {
    pub(super) fn open(model: &TinyLm, dir: Option<&Path>) -> Result<Self, BackendFallback> {
        use BackendFallback::{CacheUnavailable, UnsupportedModel};
        let layout = Layout::new(model).ok_or(UnsupportedModel)?;
        let dir = dir.ok_or(CacheUnavailable)?;
        let path = dir.join("tinylm.sjtp");
        let tmp;
        let bytes = match &model.raw {
            SjtlBytes::Map(m) => {
                tmp = m.temp_map().map_err(|_| CacheUnavailable)?;
                &tmp[..]
            }
            SjtlBytes::Mem(v) => &v[..],
            SjtlBytes::File(f) => {
                tmp = f.temp_map().ok_or(CacheUnavailable)?;
                &tmp[..]
            }
        };
        let file = if let Some(map) = layout.verify(&path, bytes) {
            map
        } else {
            publish(&layout, &path, bytes).map_err(|_| CacheUnavailable)?
        };
        Ok(Self { file, start: layout.header.len(), sections: layout.sections })
    }

    fn mapped(&self, section: &Section) -> Option<&[Packet]> {
        let data = &self.file.mapped_slice()?[self.start..];
        // SAFETY: verified size and alignment on the same mapping. All integer vector bit patterns are valid.
        let packets = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<Packet>(), data.len() / SIZE) };
        Some(&packets[section.range()])
    }

    fn read(&self, first: usize, dst: &mut [Packet]) -> Result<(), TinyLmError> {
        cancel::check()?;
        // SAFETY: Packet has no padding (SIZE assertion); all integer vector bit patterns are valid.
        let bytes = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), size_of_val(dst)) };
        self.file.try_read_direct_exact_at(self.start + first * SIZE, bytes).map_err(|_| TinyLmError::Io)
    }
}

const BUFFER_PACKETS: usize = 512;

impl super::Packed {
    pub(in crate::tinylm) fn with_linear(
        &self,
        model: &TinyLm,
        at: usize,
        run: impl FnOnce(&[Packet]) -> Result<(), TinyLmError>,
    ) -> Result<(), TinyLmError> {
        let sections = &self.cache.sections[1..];
        let i = sections.binary_search_by_key(&at, |s| s.source).expect("matrix in model");
        let section = &sections[i];
        if let Some(packets) = self.cache.mapped(section) {
            return run(packets);
        }
        let mut loan = model.borrow_weight_scratch();
        let buf = &mut loan.as_mut().packets[..section.count];
        let t = trace::start();
        self.cache.read(section.first, buf)?;
        trace::record(|st| {
            st.linear_q8_read_us += trace::elapsed_us(t);
            st.linear_q8_read_bytes += size_of_val(buf) as u64;
        });
        run(buf)
    }

    pub(in crate::tinylm) fn target_logit(
        &self,
        model: &TinyLm,
        hidden: &[f32],
        target: usize,
    ) -> Result<f32, TinyLmError> {
        let Weights::Q8 { scales, .. } = &model.emb.w else { return Err(TinyLmError::Format) };
        let section = &self.cache.sections[0];
        let cols = section.n.div_ceil(N);
        let col = target / N;
        let start = col * N;
        let scale = &scales[start..(start + N).min(section.n)];
        let mut logits = [0.0; N];
        let tmp: [Packet; 4] = if let Some(mapped) = self.cache.mapped(section) {
            std::array::from_fn(|i| mapped[i * cols + col])
        } else {
            let t = trace::start();
            let mut packets = [ZERO_PACKET; 4];
            for (i, item) in packets.iter_mut().enumerate() {
                self.cache.read(section.first + i * cols + col, std::slice::from_mut(item))?;
            }
            trace::record(|st| {
                st.logits_q8_read_us += trace::elapsed_us(t);
                st.logits_q8_read_bytes += size_of_val(&packets) as u64;
            });
            packets
        };
        self.logits::<true>(hidden, scale, &mut logits, 1, 0, &tmp)?;
        Ok(logits[target % N])
    }

    pub(in crate::tinylm) fn for_each_head(
        &self,
        model: &TinyLm,
        mut run: impl FnMut(usize, &[Packet]) -> Result<(), TinyLmError>,
    ) -> Result<(), TinyLmError> {
        let section = &self.cache.sections[0];
        if let Some(packets) = self.cache.mapped(section) {
            return run(0, packets);
        }
        let mut loan = model.borrow_weight_scratch();
        let cols = section.n.div_ceil(N);
        let per = BUFFER_PACKETS / 4;
        for col in (0..cols).step_by(per) {
            let count = per.min(cols - col);
            let buf = &mut loan.as_mut().packets[..4 * count];
            let t = trace::start();
            for (p, part) in buf.chunks_exact_mut(count).enumerate() {
                self.cache.read(section.first + p * cols + col, part)?;
            }
            trace::record(|st| {
                st.logits_q8_read_us += trace::elapsed_us(t);
                st.logits_q8_read_bytes += size_of_val(buf) as u64;
            });
            run(col * N, buf)?;
        }
        Ok(())
    }
}

// SAFETY: Packet contains only integer vectors, for which all-zero bits are valid.
const ZERO_PACKET: Packet = unsafe { std::mem::zeroed() };

pub(in crate::tinylm) fn packet_buffer() -> Box<[Packet]> {
    vec![ZERO_PACKET; BUFFER_PACKETS].into_boxed_slice()
}

struct HashWriter<'a, W> {
    out: W,
    hasher: &'a mut Sha256,
}

impl<W: Write> Write for HashWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.out.write(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }
}

fn publish(layout: &Layout, path: &Path, bytes: &[u8]) -> io::Result<BlockFile> {
    static PUBLISH_LOCK: Mutex<()> = Mutex::new(());
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let _guard = PUBLISH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = layout.verify(path, bytes) {
        return Ok(map);
    }
    let stamp =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(io::Error::other)?.as_nanos();
    let temp =
        path.with_extension(format!("{}.{stamp}.{}.tmp", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    match retry_sharing(|| fs::symlink_metadata(path)) {
        Ok(m) if !m.is_file() || m.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 => {
            return Err(io::ErrorKind::InvalidData.into());
        }
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    let file = File::create_new(&temp)?;
    let write = || -> io::Result<[u8; 32]> {
        let mut hasher = Sha256::new();
        let mut out = BufWriter::with_capacity(256 * 1024, file);
        layout.write(&mut HashWriter { out: &mut out, hasher: &mut hasher }, bytes)?;
        out.flush()?;
        drop(out);
        retry_sharing(|| fs::rename(&temp, path))?;
        Ok(hasher.finish())
    };
    let digest = match write() {
        Ok(digest) => digest,
        Err(e) => {
            let _ = fs::remove_file(&temp);
            // A second host may have published and mapped the same model first.
            return layout.verify(path, bytes).ok_or(e);
        }
    };
    layout.verify_digest(path, &digest).ok_or_else(|| io::ErrorKind::InvalidData.into())
}
