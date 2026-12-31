use crate::engine::EngineError;
use crate::tinylm::compute::kernel::{gelu_into, restore_rows_with, selected_kernel};
use crate::tinylm::inference::ScratchBuf;
use crate::tinylm::inference::dual::Dual;
use crate::tinylm::weights::{Matrix, Weights};
use crate::tinylm::{Backend, BackendFallback, TinyLm, TinyLmError};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BenchLoadError {
    Engine(EngineError),
    PredictionIndex(crate::predidx::PredidxError),
    Model(TinyLmError),
    Backend(BackendFallback),
}

impl fmt::Display for BenchLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Engine(e) => write!(f, "engine load error: {e:?}"),
            Self::PredictionIndex(e) => write!(f, "{e}; rebuild the prediction and pack indexes with this version"),
            Self::Model(e) => write!(f, "model load error: {e}"),
            Self::Backend(b) => write!(f, "backend unavailable: {b:?}"),
        }
    }
}

impl std::error::Error for BenchLoadError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BenchDims {
    pub d: usize,
    pub v: usize,
    pub ctx: usize,
    pub n_layers: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearOp {
    Qkv,
    Proj,
    Fc1,
    Fc2,
}

impl LinearOp {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Qkv => "qkv",
            Self::Proj => "proj",
            Self::Fc1 => "fc1",
            Self::Fc2 => "fc2",
        }
    }
}

pub struct BenchScratch {
    dual_right: ScratchBuf,
}

impl BenchScratch {
    pub fn new() -> Self {
        Self { dual_right: ScratchBuf::with_capacity(None) }
    }
}

impl Default for BenchScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl TinyLm {
    pub fn bench_dims(&self) -> BenchDims {
        BenchDims { d: self.d, v: self.v, ctx: self.ctx, n_layers: self.layers.len() }
    }

    fn bench_matrix(&self, layer_idx: usize, op: LinearOp) -> Result<&Matrix, TinyLmError> {
        let layer = self.layers.get(layer_idx).ok_or(TinyLmError::Format)?;
        Ok(match op {
            LinearOp::Qkv => &layer.qkv_w,
            LinearOp::Proj => &layer.proj_w,
            LinearOp::Fc1 => &layer.fc1_w,
            LinearOp::Fc2 => &layer.fc2_w,
        })
    }

    pub fn bench_linear_shape(&self, layer_idx: usize, op: LinearOp) -> Result<(usize, usize), TinyLmError> {
        let mat = self.bench_matrix(layer_idx, op)?;
        Ok((mat.rows, mat.cols))
    }

    pub fn bench_linear(
        &self,
        layer_idx: usize,
        op: LinearOp,
        m: usize,
        a: &[f32],
        c: &mut [f32],
        scratch: &mut BenchScratch,
    ) -> Result<(), TinyLmError> {
        let mat = self.bench_matrix(layer_idx, op)?;
        let mut dual = Dual::borrow(&self.worker, &mut scratch.dual_right, m);
        self.mul_with_worker::<1>(self.logits_backend(), a, mat, c, (m, mat.rows, mat.cols), dual.as_mut())
    }

    pub fn bench_logits(
        &self,
        m: usize,
        a: &[f32],
        c: &mut [f32],
        scratch: &mut BenchScratch,
    ) -> Result<(), TinyLmError> {
        let mut dual = Dual::borrow(&self.worker, &mut scratch.dual_right, m);
        self.mul_logits_with_worker::<true>(self.logits_backend(), a, c, (m, self.d, self.v), dual.as_mut())
    }

    pub fn bench_restore(
        &self,
        layer_idx: usize,
        op: LinearOp,
        rows: usize,
        out: &mut [f32],
    ) -> Result<usize, TinyLmError> {
        let mat = self.bench_matrix(layer_idx, op)?;
        let Weights::Q8 { at, scales } = &mat.w else {
            return Err(TinyLmError::Format);
        };
        let rows = rows.min(mat.rows);
        let n_elems = rows * mat.cols;
        if out.len() < n_elems {
            return Err(TinyLmError::Format);
        }
        let restore_kernel =
            if self.logits_backend() == Backend::OneDnn { selected_kernel() } else { self.plain_kernel() };
        if let Some(map) = self.raw.mapped() {
            let slice = map.get(*at..*at + n_elems).ok_or(TinyLmError::Format)?;
            restore_rows_with(restore_kernel, slice, &scales[..rows], mat.cols, &mut out[..n_elems]);
        } else {
            let mut loan = self.borrow_weight_scratch();
            let q = loan.as_mut().q_buf.ensure_len(n_elems);
            self.raw.read_exact_at(*at, q);
            restore_rows_with(restore_kernel, q, &scales[..rows], mat.cols, &mut out[..n_elems]);
        }
        Ok(n_elems)
    }

    pub fn bench_gelu(&self, x: &mut [f32], u: &mut [f32], t: &mut [f32]) {
        gelu_into(self.logits_backend(), x, u, t);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tinylm::tests::fixtures::random_file;
    use crate::tinylm::trace;
    use crate::tinylm::{InferenceBackend, IsaOverride, RerankThreads};
    use std::path::Path;

    #[test]
    fn plain_isa_override_dispatches_and_matches_bit_for_bit() {
        let bytes = random_file(true);
        let mut scalar = TinyLm::parse(&bytes).unwrap();
        scalar.configure_backend_strict(InferenceBackend::Rust, IsaOverride::PlainScalar).unwrap();
        assert_eq!(scalar.active_isa_name(), "scalar");

        let cands = ["天氣", "我們"];
        trace::acquire();
        let (ll_scalar, st_scalar) = trace::scope(|| scalar.ll_pred(&cands, "今天").unwrap().unwrap());
        trace::release();
        assert_eq!(st_scalar.unwrap().kernel, "scalar");

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let mut avx2 = TinyLm::parse(&bytes).unwrap();
            avx2.configure_backend_strict(InferenceBackend::Rust, IsaOverride::PlainAvx2).unwrap();
            assert_eq!(avx2.active_isa_name(), "avx2");
            trace::acquire();
            let (ll_avx2, st_avx2) = trace::scope(|| avx2.ll_pred(&cands, "今天").unwrap().unwrap());
            trace::release();
            assert_eq!(st_avx2.unwrap().kernel, "avx2");
            assert_eq!(
                ll_scalar.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                ll_avx2.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
        }

        // Mismatched override / unsupported ISA fails closed instead of silently falling back.
        let mut wrong = TinyLm::parse(&bytes).unwrap();
        assert_eq!(
            wrong.configure_backend_strict(InferenceBackend::Rust, IsaOverride::Int8Avx2),
            Err(BackendFallback::UnsupportedCpu)
        );
        assert_eq!(
            wrong.configure_backend_strict(
                InferenceBackend::OneDnn(Path::new("nonexistent.dll")),
                IsaOverride::PlainAvx2
            ),
            Err(BackendFallback::UnsupportedCpu)
        );

        let mut single = TinyLm::parse(&bytes).unwrap();
        single.configure_backend_strict(InferenceBackend::Rust, IsaOverride::PlainScalar).unwrap();
        single.set_rerank_threads(RerankThreads::Single);
        let dims = single.bench_dims();
        let (k, n) = single.bench_linear_shape(0, LinearOp::Fc1).unwrap();
        let a = vec![0.25f32; 4 * k];
        let mut c = vec![0.0f32; 4 * n];
        let mut scratch = BenchScratch::new();
        single.bench_linear(0, LinearOp::Fc1, 4, &a, &mut c, &mut scratch).unwrap();
        assert!(c.iter().all(|v| v.is_finite()));
        let mut logits = vec![0.0f32; 4 * dims.v];
        single.bench_logits(4, &vec![0.1f32; 4 * dims.d], &mut logits, &mut scratch).unwrap();
        assert!(logits.iter().all(|v| v.is_finite()));
    }
}
