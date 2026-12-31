// Adapted from Nanako0129/BopoMola v1.4.0 core/src/lm.rs (Apache-2.0).
use super::{Ctx, PlainCtx};
use crate::lm::model::{Lm, NO_CLASS};
use crate::lm::{Profile, Scoring, word_term};
use std::cell::OnceCell;

impl Lm {
    pub(crate) fn vocab_len(&self) -> usize {
        self.v
    }

    pub(crate) fn has_kn(&self) -> bool {
        self.kn.is_some()
    }

    pub(crate) fn unseen_most_of(&self, pb: [f64; 2], class: Option<(usize, f64)>, lp: f64, most: &[f64]) -> [f64; 2] {
        let class = self.classes.as_ref().zip(class);
        let of = |p: Profile, pb: f64| {
            let x = class.map_or(pb, |(c, (cw, emit))| pb.max((1.0 - c.mu) * pb + c.mu * most[cw] * emit));
            word_term(self.scoring(p).lam, x, lp)
        };
        [of(Profile::Chat, pb[0]), of(Profile::Formal, pb[1])]
    }

    pub(crate) fn scores(&self, cfg: Scoring, ctx: Ctx) -> Scores<'_> {
        Scores { ctx: self.plain_ctx(ctx), lam: cfg.lam, blend: self.blend(cfg), row: OnceCell::new() }
    }

    pub(crate) fn blend(&self, cfg: Scoring) -> Blend {
        Blend { beta: self.kn_beta_of(cfg), total: self.kn.as_ref().map_or(1, |k| k.total) }
    }
}

pub(crate) struct Scores<'a> {
    pub(crate) ctx: PlainCtx<'a>,
    lam: f64,
    blend: Blend,
    row: OnceCell<Option<Vec<f64>>>,
}

#[derive(Clone, Copy)]
pub(crate) struct Blend {
    beta: Option<f64>,
    total: u64,
}

impl Blend {
    #[inline]
    pub(crate) fn pb(&self, side: Option<&SideFields>, p10: f64) -> f64 {
        match (self.beta, side) {
            (Some(beta), Some(x)) => beta * x.np1 as f64 / self.total as f64 + (1.0 - beta) * p10,
            _ => p10,
        }
    }
}

impl Scores<'_> {
    #[inline]
    pub(crate) fn seen(&self, k: u32, side: &SideFields, p10: f64) -> f64 {
        if k == 0 {
            self.unseen(Some(side), p10)
        } else {
            self.ctx.kept(k) + self.ctx.back * self.blend.pb(Some(side), p10)
        }
    }

    #[inline]
    pub(crate) fn back_off(&self, side: &SideFields, p10: f64) -> (f64, f64) {
        let pb = self.blend.pb(Some(side), p10);
        let row = if side.class == NO_CLASS { None } else { self.classes() };
        (pb, row.map_or(pb, |row| self.ctx.mixed(pb, row[side.class as usize], side.emit)))
    }

    pub(crate) fn classes(&self) -> Option<&[f64]> {
        self.row.get_or_init(|| self.ctx.pc_row()).as_deref()
    }

    pub(crate) fn unseen(&self, side: Option<&SideFields>, p10: f64) -> f64 {
        let pb = self.blend.pb(side, p10);
        if let Some(x) = side.filter(|x| x.class != NO_CLASS)
            && let Some(row) = self.classes()
        {
            return self.ctx.back * self.ctx.mixed(pb, row[x.class as usize], x.emit);
        }
        self.ctx.back * pb
    }

    #[inline]
    pub(crate) fn term(&self, p: f64, lp: f64) -> f64 {
        word_term(self.lam, p, lp)
    }

    #[inline]
    pub(crate) fn term_most(&self, p: f64, lp: f64) -> f64 {
        self.lam * log10_most(p) + (1.0 - self.lam) * lp
    }
}

// The log of the mantissa is at most 0.08607133 above its chord. Preserve infinity for overflowing model weights.
#[inline]
fn log10_most(x: f64) -> f64 {
    let b = x.to_bits();
    let e = ((b >> 52) & 0x7ff) as i64 - 1023;
    if e == 1024 {
        return x;
    }
    let m = f64::from_bits((b & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    (e as f64 + (m - 1.0) + 0.086_071_332_1) * std::f64::consts::LOG10_2 + 1e-9
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct SideFields {
    pub(crate) np1: u32,
    pub(crate) class: u16,
    pub(crate) emit: f64,
}

impl SideFields {
    pub(crate) fn same_bits(&self, o: &SideFields) -> bool {
        (self.np1, self.class, self.emit.to_bits()) == (o.np1, o.class, o.emit.to_bits())
    }
}
