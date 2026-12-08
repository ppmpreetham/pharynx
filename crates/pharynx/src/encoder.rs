use crate::attention::{Attention, Positions};
use crate::error::{Error, Result};
use crate::file::{Name, Tensors};
use crate::matrix::{Linear, Quant};
use crate::model::Dims;
use crate::ops::{add, dwconv, glu, layer_norm, silu};

#[derive(Clone, Copy)]
pub struct Norm<'a>(Option<(&'a [f32], &'a [f32])>);

impl<'a> Norm<'a> {
    pub fn load(t: &Tensors<'a>, prefix: Name, d: usize, required: bool) -> Result<Self> {
        match (t.f32s_opt(name!("{prefix}.g"), d)?, t.f32s_opt(name!("{prefix}.b"), d)?) {
            (Some(g), Some(b)) => Ok(Self(Some((g, b)))),
            (None, None) if !required => Ok(Self(None)),
            (None, None) => Err(Error::Missing(name!("{prefix}.g"))),
            _ => Err(Error::Malformed(prefix, "gamma and beta must both be present or both absent")),
        }
    }

    pub fn apply(self, x: &[f32], d: usize, out: &mut [f32]) {
        layer_norm(x, d, self.0, out);
    }
}

pub struct Work<'w> {
    pub h: &'w mut [f32],
    pub q: &'w mut [f32],
    pub k: &'w mut [f32],
    pub v: &'w mut [f32],
    pub att: &'w mut [f32],
    pub tmp: &'w mut [f32],
    pub pe: &'w mut [f32],
    pub p: &'w mut [f32],
    pub scores: &'w mut [f32],
    pub hidden: &'w mut [f32],
    pub quant: Quant<'w>,
}

impl Work<'_> {
    pub const fn floats(t: usize, d: usize, scores: usize) -> usize {
        6 * t * d + 2 * (2 * t - 1) * d + scores
    }
}

struct Ffn<'a> {
    ln: Norm<'a>,
    l1: Linear<'a>,
    l2: Linear<'a>,
}

impl Ffn<'_> {
    fn forward(&self, x: &mut [f32], w: &mut Work<'_>) {
        let d = self.l2.w.n;
        let hidden = &mut w.hidden[..x.len() / d * self.l1.w.n];
        self.ln.apply(x, d, w.h);
        self.l1.apply(w.h, hidden, &mut w.quant);
        silu(hidden);
        self.l2.apply(hidden, w.tmp, &mut w.quant);
        add(x, w.tmp);
    }
}

struct ConvModule<'a> {
    ln: Norm<'a>,
    pw1: Linear<'a>,
    pw2: Linear<'a>,
    dw_w: &'a [f32],
    dw_b: &'a [f32],
}

impl ConvModule<'_> {
    fn forward(&self, x: &mut [f32], w: &mut Work<'_>) {
        let d = self.pw2.w.n;
        let gated = &mut w.hidden[..2 * x.len()];
        self.ln.apply(x, d, w.h);
        self.pw1.apply(w.h, gated, &mut w.quant);
        glu(gated, d, w.q);
        dwconv(w.q, self.dw_w, self.dw_b, w.k);
        silu(w.k);
        self.pw2.apply(w.k, w.tmp, &mut w.quant);
        add(x, w.tmp);
    }
}

pub struct Layer<'a> {
    ffn1: Ffn<'a>,
    att: Attention<'a>,
    conv: ConvModule<'a>,
    ffn2: Ffn<'a>,
    out: Norm<'a>,
}

impl<'a> Layer<'a> {
    pub fn load(t: &Tensors<'a>, i: usize, dims: &Dims, f32_attention: bool) -> Result<Self> {
        let Dims { d, dff, kernel, .. } = *dims;
        let ffn = |p: &str| -> Result<Ffn<'a>> {
            Ok(Ffn {
                ln: Norm::load(t, name!("l{i}.{p}.ln"), d, false)?,
                l1: Linear::load(t, name!("l{i}.{p}.l1"), dff, d)?,
                l2: Linear::load(t, name!("l{i}.{p}.l2"), d, dff)?,
            })
        };
        Ok(Self {
            ffn1: ffn("ffn1")?,
            att: Attention::load(t, i, dims, f32_attention)?,
            conv: ConvModule {
                ln: Norm::load(t, name!("l{i}.conv.ln"), d, false)?,
                pw1: Linear::load(t, name!("l{i}.conv.pw1"), 2 * d, d)?,
                pw2: Linear::load(t, name!("l{i}.conv.pw2"), d, d)?,
                dw_w: t.f32s(name!("l{i}.conv.dw.w"), kernel * d)?,
                dw_b: t.f32s(name!("l{i}.conv.dw.b"), d)?,
            },
            ffn2: ffn("ffn2")?,
            out: Norm::load(t, name!("l{i}.out.ln"), d, true)?,
        })
    }

    pub const fn weight_kind(&self) -> &'static str {
        self.ffn1.l1.w.kind()
    }

    pub const fn attention(&self) -> &Attention<'a> {
        &self.att
    }

    pub fn forward(&self, x: &mut [f32], w: &mut Work<'_>, positions: Option<Positions<'_>>) {
        self.ffn1.forward(x, w);
        self.att.forward(x, w, positions);
        self.conv.forward(x, w);
        self.ffn2.forward(x, w);
        self.out.apply(x, self.ffn2.l2.w.n, w.h);
        x.copy_from_slice(w.h);
    }
}
