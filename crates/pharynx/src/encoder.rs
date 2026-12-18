use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

use crate::attention::{Attention, Cache, Positions};
use crate::config::MAX_MODEL_WIDTH;
use crate::error::{Error, Result};
use crate::file::{Name, Tensors};
use crate::int8::{Int8, Product};
use crate::matrix::{Linear, Quant};
use crate::model::{Dims, Streaming};
use crate::ops::{add, dwconv_row, glu, layer_norm, layer_norm_quantized, norm_row, quantize, silu, silu_serial};

const STRIP: usize = 12;

#[derive(Clone, Copy)]
pub struct Norm<'a>(pub Option<(&'a [f32], &'a [f32])>);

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

    pub fn quantized<'q>(self, x: &[f32], d: usize, out: &mut [f32], quant: &'q mut Quant<'_>) -> Int8<'q> {
        let t = x.len() / d;
        let (q, s) = (&mut quant.q[..t * d], &mut quant.s[..t]);
        layer_norm_quantized(x, d, self.0, out, q, s);
        Int8 { q, s }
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
    fn fused(&self) -> bool {
        self.l1.per_channel().is_some() && self.l2.per_channel().is_some()
    }

    fn forward(&self, x: &mut [f32], w: &mut Work<'_>) {
        let (d, dff) = (self.l2.w.n, self.l1.w.n);
        let t = x.len() / d;
        if let (Some((w1, b1)), Some((w2, b2))) = (self.l1.per_channel(), self.l2.per_channel()) {
            let (mut input, hidden) = w.quant.split(t * d, t);
            let x8 = self.ln.quantized(x, d, w.h, &mut input);
            let (hq, hs) = (&mut hidden.q[..t * dff], &mut hidden.s[..t]);
            let slots = (w.hidden.len() / (STRIP * dff)).max(1);
            hq.chunks_mut(slots * STRIP * dff).zip(hs.chunks_mut(slots * STRIP)).enumerate().for_each(
                |(batch, (hq, hs))| {
                    hq.par_chunks_mut(STRIP * dff)
                        .zip(hs.par_chunks_mut(STRIP))
                        .zip(w.hidden.par_chunks_mut(STRIP * dff))
                        .enumerate()
                        .for_each(|(i, ((q, s), strip))| {
                            let (r0, n) = ((batch * slots + i) * STRIP, s.len());
                            let strip = &mut strip[..n * dff];
                            Product { x: x8.rows(r0, n, d), w: w1, bias: Some(b1), k: d }.serial(strip);
                            silu_serial(strip);
                            strip
                                .chunks_exact(dff)
                                .zip(q.chunks_exact_mut(dff))
                                .zip(s)
                                .for_each(|((h, q), s)| *s = quantize(h, q));
                        });
                },
            );
            Product { x: Int8 { q: hq, s: hs }, w: w2, bias: Some(b2), k: dff }.accumulate(x);
        } else {
            let n = x.len();
            self.ln.apply(x, d, &mut w.h[..n]);
            let hidden = &mut w.hidden[..t * dff];
            self.l1.apply(&w.h[..n], hidden, &mut w.quant);
            silu(hidden);
            self.l2.apply(hidden, &mut w.tmp[..n], &mut w.quant);
            add(x, &w.tmp[..n]);
        }
    }
}

struct ConvModule<'a> {
    ln: Norm<'a>,
    pw1: Linear<'a>,
    pw2: Linear<'a>,
    dw_w: &'a [f32],
    dw_b: &'a [f32],
    pad: usize,
    norm: Option<Norm<'a>>,
}

impl ConvModule<'_> {
    fn forward(&self, x: &mut [f32], w: &mut Work<'_>) {
        self.gate(x, w);
        self.finish(x, w, None);
    }

    fn forward_chunk(&self, x: &mut [f32], w: &mut Work<'_>, cache: &mut [f32], len: usize) {
        let n = x.len();
        self.gate(x, w);
        cache[len * self.pw2.w.n..][..n].copy_from_slice(&w.q[..n]);
        self.finish(x, w, Some((&cache[..len * self.pw2.w.n + n], len)));
    }

    pub fn gate(&self, x: &[f32], w: &mut Work<'_>) {
        let d = self.pw2.w.n;
        let gated = &mut w.hidden[..2 * x.len()];
        if let Some((w1, b1)) = self.pw1.per_channel() {
            let x8 = self.ln.quantized(x, d, w.h, &mut w.quant);
            Product { x: x8, w: w1, bias: Some(b1), k: d }.run(gated);
        } else {
            let n = x.len();
            self.ln.apply(x, d, &mut w.h[..n]);
            self.pw1.apply(&w.h[..n], gated, &mut w.quant);
        }
        glu(gated, d, &mut w.q[..x.len()]);
    }

    pub fn finish(&self, x: &mut [f32], w: &mut Work<'_>, context: Option<(&[f32], usize)>) {
        let d = self.pw2.w.n;
        let t = x.len() / d;
        let (input, first) = context.unwrap_or((&*w.q, 0));
        let (dw_w, dw_b, pad, norm) = (self.dw_w, self.dw_b, self.pad, self.norm);
        let row = |i: usize, o: &mut [f32]| {
            dwconv_row(input, dw_w, dw_b, pad, first + i, o);
            if let Some(n) = norm {
                let mut raw = [0.0; MAX_MODEL_WIDTH];
                raw[..d].copy_from_slice(o);
                norm_row(&raw[..d], n.0, o);
            }
            silu_serial(o);
        };
        if let Some((w2, b2)) = self.pw2.per_channel() {
            let (q, s) = (&mut w.quant.q[..t * d], &mut w.quant.s[..t]);
            w.k[..t * d]
                .par_chunks_mut(STRIP * d)
                .zip(q.par_chunks_mut(STRIP * d))
                .zip(s.par_chunks_mut(STRIP))
                .enumerate()
                .for_each(|(c, ((o, q), s))| {
                    o.chunks_exact_mut(d).zip(q.chunks_exact_mut(d)).zip(s).enumerate().for_each(|(i, ((o, q), s))| {
                        row(c * STRIP + i, o);
                        *s = quantize(o, q);
                    });
                });
            Product { x: Int8 { q, s }, w: w2, bias: Some(b2), k: d }.accumulate(x);
        } else {
            let k = &mut w.k[..t * d];
            k.par_chunks_mut(d).enumerate().for_each(|(i, o)| row(i, o));
            self.pw2.apply(k, &mut w.tmp[..t * d], &mut w.quant);
            add(x, &w.tmp[..t * d]);
        }
    }
}

pub struct LayerCache<'c> {
    pub att: Cache<'c>,
    pub conv: &'c mut [f32],
    pub conv_len: usize,
}

pub struct Layer<'a> {
    ffn1: Ffn<'a>,
    att: Attention<'a>,
    conv: ConvModule<'a>,
    ffn2: Ffn<'a>,
    out: Norm<'a>,
}

impl<'a> Layer<'a> {
    pub fn load(
        t: &Tensors<'a>,
        i: usize,
        dims: &Dims,
        f32_attention: bool,
        stream: Option<Streaming>,
    ) -> Result<Self> {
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
            att: Attention::load(t, i, dims, f32_attention, stream)?,
            conv: ConvModule {
                ln: Norm::load(t, name!("l{i}.conv.ln"), d, false)?,
                pw1: Linear::load(t, name!("l{i}.conv.pw1"), 2 * d, d)?,
                pw2: Linear::load(t, name!("l{i}.conv.pw2"), d, d)?,
                dw_w: t.f32s(name!("l{i}.conv.dw.w"), kernel * d)?,
                dw_b: t.f32s(name!("l{i}.conv.dw.b"), d)?,
                pad: if stream.is_some_and(|s| s.causal_conv) { kernel - 1 } else { (kernel - 1) / 2 },
                norm: Norm::load(t, name!("l{i}.conv.norm"), d, false).map(|n| n.0.map(|_| n))?,
            },
            ffn2: ffn("ffn2")?,
            out: Norm::load(t, name!("l{i}.out.ln"), d, true)?,
        })
    }

    pub fn hidden(&self, t: usize) -> usize {
        let dff = self.ffn1.l1.w.n;
        if self.ffn1.fused() && self.ffn2.fused() { rayon::current_num_threads() * STRIP * dff } else { t * dff }
    }

    pub fn quant(&self, t: usize) -> usize {
        let (d, dff) = (self.ffn1.l2.w.n, self.ffn1.l1.w.n);
        if self.ffn1.fused() && self.ffn2.fused() { t * (d + dff) } else { t * dff.max(d) }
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
        self.out.apply(x, self.ffn2.l2.w.n, &mut w.h[..x.len()]);
        x.copy_from_slice(&w.h[..x.len()]);
    }

    pub fn forward_chunk(&self, x: &mut [f32], w: &mut Work<'_>, cache: LayerCache<'_>, first: usize) {
        self.ffn1.forward(x, w);
        self.att.forward_chunk(x, w, cache.att, first);
        self.conv.forward_chunk(x, w, cache.conv, cache.conv_len);
        self.ffn2.forward(x, w);
        self.out.apply(x, self.ffn2.l2.w.n, &mut w.h[..x.len()]);
        x.copy_from_slice(&w.h[..x.len()]);
    }

    pub const fn kernel(&self) -> usize {
        self.conv.dw_w.len() / self.conv.dw_b.len()
    }

    pub const fn causal(&self) -> bool {
        self.conv.pad + 1 == self.kernel()
    }
}
