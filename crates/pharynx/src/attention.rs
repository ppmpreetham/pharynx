use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

use crate::config::{MAX_HEAD_DIM, QUERIES_PER_THREAD};
use crate::encoder::{Norm, Work};
use crate::error::Result;
use crate::file::Tensors;
use crate::int8::{Int8, Product};
use crate::matrix::{Linear, Mat};
use crate::model::Dims;
use crate::ops::{add, dot, quantize_from, softmax, softmax_quantized};
use crate::pass::take;

const BLOCK: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    F32,
    Int8,
}

pub struct Attention<'a> {
    ln: Norm<'a>,
    q: Linear<'a>,
    k: Linear<'a>,
    v: Linear<'a>,
    o: Linear<'a>,
    pos: Mat<'a>,
    u: &'a [f32],
    v_bias: &'a [f32],
    heads: usize,
    precision: Precision,
}

#[derive(Clone, Copy)]
pub struct Positions<'c> {
    pub q: &'c [i8],
    pub s: &'c [f32],
    pub rows: usize,
    pub first: usize,
}

#[derive(Clone, Copy)]
struct Shape {
    t: usize,
    d: usize,
    dk: usize,
    kw: usize,
    tp: usize,
}

impl Shape {
    const fn new(t: usize, d: usize, heads: usize) -> Self {
        let dk = d / heads;
        Self { t, d, dk, kw: dk.next_multiple_of(16), tp: t.next_multiple_of(16) }
    }

    const fn positions(self) -> usize {
        2 * self.t - 1
    }

    fn head(self, m: &[f32], r: usize, hd: usize) -> &[f32] {
        &m[r * self.d + hd * self.dk..][..self.dk]
    }

    const fn block(self) -> (usize, usize) {
        (BLOCK * (self.t + (self.t + BLOCK) + self.t + self.dk + 1), BLOCK * self.tp)
    }
}

struct Head<'h> {
    k: Int8<'h>,
    qu: Int8<'h>,
    qv: Int8<'h>,
    vt: Int8<'h>,
    p: Int8<'h>,
}

impl<'a> Attention<'a> {
    pub fn load(t: &Tensors<'a>, i: usize, dims: &Dims, f32: bool) -> Result<Self> {
        let d = dims.d;
        let q = Linear::load(t, name!("l{i}.att.q"), d, d)?;
        let precision = if q.w.is_quantized() && !f32 { Precision::Int8 } else { Precision::F32 };
        Ok(Self {
            ln: Norm::load(t, name!("l{i}.att.ln"), d, false)?,
            q,
            k: Linear::load(t, name!("l{i}.att.k"), d, d)?,
            v: Linear::load(t, name!("l{i}.att.v"), d, d)?,
            o: Linear::load(t, name!("l{i}.att.o"), d, d)?,
            pos: Mat::load(t, name!("l{i}.att.pos.w"), d, d)?,
            u: t.f32s(name!("l{i}.att.u"), d)?,
            v_bias: t.f32s(name!("l{i}.att.v_bias"), d)?,
            heads: dims.heads,
            precision,
        })
    }

    pub const fn precision(&self) -> Precision {
        self.precision
    }

    pub fn scratch(&self, t: usize) -> (usize, usize) {
        let threads = rayon::current_num_threads();
        let s = Shape::new(t, self.o.w.n, self.heads);
        match self.precision {
            Precision::F32 => (threads * QUERIES_PER_THREAD * t, 0),
            Precision::Int8 => (
                3 * t + s.dk + s.positions() + threads * s.block().0,
                3 * t * s.kw + s.dk * s.tp + s.positions() * s.kw + threads * s.block().1,
            ),
        }
    }

    pub const fn cache_len(&self, t: usize) -> (usize, usize) {
        let s = Shape::new(t, self.o.w.n, self.heads);
        (self.heads * s.positions() * s.kw, self.heads * s.positions())
    }

    pub fn cache_positions(&self, t: usize, w: &mut Work<'_>, q: &mut [i8], s: &mut [f32]) {
        let shape = Shape::new(t, self.o.w.n, self.heads);
        self.pos.apply(None, w.pe, w.p, &mut w.quant);
        let p = &*w.p;
        q.chunks_mut(shape.positions() * shape.kw)
            .zip(s.chunks_mut(shape.positions()))
            .enumerate()
            .for_each(|(hd, (q, s))| quantize_rows(q, s, shape.kw, move |r| shape.head(p, r, hd).iter().copied()));
    }

    pub fn forward(&self, x: &mut [f32], w: &mut Work<'_>, cached: Option<Positions<'_>>) {
        let d = self.o.w.n;
        self.ln.apply(x, d, w.h);
        self.q.apply(w.h, w.q, &mut w.quant);
        self.k.apply(w.h, w.k, &mut w.quant);
        self.v.apply(w.h, w.v, &mut w.quant);
        if cached.is_none() {
            self.pos.apply(None, w.pe, w.p, &mut w.quant);
        }
        let shape = Shape::new(x.len() / d, d, self.heads);
        match self.precision {
            Precision::F32 => self.attend_f32(shape, w),
            Precision::Int8 => (0..self.heads).for_each(|hd| self.head_int8(shape, hd, w, cached)),
        }
        self.o.apply(w.att, w.tmp, &mut w.quant);
        add(x, w.tmp);
    }

    fn attend_f32(&self, s: Shape, w: &mut Work<'_>) {
        let rows = w.scores.len() / s.t;
        let (q, k, v, p) = (&*w.q, &*w.k, &*w.v, &*w.p);
        w.att.chunks_mut(rows * s.d).enumerate().for_each(|(batch, att)| {
            att.par_chunks_mut(s.d).zip(w.scores.par_chunks_mut(s.t)).enumerate().for_each(|(i, (out, scores))| {
                let i = batch * rows + i;
                out.chunks_exact_mut(s.dk).enumerate().for_each(|(hd, o)| {
                    let qi = s.head(q, i, hd);
                    let (mut qu, mut qv) = ([0.0; MAX_HEAD_DIM], [0.0; MAX_HEAD_DIM]);
                    let (qu, qv) = (&mut qu[..s.dk], &mut qv[..s.dk]);
                    qu.iter_mut().zip(qi.iter().zip(&self.u[hd * s.dk..])).for_each(|(a, (q, u))| *a = q + u);
                    qv.iter_mut().zip(qi.iter().zip(&self.v_bias[hd * s.dk..])).for_each(|(a, (q, v))| *a = q + v);
                    scores.iter_mut().enumerate().for_each(|(j, a)| {
                        *a = dot(qu, s.head(k, j, hd)) + dot(qv, s.head(p, s.t - 1 - i + j, hd));
                    });
                    softmax(scores);
                    o.fill(0.0);
                    scores
                        .iter()
                        .enumerate()
                        .for_each(|(j, &a)| o.iter_mut().zip(s.head(v, j, hd)).for_each(|(o, v)| *o += a * v));
                });
            });
        });
    }

    fn head_int8(&self, s: Shape, hd: usize, w: &mut Work<'_>, cached: Option<Positions<'_>>) {
        let (q, k, v, p) = (&*w.q, &*w.k, &*w.v, &*w.p);
        let (mut floats, mut bytes) = (&mut *w.scores, &mut *w.quant.q);
        let mut operand = |rows: usize, width: usize| (take(&mut bytes, rows * width), take(&mut floats, rows));
        let (kq, ks) = operand(s.t, s.kw);
        let (uq, us) = operand(s.t, s.kw);
        let (bq, bs) = operand(s.t, s.kw);
        let (vq, vs) = operand(s.dk, s.tp);
        let (pq, ps) = operand(s.positions(), s.kw);
        let (u, vb) = (&self.u[hd * s.dk..][..s.dk], &self.v_bias[hd * s.dk..][..s.dk]);
        quantize_rows(kq, ks, s.kw, move |t| s.head(k, t, hd).iter().copied());
        quantize_rows(uq, us, s.kw, move |t| s.head(q, t, hd).iter().zip(u).map(|(q, u)| q + u));
        quantize_rows(bq, bs, s.kw, move |t| s.head(q, t, hd).iter().zip(vb).map(|(q, b)| q + b));
        quantize_rows(vq, vs, s.tp, move |j| (0..s.t).map(move |t| v[t * s.d + hd * s.dk + j]));
        let p = if let Some(c) = cached {
            Int8 { q: c.q, s: c.s }.rows(hd * c.rows + c.first, s.positions(), s.kw)
        } else {
            quantize_rows(pq, ps, s.kw, move |r| s.head(p, r, hd).iter().copied());
            Int8 { q: pq, s: ps }
        };
        let head = Head {
            k: Int8 { q: kq, s: ks },
            qu: Int8 { q: uq, s: us },
            qv: Int8 { q: bq, s: bs },
            vt: Int8 { q: vq, s: vs },
            p,
        };
        let (block_f, block_q) = s.block();
        let slots = floats.len() / block_f;
        w.att.chunks_mut(slots * BLOCK * s.d).enumerate().for_each(|(batch, att)| {
            att.par_chunks_mut(BLOCK * s.d)
                .zip(floats.par_chunks_mut(block_f).zip(bytes.par_chunks_mut(block_q)))
                .enumerate()
                .for_each(|(b, (att, scratch))| Self::block(s, &head, hd, (batch * slots + b) * BLOCK, att, scratch));
        });
    }

    fn block(s: Shape, h: &Head<'_>, hd: usize, i0: usize, att: &mut [f32], (mut f, mut b): (&mut [f32], &mut [i8])) {
        let nb = att.len() / s.d;
        let (r0, nr) = (s.t - i0 - nb, s.t + nb - 1);
        let (scores, bias, a) = (take(&mut f, nb * s.t), take(&mut f, nb * nr), take(&mut f, nb * s.t));
        let (o, a_s, a_q) = (take(&mut f, nb * s.dk), take(&mut f, nb), take(&mut b, nb * s.tp));
        Product { x: h.qu.rows(i0, nb, s.kw), w: h.k, bias: None, k: s.kw }.serial(scores);
        Product { x: h.qv.rows(i0, nb, s.kw), w: h.p.rows(r0, nr, s.kw), bias: None, k: s.kw }.serial(bias);
        a.chunks_exact_mut(s.t).zip(a_q.chunks_exact_mut(s.tp)).zip(a_s.iter_mut()).enumerate().for_each(
            |(ii, ((row, q), a_s))| {
                let shifted = &bias[ii * nr + nb - 1 - ii..][..s.t];
                row.iter_mut().zip(&scores[ii * s.t..][..s.t]).zip(shifted).for_each(|((a, s), b)| *a = s + b);
                *a_s = softmax_quantized(row, q);
            },
        );
        Product { x: Int8 { q: a_q, s: a_s }, w: h.vt, bias: None, k: s.tp }.serial(o);
        att.chunks_exact_mut(s.d)
            .zip(o.chunks_exact(s.dk))
            .for_each(|(att, o)| att[hd * s.dk..][..s.dk].copy_from_slice(o));
    }
}

fn quantize_rows<I: Iterator<Item = f32>>(q: &mut [i8], s: &mut [f32], width: usize, row: impl Fn(usize) -> I + Sync) {
    q.par_chunks_mut(width).zip(s.par_iter_mut()).enumerate().for_each(|(r, (q, s))| *s = quantize_from(|| row(r), q));
}

pub fn positions(pe: &mut [f32], d: usize) {
    let t = (pe.len() / d).div_ceil(2);
    let c = -(10_000.0_f64.ln() / d as f64) as f32;
    pe.par_chunks_mut(d).enumerate().for_each(|(r, row)| {
        let pos = (t - 1) as f32 - r as f32;
        row.as_chunks_mut::<2>().0.iter_mut().enumerate().for_each(|(j, [s, co])| {
            let a = pos * ((2 * j) as f32 * c).exp();
            (*s, *co) = (a.sin(), a.cos());
        });
    });
}
