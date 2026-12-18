use arrayvec::ArrayVec;
use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

use crate::config::{MAX_HEAD_DIM, QUERIES_PER_THREAD};
use crate::encoder::{Norm, Work};
use crate::error::Result;
use crate::file::Tensors;
use crate::int8::{Int8, Product};
use crate::matrix::{Linear, Mat};
use crate::model::{Dims, Streaming};
use crate::ops::{add, dot, quantize_from, softmax, softmax_quantized};
use crate::pass::take;

const BLOCK: usize = 32;
const MAX_SLOTS: usize = 64;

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
    window: Option<Streaming>,
}

pub struct Cache<'c> {
    pub k: &'c mut [f32],
    pub v: &'c mut [f32],
    pub len: usize,
}

pub struct Keys<'k> {
    pub k: &'k [f32],
    pub v: &'k [f32],
    pub first: usize,
    pub p: &'k [f32],
    pub pmax: usize,
    pub total: usize,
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
        (BLOCK * (self.t + (self.t + BLOCK) + self.t + 1), BLOCK * self.tp)
    }

    const fn operand_floats(self) -> usize {
        3 * self.t + self.dk + self.positions()
    }

    const fn operand_bytes(self) -> usize {
        3 * self.t * self.kw + self.dk * self.tp + self.positions() * self.kw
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
    pub fn load(t: &Tensors<'a>, i: usize, dims: &Dims, f32: bool, window: Option<Streaming>) -> Result<Self> {
        let d = dims.d;
        let q = Linear::load(t, name!("l{i}.att.q"), d, d)?;
        let int8 = q.w.is_quantized() && !f32 && window.is_none();
        let precision = if int8 { Precision::Int8 } else { Precision::F32 };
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
            window,
        })
    }

    pub const fn precision(&self) -> Precision {
        self.precision
    }

    pub fn scratch(&self, t: usize) -> (usize, usize) {
        let s = Shape::new(t, self.o.w.n, self.heads);
        match self.precision {
            Precision::F32 => (rayon::current_num_threads() * QUERIES_PER_THREAD * t, 0),
            Precision::Int8 => {
                let (g, slots) = (self.group(), slots());
                (g * s.operand_floats() + slots * s.block().0, g * s.operand_bytes() + slots * s.block().1)
            }
        }
    }

    fn group(&self) -> usize {
        if rayon::current_num_threads() > 1 { self.heads } else { 1 }
    }

    pub const fn cache_len(&self, t: usize) -> (usize, usize) {
        let s = Shape::new(t, self.o.w.n, self.heads);
        (self.heads * s.positions() * s.kw, self.heads * s.positions())
    }

    pub fn cache_positions(&self, t: usize, w: &mut Work<'_>, q: &mut [i8], s: &mut [f32]) {
        let shape = Shape::new(t, self.o.w.n, self.heads);
        self.pos.apply(None, w.pe, w.p, &mut w.quant);
        let (p, rows) = (&*w.p, shape.positions());
        quantize_rows(q, s, shape.kw, move |r| shape.head(p, r % rows, r / rows).iter().copied());
    }

    pub fn forward(&self, x: &mut [f32], w: &mut Work<'_>, cached: Option<Positions<'_>>) {
        let d = self.o.w.n;
        self.project(x, w);
        if cached.is_none() {
            self.pos.apply(None, w.pe, w.p, &mut w.quant);
        }
        let shape = Shape::new(x.len() / d, d, self.heads);
        match self.precision {
            Precision::F32 => self.attend_f32(shape, w),
            Precision::Int8 => {
                let group = self.group();
                (0..self.heads).step_by(group).for_each(|h0| self.heads_int8(shape, h0, group, w, cached));
                let heads = &*w.tmp;
                w.att.par_chunks_mut(d).enumerate().for_each(|(t, row)| {
                    row.chunks_exact_mut(shape.dk)
                        .enumerate()
                        .for_each(|(hd, c)| c.copy_from_slice(&heads[(hd * shape.t + t) * shape.dk..][..shape.dk]));
                });
            }
        }
        self.output(x, w);
    }

    pub fn forward_chunk(&self, x: &mut [f32], w: &mut Work<'_>, cache: Cache<'_>, first: usize) {
        let d = self.o.w.n;
        let n = x.len() / d;
        let Cache { k, v, len } = cache;
        self.project(x, w);
        k[len * d..][..n * d].copy_from_slice(&w.k[..n * d]);
        v[len * d..][..n * d].copy_from_slice(&w.v[..n * d]);
        let rows = len + 2 * n - 1;
        self.pos.apply(None, &w.pe[..rows * d], &mut w.p[..rows * d], &mut w.quant);
        let keys = Keys {
            k: &k[..(len + n) * d],
            v: &v[..(len + n) * d],
            first: first - len,
            p: w.p,
            pmax: len + n - 1,
            total: first + n,
        };
        self.attend(d, &w.q[..n * d], first, &keys, w.scores, &mut w.att[..n * d]);
        self.output(x, w);
    }

    fn project(&self, x: &[f32], w: &mut Work<'_>) {
        let d = self.o.w.n;
        let n = x.len();
        if let (Some(q), Some(k), Some(v)) = (self.q.per_channel(), self.k.per_channel(), self.v.per_channel()) {
            let h = self.ln.quantized(x, d, &mut w.h[..n], &mut w.quant);
            Product { x: h, w: q.0, bias: Some(q.1), k: d }.run(&mut w.q[..n]);
            Product { x: h, w: k.0, bias: Some(k.1), k: d }.run(&mut w.k[..n]);
            Product { x: h, w: v.0, bias: Some(v.1), k: d }.run(&mut w.v[..n]);
        } else {
            self.ln.apply(x, d, &mut w.h[..n]);
            self.q.apply(&w.h[..n], &mut w.q[..n], &mut w.quant);
            self.k.apply(&w.h[..n], &mut w.k[..n], &mut w.quant);
            self.v.apply(&w.h[..n], &mut w.v[..n], &mut w.quant);
        }
    }

    fn output(&self, x: &mut [f32], w: &mut Work<'_>) {
        let (d, n) = (self.o.w.n, x.len());
        if let Some((o, b)) = self.o.per_channel() {
            let (q, s) = w.quant.rows(&w.att[..n], d);
            Product { x: Int8 { q, s }, w: o, bias: Some(b), k: d }.accumulate(x);
        } else {
            self.o.apply(&w.att[..n], &mut w.tmp[..n], &mut w.quant);
            add(x, &w.tmp[..n]);
        }
    }

    fn attend_f32(&self, s: Shape, w: &mut Work<'_>) {
        let keys = Keys { k: w.k, v: w.v, first: 0, p: w.p, pmax: s.t - 1, total: s.t };
        self.attend(s.d, w.q, 0, &keys, w.scores, w.att);
    }

    pub fn attend(&self, d: usize, q: &[f32], q_first: usize, keys: &Keys<'_>, scores: &mut [f32], att: &mut [f32]) {
        let dk = d / self.heads;
        let width = keys.k.len() / d;
        let rows = scores.len() / width;
        let head = |r: usize, hd: usize| r * d + hd * dk..(r * d + hd * dk + dk);
        att.chunks_mut(rows * d).enumerate().for_each(|(batch, att)| {
            att.par_chunks_mut(d).zip(scores.par_chunks_mut(width)).enumerate().for_each(|(i, (out, scores))| {
                let gi = q_first + batch * rows + i;
                let (lo, hi) = self.window.map_or((0, keys.total), |w| w.window(gi, keys.total));
                let scores = &mut scores[..hi - lo];
                out.chunks_exact_mut(dk).enumerate().for_each(|(hd, o)| {
                    let qi = &q[head(gi - q_first, hd)];
                    let (mut qu, mut qv) = ([0.0; MAX_HEAD_DIM], [0.0; MAX_HEAD_DIM]);
                    let (qu, qv) = (&mut qu[..dk], &mut qv[..dk]);
                    qu.iter_mut().zip(qi.iter().zip(&self.u[hd * dk..])).for_each(|(a, (q, u))| *a = q + u);
                    qv.iter_mut().zip(qi.iter().zip(&self.v_bias[hd * dk..])).for_each(|(a, (q, v))| *a = q + v);
                    scores.iter_mut().zip(lo..hi).for_each(|(a, j)| {
                        let p = keys.pmax + j - gi;
                        *a = dot(qu, &keys.k[head(j - keys.first, hd)]) + dot(qv, &keys.p[head(p, hd)]);
                    });
                    softmax(scores);
                    o.fill(0.0);
                    scores.iter().zip(lo..hi).for_each(|(&a, j)| {
                        o.iter_mut().zip(&keys.v[head(j - keys.first, hd)]).for_each(|(o, v)| *o += a * v);
                    });
                });
            });
        });
    }

    fn heads_int8(&self, s: Shape, h0: usize, g: usize, w: &mut Work<'_>, cached: Option<Positions<'_>>) {
        let (q_in, k, v, p) = (&*w.q, &*w.k, &*w.v, &*w.p);
        let (mut floats, mut bytes) = (&mut *w.scores, &mut *w.quant.q);
        let mut operand = |rows: usize, width: usize| (take(&mut bytes, rows * width), take(&mut floats, rows));
        let (kq, ks) = operand(g * s.t, s.kw);
        let (uq, us) = operand(g * s.t, s.kw);
        let (bq, bs) = operand(g * s.t, s.kw);
        let (vq, vs) = operand(g * s.dk, s.tp);
        let (pq, ps) = operand(g * s.positions(), s.kw);
        let (u, vb, dk) = (self.u, self.v_bias, s.dk);
        let at = move |r: usize, per: usize| (h0 + r / per, r % per);
        let local = if cached.is_some() { 0 } else { pq.len() };
        operand_rows(kq, ks, s.kw, Op::K)
            .chain(operand_rows(uq, us, s.kw, Op::U))
            .chain(operand_rows(bq, bs, s.kw, Op::B))
            .chain(operand_rows(vq, vs, s.tp, Op::V))
            .chain(operand_rows(&mut pq[..local], &mut ps[..local / s.kw], s.kw, Op::P))
            .for_each(|(op, r, q, sc)| {
                *sc = match op {
                    Op::K => {
                        let (hd, t) = at(r, s.t);
                        quantize_from(|| s.head(k, t, hd).iter().copied(), q)
                    }
                    Op::U => {
                        let (hd, t) = at(r, s.t);
                        quantize_from(|| s.head(q_in, t, hd).iter().zip(&u[hd * dk..][..dk]).map(|(q, u)| q + u), q)
                    }
                    Op::B => {
                        let (hd, t) = at(r, s.t);
                        quantize_from(|| s.head(q_in, t, hd).iter().zip(&vb[hd * dk..][..dk]).map(|(q, b)| q + b), q)
                    }
                    Op::V => {
                        let (hd, j) = at(r, dk);
                        quantize_from(|| (0..s.t).map(|t| v[t * s.d + hd * dk + j]), q)
                    }
                    Op::P => {
                        let (hd, t) = at(r, s.positions());
                        quantize_from(|| s.head(p, t, hd).iter().copied(), q)
                    }
                };
            });
        let positions = if let Some(c) = cached { Rows::Cached(c) } else { Rows::Local(Int8 { q: pq, s: ps }) };
        let ops = Operands {
            k: Int8 { q: kq, s: ks },
            qu: Int8 { q: uq, s: us },
            qv: Int8 { q: bq, s: bs },
            vt: Int8 { q: vq, s: vs },
            positions,
            h0,
        };
        let (block_f, block_q) = s.block();
        let slots = (floats.len() / block_f).min(MAX_SLOTS);
        let out = &mut w.tmp[h0 * s.t * dk..][..g * s.t * dk];
        let mut tasks = out
            .chunks_mut(s.t * dk)
            .enumerate()
            .flat_map(|(i, head)| head.chunks_mut(BLOCK * dk).enumerate().map(move |(b, c)| (i, b * BLOCK, c)));
        loop {
            let mut batch: ArrayVec<(usize, usize, &mut [f32]), MAX_SLOTS> = tasks.by_ref().take(slots).collect();
            if batch.is_empty() {
                break;
            }
            batch
                .par_iter_mut()
                .zip(floats.par_chunks_mut(block_f).zip(bytes.par_chunks_mut(block_q)))
                .for_each(|((i, i0, out), scratch)| Self::block(s, &ops.head(*i, s), *i0, out, scratch));
        }
    }

    fn block(s: Shape, h: &Head<'_>, i0: usize, out: &mut [f32], (mut f, mut b): (&mut [f32], &mut [i8])) {
        let nb = out.len() / s.dk;
        let (r0, nr) = (s.t - i0 - nb, s.t + nb - 1);
        let (scores, bias, a) = (take(&mut f, nb * s.t), take(&mut f, nb * nr), take(&mut f, nb * s.t));
        let (a_s, a_q) = (take(&mut f, nb), take(&mut b, nb * s.tp));
        Product { x: h.qu.rows(i0, nb, s.kw), w: h.k, bias: None, k: s.kw }.serial(scores);
        Product { x: h.qv.rows(i0, nb, s.kw), w: h.p.rows(r0, nr, s.kw), bias: None, k: s.kw }.serial(bias);
        a.chunks_exact_mut(s.t).zip(a_q.chunks_exact_mut(s.tp)).zip(a_s.iter_mut()).enumerate().for_each(
            |(ii, ((row, q), a_s))| {
                let shifted = &bias[ii * nr + nb - 1 - ii..][..s.t];
                row.iter_mut().zip(&scores[ii * s.t..][..s.t]).zip(shifted).for_each(|((a, s), b)| *a = s + b);
                *a_s = softmax_quantized(row, q);
            },
        );
        Product { x: Int8 { q: a_q, s: a_s }, w: h.vt, bias: None, k: s.tp }.serial(out);
    }
}

fn operand_rows<'q>(
    q: &'q mut [i8],
    s: &'q mut [f32],
    width: usize,
    op: Op,
) -> impl IndexedParallelIterator<Item = (Op, usize, &'q mut [i8], &'q mut f32)> {
    q.par_chunks_mut(width).zip(s.par_iter_mut()).enumerate().map(move |(r, (q, s))| (op, r, q, s))
}

#[derive(Clone, Copy)]
enum Op {
    K,
    U,
    B,
    V,
    P,
}

enum Rows<'h> {
    Cached(Positions<'h>),
    Local(Int8<'h>),
}

struct Operands<'h> {
    k: Int8<'h>,
    qu: Int8<'h>,
    qv: Int8<'h>,
    vt: Int8<'h>,
    positions: Rows<'h>,
    h0: usize,
}

impl<'h> Operands<'h> {
    fn head(&self, i: usize, s: Shape) -> Head<'h> {
        let p = match self.positions {
            Rows::Cached(c) => Int8 { q: c.q, s: c.s }.rows((self.h0 + i) * c.rows + c.first, s.positions(), s.kw),
            Rows::Local(p) => p.rows(i * s.positions(), s.positions(), s.kw),
        };
        Head {
            k: self.k.rows(i * s.t, s.t, s.kw),
            qu: self.qu.rows(i * s.t, s.t, s.kw),
            qv: self.qv.rows(i * s.t, s.t, s.kw),
            vt: self.vt.rows(i * s.dk, s.dk, s.tp),
            p,
        }
    }
}

fn slots() -> usize {
    rayon::current_num_threads().clamp(1, MAX_SLOTS)
}

fn quantize_rows<I: Iterator<Item = f32>>(q: &mut [i8], s: &mut [f32], width: usize, row: impl Fn(usize) -> I + Sync) {
    q.par_chunks_mut(width).zip(s.par_iter_mut()).enumerate().for_each(|(r, (q, s))| *s = quantize_from(|| row(r), q));
}

pub fn positions(pe: &mut [f32], d: usize) {
    positions_from(pe, d, (pe.len() / d - 1) / 2);
}

pub fn positions_from(pe: &mut [f32], d: usize, top: usize) {
    let c = -(10_000.0_f64.ln() / d as f64) as f32;
    pe.par_chunks_mut(d).enumerate().for_each(|(r, row)| {
        let pos = top as f32 - r as f32;
        row.as_chunks_mut::<2>().0.iter_mut().enumerate().for_each(|(j, [s, co])| {
            let a = pos * ((2 * j) as f32 * c).exp();
            (*s, *co) = (a.sin(), a.cos());
        });
    });
}
