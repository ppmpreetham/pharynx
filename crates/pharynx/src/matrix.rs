use half::f16;
use half::slice::HalfFloatSliceExt;
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

use crate::config::{GEMM_COLS, GEMM_ROWS};
use crate::error::{Error, Result};
use crate::file::{Dtype, Int4, Name, Tensors, cast};
use crate::int8::{Int8, Product};
use crate::ops::{dot, quantize_rows};

pub enum Weights<'a> {
    F32(&'a [f32]),
    F16(&'a [f16]),
    I8 { q: &'a [i8], s: &'a [f32], group: usize },
    Q4 { p: &'a [u8], s: &'a [f16], group: usize },
}

pub struct Mat<'a> {
    pub n: usize,
    pub k: usize,
    pub w: Weights<'a>,
}

pub struct Linear<'a> {
    pub w: Mat<'a>,
    pub b: &'a [f32],
}

pub struct Quant<'s> {
    pub q: &'s mut [i8],
    pub s: &'s mut [f32],
}

impl Quant<'_> {
    pub const fn reborrow(&mut self) -> Quant<'_> {
        Quant { q: self.q, s: self.s }
    }

    pub const fn split(&mut self, len: usize, rows: usize) -> (Quant<'_>, Quant<'_>) {
        let (q, rest_q) = self.q.split_at_mut(len);
        let (s, rest_s) = self.s.split_at_mut(rows);
        (Quant { q, s }, Quant { q: rest_q, s: rest_s })
    }

    pub fn rows(&mut self, x: &[f32], k: usize) -> (&[i8], &[f32]) {
        let (q, s) = (&mut self.q[..x.len()], &mut self.s[..x.len() / k]);
        quantize_rows(x, k, q, s);
        (q, s)
    }
}

impl<'a> Mat<'a> {
    pub fn load(t: &Tensors<'a>, name: Name, n: usize, k: usize) -> Result<Self> {
        let tensor = t.get(name)?;
        if !matches!(tensor.dims, &[a, b] if a as usize == n && b as usize == k) {
            return Err(Error::Shape(name));
        }
        let (data, group) = (tensor.data, tensor.group);
        let w = match tensor.dtype {
            Dtype::F32 => Weights::F32(cast(data)?),
            Dtype::F16 => Weights::F16(cast(data)?),
            Dtype::I8 => Weights::I8 { q: cast(data)?, s: cast(tensor.scales)?, group },
            Dtype::Q4 => match tensor.unpacked {
                Some((q, s)) => Weights::I8 { q, s, group: k },
                None => Weights::Q4 { p: data, s: cast(tensor.scales)?, group },
            },
            Dtype::Bytes => return Err(Error::Shape(name)),
        };
        Ok(Self { n, k, w })
    }

    pub const fn per_channel(&self) -> Option<Int8<'a>> {
        match self.w {
            Weights::I8 { q, s, group } if group == self.k => Some(Int8 { q, s }),
            _ => None,
        }
    }

    pub const fn is_quantized(&self) -> bool {
        matches!(self.w, Weights::I8 { .. } | Weights::Q4 { .. })
    }

    pub const fn kind(&self) -> &'static str {
        match self.w {
            Weights::F32(_) => "f32",
            Weights::F16(_) => "f16",
            Weights::I8 { .. } => "int8",
            Weights::Q4 { .. } => "int4",
        }
    }

    pub fn apply(&self, bias: Option<&[f32]>, x: &[f32], y: &mut [f32], quant: &mut Quant<'_>) {
        let k = self.k;
        debug_assert_eq!(x.len() / k, y.len() / self.n);
        let b = |j: usize| bias.map_or(0.0, |b| b[j]);
        match &self.w {
            Weights::F32(w) => self.each(y, |r, j| dot(&x[r * k..][..k], &w[j * k..][..k]) + b(j)),
            Weights::F16(w) => self.each(y, |r, j| dot_f16(&x[r * k..][..k], &w[j * k..][..k]) + b(j)),
            Weights::I8 { q, s, group } if *group == k => {
                let (xq, xs) = quant.rows(x, k);
                Product { x: Int8 { q: xq, s: xs }, w: Int8 { q, s }, bias, k }.run(y);
            }
            Weights::I8 { q, s, group } => {
                let (xq, xs) = quant.rows(x, k);
                let groups = k / group;
                self.each(y, |r, j| {
                    dot_i8(&xq[r * k..][..k], &q[j * k..][..k], &s[j * groups..][..groups], *group) * xs[r] + b(j)
                });
            }
            Weights::Q4 { p, s, group } => {
                let (xq, xs) = quant.rows(x, k);
                let groups = k / group;
                self.each(y, |r, j| {
                    dot_q4(&xq[r * k..][..k], &p[j * k / 2..][..k / 2], &s[j * groups..][..groups], *group) * xs[r]
                        + b(j)
                });
            }
        }
    }

    fn each(&self, y: &mut [f32], out: impl Fn(usize, usize) -> f32 + Sync) {
        let n = self.n;
        if y.len() == n {
            y.par_chunks_mut(GEMM_COLS)
                .enumerate()
                .for_each(|(c, ys)| ys.iter_mut().zip(c * GEMM_COLS..).for_each(|(y, j)| *y = out(0, j)));
        } else {
            y.par_chunks_mut(GEMM_ROWS * n).enumerate().for_each(|(b, block)| {
                (0..n).for_each(|j| {
                    block.chunks_exact_mut(n).zip(b * GEMM_ROWS..).for_each(|(row, r)| row[j] = out(r, j));
                });
            });
        }
    }

    pub fn add_row(&self, j: usize, out: &mut [f32]) {
        let k = self.k;
        match &self.w {
            Weights::F32(w) => out.iter_mut().zip(&w[j * k..][..k]).for_each(|(o, w)| *o += w),
            Weights::F16(w) => out.iter_mut().zip(&w[j * k..][..k]).for_each(|(o, w)| *o += w.to_f32()),
            Weights::I8 { q, s, group } => out
                .chunks_mut(*group)
                .zip(q[j * k..][..k].chunks(*group).zip(&s[j * k / group..]))
                .for_each(|(o, (q, s))| o.iter_mut().zip(q).for_each(|(o, &q)| *o += f32::from(q) * s)),
            Weights::Q4 { p, s, group } => out
                .chunks_mut(*group)
                .zip(p[j * k / 2..][..k / 2].chunks(group / 2).zip(&s[j * k / group..]))
                .for_each(|(o, (p, s))| {
                    let s = s.to_f32();
                    o.as_chunks_mut::<2>().0.iter_mut().zip(p).for_each(|([lo, hi], &b)| {
                        *lo += f32::from(low(b)) * s;
                        *hi += f32::from(high(b)) * s;
                    });
                }),
        }
    }
}

impl<'a> Linear<'a> {
    pub fn per_channel(&self) -> Option<(Int8<'a>, &'a [f32])> {
        self.w.per_channel().map(|w| (w, self.b))
    }

    pub fn load(t: &Tensors<'a>, prefix: Name, n: usize, k: usize) -> Result<Self> {
        Ok(Self { w: Mat::load(t, name!("{prefix}.w"), n, k)?, b: t.f32s(name!("{prefix}.b"), n)? })
    }

    pub fn apply(&self, x: &[f32], y: &mut [f32], quant: &mut Quant<'_>) {
        self.w.apply(Some(self.b), x, y, quant);
    }
}

fn dot_f16(x: &[f32], w: &[f16]) -> f32 {
    x.chunks(64)
        .zip(w.chunks(64))
        .map(|(x, w)| {
            let mut wide = [0.0; 64];
            let wide = &mut wide[..w.len()];
            w.convert_to_f32_slice(wide);
            dot(x, wide)
        })
        .sum()
}

fn dot_i8(x: &[i8], w: &[i8], s: &[f32], group: usize) -> f32 {
    x.chunks_exact(group)
        .zip(w.chunks_exact(group))
        .zip(s)
        .map(|((x, w), s)| x.iter().zip(w).map(|(&x, &w)| i32::from(x) * i32::from(w)).sum::<i32>() as f32 * s)
        .sum()
}

fn dot_q4(x: &[i8], p: &[u8], s: &[f16], group: usize) -> f32 {
    x.chunks_exact(group)
        .zip(p.chunks_exact(group / 2))
        .zip(s)
        .map(|((x, p), s)| {
            let int: i32 = x
                .as_chunks::<2>()
                .0
                .iter()
                .zip(p)
                .map(|(&[a, b], &byte)| i32::from(a) * i32::from(low(byte)) + i32::from(b) * i32::from(high(byte)))
                .sum();
            int as f32 * s.to_f32()
        })
        .sum()
}

pub fn unpack_int4(m: &Int4<'_>, q: &mut [i8], s: &mut [f32]) -> Result<()> {
    let scales: &[f16] = cast(m.scales)?;
    let groups = m.k / m.group;
    q.chunks_exact_mut(m.k)
        .zip(s.iter_mut())
        .zip(m.packed.chunks_exact(m.k / 2).zip(scales.chunks_exact(groups)))
        .for_each(|((q, s), (p, g))| {
            *s = if m.group == m.k { nibbles(p, g[0], q) } else { int4_row(p, g, m.group, q) / 127.0 }
        });
    Ok(())
}

fn nibbles(p: &[u8], scale: f16, q: &mut [i8]) -> f32 {
    q.as_chunks_mut::<2>().0.iter_mut().zip(p).for_each(|([lo, hi], &b)| (*lo, *hi) = (low(b), high(b)));
    scale.to_f32()
}

fn int4_row(p: &[u8], scales: &[f16], group: usize, q: &mut [i8]) -> f32 {
    let amax = p.chunks_exact(group / 2).zip(scales).fold(0.0_f32, |amax, (p, s)| {
        let top = p.iter().map(|&b| low(b).unsigned_abs().max(high(b).unsigned_abs())).max().unwrap_or(0);
        let v = (f32::from(top) * s.to_f32()).abs();
        if v > amax { v } else { amax }
    });
    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    q.chunks_exact_mut(group).zip(p.chunks_exact(group / 2).zip(scales)).for_each(|(q, (p, s))| {
        let s = s.to_f32();
        let lut: [i8; 16] = std::array::from_fn(|u| {
            let v = f32::from(low(u as u8)) * s * inv;
            v.round_ties_even().clamp(-127.0, 127.0) as i8
        });
        q.as_chunks_mut::<2>().0.iter_mut().zip(p).for_each(|([lo, hi], &b)| {
            *lo = lut[usize::from(b & 15)];
            *hi = lut[usize::from(b >> 4)];
        });
    });
    amax
}

const fn low(b: u8) -> i8 {
    (b << 4).cast_signed() >> 4
}

const fn high(b: u8) -> i8 {
    b.cast_signed() >> 4
}

#[cfg(test)]
mod tests {
    use super::{high, low};

    #[test]
    fn nibbles_are_sign_extended() {
        assert_eq!((low(0x8F), high(0x8F)), (-1, -8));
        assert_eq!((low(0x07), high(0x70)), (7, 7));
    }
}
