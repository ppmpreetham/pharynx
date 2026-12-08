use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

use crate::config::{N_MEL, SUB_CHUNK as CH};
use crate::error::Result;
use crate::file::{Name, Tensors};
use crate::matrix::{Linear, Quant};
use crate::ops::relu;

const F1: usize = halve(N_MEL);
const F2: usize = halve(F1);
const F3: usize = halve(F2);

pub const fn halve(n: usize) -> usize {
    (n - 1) / 2 + 1
}

struct Kernel3<'a> {
    w: &'a [f32],
    b: &'a [f32],
}

struct DwStage<'a> {
    dw: Kernel3<'a>,
    pw: Linear<'a>,
}

enum Kind<'a> {
    Striding { conv2: Linear<'a> },
    DwStriding { stages: [DwStage<'a>; 2] },
}

pub struct Subsampler<'a> {
    channels: usize,
    conv0: Kernel3<'a>,
    kind: Kind<'a>,
    out: Linear<'a>,
}

impl<'a> Subsampler<'a> {
    pub fn load(t: &Tensors<'a>, dw_channels: Option<usize>, d: usize) -> Result<Self> {
        let c = dw_channels.unwrap_or(d);
        let kernel =
            |w: Name, b: Name| -> Result<Kernel3<'a>> { Ok(Kernel3 { w: t.f32s(w, 9 * c)?, b: t.f32s(b, c)? }) };
        let stage = |i: usize| -> Result<DwStage<'a>> {
            Ok(DwStage {
                dw: kernel(name!("sub.dw{i}.w"), name!("sub.dw{i}.b"))?,
                pw: Linear::load(t, name!("sub.pw{i}"), c, c)?,
            })
        };
        let (kind, width) = match dw_channels {
            None => (Kind::Striding { conv2: Linear::load(t, name!("sub.conv2"), d, 9 * d)? }, F2 * d),
            Some(_) => (Kind::DwStriding { stages: [stage(2)?, stage(3)?] }, F3 * c),
        };
        Ok(Self {
            channels: c,
            conv0: kernel(name!("sub.conv0.w"), name!("sub.conv0.b"))?,
            kind,
            out: Linear::load(t, name!("sub.out"), d, width)?,
        })
    }

    pub const fn architecture(&self) -> &'static str {
        match self.kind {
            Kind::Striding { .. } => "conformer",
            Kind::DwStriding { .. } => "fastconformer",
        }
    }

    pub const fn frames(&self, mel: usize) -> usize {
        match self.kind {
            Kind::Striding { .. } => halve(halve(mel)),
            Kind::DwStriding { .. } => halve(halve(halve(mel))),
        }
    }

    pub const fn scratch(&self) -> usize {
        let c = self.channels;
        match self.kind {
            Kind::Striding { .. } => (2 * CH + 1) * F1 * c + CH * F2 * 9 * c + CH * F2 * c,
            Kind::DwStriding { .. } => (4 * CH + 3) * F1 * c + 2 * (2 * CH + 1) * F2 * c + 2 * CH * F3 * c,
        }
    }

    pub const fn quant(&self) -> usize {
        match self.kind {
            Kind::Striding { .. } => CH * F2 * 9 * self.channels,
            Kind::DwStriding { .. } => (2 * CH + 1) * F2 * self.channels,
        }
    }

    pub fn run(&self, mel: &[f32], x: &mut [f32], scratch: &mut [f32], quant: &mut Quant<'_>) {
        match &self.kind {
            Kind::Striding { conv2 } => self.striding(conv2, mel, x, scratch, quant),
            Kind::DwStriding { stages } => self.dw_striding(stages, mel, x, scratch, quant),
        }
    }

    fn striding(&self, conv2: &Linear<'_>, mel: &[f32], x: &mut [f32], scratch: &mut [f32], quant: &mut Quant<'_>) {
        let c = self.channels;
        let t1 = halve(mel.len() / N_MEL);
        let (a1, rest) = scratch.split_at_mut((2 * CH + 1) * F1 * c);
        let (col, a2) = rest.split_at_mut(CH * F2 * 9 * c);
        x.chunks_mut(CH * self.out.w.n).enumerate().for_each(|(chunk, x)| {
            let (t0, nt) = (chunk * CH, x.len() / self.out.w.n);
            let a1 = &mut a1[..(2 * nt + 1) * F1 * c];
            self.conv0_rows(mel, 2 * t0, 1, a1);
            let (col, a2) = (&mut col[..nt * F2 * 9 * c], &mut a2[..nt * F2 * c]);
            col.par_chunks_mut(9 * c).enumerate().for_each(|(i, dst)| {
                let (t, f) = (i / F2, i % F2);
                dst.chunks_exact_mut(c).enumerate().for_each(|(tap, d)| {
                    let (kh, kw) = (tap / 3, tap % 3);
                    let time = (2 * (t0 + t) + kh).checked_sub(1).filter(|&r| r < t1);
                    match time.zip((2 * f + kw).checked_sub(1).filter(|&r| r < F1)) {
                        Some((_, fi)) => d.copy_from_slice(&a1[((2 * t + kh) * F1 + fi) * c..][..c]),
                        None => d.fill(0.0),
                    }
                });
            });
            conv2.apply(col, a2, quant);
            relu(a2);
            self.out.apply(a2, x, quant);
        });
    }

    fn dw_striding(
        &self,
        [s2, s3]: &[DwStage<'_>; 2],
        mel: &[f32],
        x: &mut [f32],
        scratch: &mut [f32],
        quant: &mut Quant<'_>,
    ) {
        let c = self.channels;
        let t2 = halve(halve(mel.len() / N_MEL));
        let (a1, rest) = scratch.split_at_mut((4 * CH + 3) * F1 * c);
        let (d2, rest) = rest.split_at_mut((2 * CH + 1) * F2 * c);
        let (p2, rest) = rest.split_at_mut((2 * CH + 1) * F2 * c);
        let (d3, p3) = rest.split_at_mut(CH * F3 * c);
        x.chunks_mut(CH * self.out.w.n).enumerate().for_each(|(chunk, x)| {
            let (t0, nt) = (chunk * CH, x.len() / self.out.w.n);
            let n2 = 2 * nt + 1;
            let a1 = &mut a1[..(2 * n2 + 1) * F1 * c];
            self.conv0_rows(mel, 4 * t0, 3, a1);
            let inside = |i: usize| row_at(i, 2 * t0, 1, t2).is_some();
            let (d2, p2) = (&mut d2[..n2 * F2 * c], &mut p2[..n2 * F2 * c]);
            depthwise(&s2.dw, a1, F1, F2, d2, inside);
            s2.pw.apply(d2, p2, quant);
            relu(p2);
            p2.chunks_exact_mut(F2 * c).enumerate().filter(|&(i, _)| !inside(i)).for_each(|(_, r)| r.fill(0.0));
            let (d3, p3) = (&mut d3[..nt * F3 * c], &mut p3[..nt * F3 * c]);
            depthwise(&s3.dw, p2, F2, F3, d3, |_| true);
            s3.pw.apply(d3, p3, quant);
            relu(p3);
            self.out.apply(p3, x, quant);
        });
    }

    fn conv0_rows(&self, mel: &[f32], start: usize, shift: usize, rows: &mut [f32]) {
        let (c, frames) = (self.channels, mel.len() / N_MEL);
        let Kernel3 { w, b } = self.conv0;
        rows.par_chunks_mut(F1 * c).enumerate().for_each(|(i, row)| {
            let Some(t) = row_at(i, start, shift, halve(frames)) else {
                return row.fill(0.0);
            };
            row.chunks_exact_mut(c).enumerate().for_each(|(f, o)| {
                o.copy_from_slice(b);
                taps(t, frames).for_each(|(kh, ti)| {
                    taps(f, N_MEL).for_each(|(kw, fi)| {
                        let v = mel[ti * N_MEL + fi];
                        o.iter_mut().zip(&w[(kh * 3 + kw) * c..][..c]).for_each(|(o, w)| *o += w * v);
                    });
                });
                for v in o.iter_mut() {
                    *v = v.max(0.0);
                }
            });
        });
    }
}

fn row_at(i: usize, start: usize, shift: usize, len: usize) -> Option<usize> {
    (start + i).checked_sub(shift).filter(|&r| r < len)
}

fn taps(o: usize, n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..3).filter_map(move |k| (2 * o + k).checked_sub(1).filter(|&i| i < n).map(|i| (k, i)))
}

fn depthwise(
    k: &Kernel3<'_>,
    input: &[f32],
    fi: usize,
    fo: usize,
    out: &mut [f32],
    inside: impl Fn(usize) -> bool + Sync,
) {
    let c = k.b.len();
    out.par_chunks_mut(fo * c).enumerate().for_each(|(r, row)| {
        if !inside(r) {
            return row.fill(0.0);
        }
        let input = &input[2 * r * fi * c..][..3 * fi * c];
        row.chunks_exact_mut(c).enumerate().for_each(|(f, o)| {
            o.copy_from_slice(k.b);
            (0..3).for_each(|kh| {
                taps(f, fi).for_each(|(kw, x)| {
                    let (x, w) = (&input[(kh * fi + x) * c..][..c], &k.w[(kh * 3 + kw) * c..][..c]);
                    o.iter_mut().zip(x.iter().zip(w)).for_each(|(o, (x, w))| *o += w * x);
                });
            });
        });
    });
}
