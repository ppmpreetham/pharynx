use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

use crate::config::{N_MEL, SUB_CHUNK as CH};
use crate::error::Result;
use crate::file::{Name, Tensors};
use crate::matrix::{Linear, Quant};
use crate::ops::relu;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Padding {
    Symmetric,
    Causal,
}

impl Padding {
    const fn left(self) -> usize {
        match self {
            Self::Symmetric => 1,
            Self::Causal => 2,
        }
    }

    pub const fn halve(self, n: usize) -> usize {
        match self {
            Self::Symmetric => (n - 1) / 2 + 1,
            Self::Causal => n / 2 + 1,
        }
    }

    fn taps(self, o: usize, n: usize) -> impl Iterator<Item = (usize, usize)> {
        let left = self.left();
        (0..3).filter_map(move |k| (2 * o + k).checked_sub(left).filter(|&i| i < n).map(|i| (k, i)))
    }
}

pub struct Mel<'m> {
    pub rows: &'m [f32],
    pub first: usize,
    pub total: usize,
}

impl Mel<'_> {
    fn row(&self, g: usize) -> &[f32] {
        &self.rows[(g - self.first) * N_MEL..][..N_MEL]
    }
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
    padding: Padding,
    freq: [usize; 4],
    conv0: Kernel3<'a>,
    kind: Kind<'a>,
    out: Linear<'a>,
}

impl<'a> Subsampler<'a> {
    pub fn load(t: &Tensors<'a>, dw_channels: Option<usize>, d: usize, padding: Padding) -> Result<Self> {
        let c = dw_channels.unwrap_or(d);
        let f1 = padding.halve(N_MEL);
        let freq = [N_MEL, f1, padding.halve(f1), padding.halve(padding.halve(f1))];
        let kernel =
            |w: Name, b: Name| -> Result<Kernel3<'a>> { Ok(Kernel3 { w: t.f32s(w, 9 * c)?, b: t.f32s(b, c)? }) };
        let stage = |i: usize| -> Result<DwStage<'a>> {
            Ok(DwStage {
                dw: kernel(name!("sub.dw{i}.w"), name!("sub.dw{i}.b"))?,
                pw: Linear::load(t, name!("sub.pw{i}"), c, c)?,
            })
        };
        let (kind, width) = match dw_channels {
            None => (Kind::Striding { conv2: Linear::load(t, name!("sub.conv2"), d, 9 * d)? }, freq[2] * d),
            Some(_) => (Kind::DwStriding { stages: [stage(2)?, stage(3)?] }, freq[3] * c),
        };
        Ok(Self {
            channels: c,
            padding,
            freq,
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
        let p = self.padding;
        match self.kind {
            Kind::Striding { .. } => p.halve(p.halve(mel)),
            Kind::DwStriding { .. } => p.halve(p.halve(p.halve(mel))),
        }
    }

    pub const fn ready(&self, mel: usize) -> usize {
        match self.kind {
            Kind::Striding { .. } => mel.div_ceil(4),
            Kind::DwStriding { .. } => mel.div_ceil(8),
        }
    }

    pub const fn factor(&self) -> usize {
        match self.kind {
            Kind::Striding { .. } => 4,
            Kind::DwStriding { .. } => 8,
        }
    }

    pub const fn lookback(&self) -> usize {
        match self.kind {
            Kind::Striding { .. } => 6,
            Kind::DwStriding { .. } => 14,
        }
    }

    pub const fn scratch(&self) -> usize {
        let c = self.channels;
        let [_, f1, f2, f3] = self.freq;
        match self.kind {
            Kind::Striding { .. } => (2 * CH + 1) * f1 * c + CH * f2 * 9 * c + CH * f2 * c,
            Kind::DwStriding { .. } => (4 * CH + 3) * f1 * c + 2 * (2 * CH + 1) * f2 * c + 2 * CH * f3 * c,
        }
    }

    pub const fn quant(&self) -> usize {
        match self.kind {
            Kind::Striding { .. } => CH * self.freq[2] * 9 * self.channels,
            Kind::DwStriding { .. } => (2 * CH + 1) * self.freq[2] * self.channels,
        }
    }

    pub fn run(&self, mel: &[f32], x: &mut [f32], scratch: &mut [f32], quant: &mut Quant<'_>) {
        let total = mel.len() / N_MEL;
        self.range(&Mel { rows: mel, first: 0, total }, 0, x, scratch, quant);
    }

    pub fn range(&self, mel: &Mel<'_>, t0: usize, x: &mut [f32], scratch: &mut [f32], quant: &mut Quant<'_>) {
        match &self.kind {
            Kind::Striding { conv2 } => self.striding(conv2, mel, t0, x, scratch, quant),
            Kind::DwStriding { stages } => self.dw_striding(stages, mel, t0, x, scratch, quant),
        }
    }

    fn striding(
        &self,
        conv2: &Linear<'_>,
        mel: &Mel<'_>,
        first: usize,
        x: &mut [f32],
        scratch: &mut [f32],
        quant: &mut Quant<'_>,
    ) {
        let (c, p, [_, f1, f2, _]) = (self.channels, self.padding, self.freq);
        let (left, t1) = (p.left(), p.halve(mel.total));
        let (a1, rest) = scratch.split_at_mut((2 * CH + 1) * f1 * c);
        let (col, a2) = rest.split_at_mut(CH * f2 * 9 * c);
        x.chunks_mut(CH * self.out.w.n).enumerate().for_each(|(chunk, x)| {
            let (t0, nt) = (first + chunk * CH, x.len() / self.out.w.n);
            let a1 = &mut a1[..(2 * nt + 1) * f1 * c];
            self.conv0_rows(mel, 2 * t0, left, a1);
            let (col, a2) = (&mut col[..nt * f2 * 9 * c], &mut a2[..nt * f2 * c]);
            col.par_chunks_mut(9 * c).enumerate().for_each(|(i, dst)| {
                let (t, f) = (i / f2, i % f2);
                dst.chunks_exact_mut(c).enumerate().for_each(|(tap, d)| {
                    let (kh, kw) = (tap / 3, tap % 3);
                    let time = (2 * (t0 + t) + kh).checked_sub(left).filter(|&r| r < t1);
                    match time.zip((2 * f + kw).checked_sub(left).filter(|&r| r < f1)) {
                        Some((_, fi)) => d.copy_from_slice(&a1[((2 * t + kh) * f1 + fi) * c..][..c]),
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
        mel: &Mel<'_>,
        first: usize,
        x: &mut [f32],
        scratch: &mut [f32],
        quant: &mut Quant<'_>,
    ) {
        let (c, p, [_, f1, f2, f3]) = (self.channels, self.padding, self.freq);
        let (left, t2) = (p.left(), p.halve(p.halve(mel.total)));
        let (a1, rest) = scratch.split_at_mut((4 * CH + 3) * f1 * c);
        let (d2, rest) = rest.split_at_mut((2 * CH + 1) * f2 * c);
        let (p2, rest) = rest.split_at_mut((2 * CH + 1) * f2 * c);
        let (d3, p3) = rest.split_at_mut(CH * f3 * c);
        x.chunks_mut(CH * self.out.w.n).enumerate().for_each(|(chunk, x)| {
            let (t0, nt) = (first + chunk * CH, x.len() / self.out.w.n);
            let n2 = 2 * nt + 1;
            let a1 = &mut a1[..(2 * n2 + 1) * f1 * c];
            self.conv0_rows(mel, 4 * t0, left * 3, a1);
            let inside = |i: usize| row_at(i, 2 * t0, left, t2).is_some();
            let (d2, p2) = (&mut d2[..n2 * f2 * c], &mut p2[..n2 * f2 * c]);
            depthwise(&s2.dw, p, a1, f1, f2, d2, inside);
            s2.pw.apply(d2, p2, quant);
            relu(p2);
            p2.chunks_exact_mut(f2 * c).enumerate().filter(|&(i, _)| !inside(i)).for_each(|(_, r)| r.fill(0.0));
            let (d3, p3) = (&mut d3[..nt * f3 * c], &mut p3[..nt * f3 * c]);
            depthwise(&s3.dw, p, p2, f2, f3, d3, |_| true);
            s3.pw.apply(d3, p3, quant);
            relu(p3);
            self.out.apply(p3, x, quant);
        });
    }

    fn conv0_rows(&self, mel: &Mel<'_>, start: usize, shift: usize, rows: &mut [f32]) {
        let (c, p, f1) = (self.channels, self.padding, self.freq[1]);
        let Kernel3 { w, b } = self.conv0;
        rows.par_chunks_mut(f1 * c).enumerate().for_each(|(i, row)| {
            let Some(t) = row_at(i, start, shift, p.halve(mel.total)) else {
                return row.fill(0.0);
            };
            row.chunks_exact_mut(c).enumerate().for_each(|(f, o)| {
                o.copy_from_slice(b);
                p.taps(t, mel.total).for_each(|(kh, ti)| {
                    let line = mel.row(ti);
                    p.taps(f, N_MEL).for_each(|(kw, fi)| {
                        let v = line[fi];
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

fn depthwise(
    k: &Kernel3<'_>,
    p: Padding,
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
                p.taps(f, fi).for_each(|(kw, x)| {
                    let (x, w) = (&input[(kh * fi + x) * c..][..c], &k.w[(kh * 3 + kw) * c..][..c]);
                    o.iter_mut().zip(x.iter().zip(w)).for_each(|(o, (x, w))| *o += w * x);
                });
            });
        });
    });
}
