use std::array::from_fn;
use std::f64::consts::PI;

use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

use crate::config::{HOP, N_BIN, N_FFT, N_MEL, WIN};
use crate::error::Result;
use crate::file::Tensors;

const HALF: usize = N_FFT / 2;
const PAD: usize = N_FFT / 2;
const OFFSET: usize = (N_FFT - WIN) / 2;
const PREEMPHASIS: f32 = 0.97;
const LOG_GUARD: f32 = 5.960_464_5e-8;
const _: () = assert!(HALF == 1 << u8::BITS, "bit reversal works on u8 indices");

pub struct Frontend<'a> {
    window: &'a [f32],
    filters: &'a [f32],
    bands: [(usize, usize); N_MEL],
    fft: Fft,
    normalize: bool,
}

pub struct Samples<'s> {
    pub audio: &'s [f32],
    pub first: usize,
    pub total: usize,
}

impl<'a> Frontend<'a> {
    pub fn load(t: &Tensors<'a>, normalize: bool) -> Result<Self> {
        let window = t.f32s(name!("fe.window"), WIN)?;
        let filters = t.f32s(name!("fe.fb"), N_MEL * N_BIN)?;
        let mut bands = [(0, 0); N_MEL];
        bands.iter_mut().zip(filters.as_chunks::<N_BIN>().0).for_each(|(band, f)| {
            let nonzero = |w: &f32| w.abs() > 0.0;
            *band = f.iter().position(nonzero).zip(f.iter().rposition(nonzero)).map_or((0, 0), |(lo, hi)| (lo, hi + 1));
        });
        Ok(Self { window, filters, bands, fft: Fft::new(), normalize })
    }

    pub const fn frames(samples: usize) -> usize {
        if samples < 2 { 0 } else { samples / HOP + 1 }
    }

    pub const fn ready(samples: usize) -> usize {
        if samples < PAD - OFFSET { 0 } else { (samples - (PAD - OFFSET)) / HOP + 1 }
    }

    pub const fn reach() -> usize {
        PAD - OFFSET + 1
    }

    pub fn compute(&self, audio: &[f32], mel: &mut [f32]) {
        debug_assert_eq!(mel.len(), Self::frames(audio.len()) * N_MEL);
        let samples = Samples { audio, first: 0, total: audio.len() };
        mel.par_chunks_mut(N_MEL).enumerate().for_each(|(t, row)| self.frame(&samples, t, row));
        if self.normalize {
            normalize(mel);
        }
    }

    pub fn frames_into(&self, samples: &Samples<'_>, t0: usize, mel: &mut [f32]) {
        mel.par_chunks_mut(N_MEL).enumerate().for_each(|(t, row)| self.frame(samples, t0 + t, row));
    }

    fn frame(&self, samples: &Samples<'_>, t: usize, row: &mut [f32]) {
        let mut frame = [0.0; N_FFT];
        frame[OFFSET..][..WIN]
            .iter_mut()
            .zip(self.window)
            .zip(t * HOP + OFFSET..)
            .for_each(|((f, w), p)| *f = emphasized(samples, p) * w);
        let power = self.fft.power(&frame);
        row.iter_mut().zip(&self.bands).zip(self.filters.as_chunks::<N_BIN>().0).for_each(|((m, &(lo, hi)), f)| {
            *m = (f[lo..hi].iter().zip(&power[lo..hi]).map(|(w, p)| w * p).sum::<f32>() + LOG_GUARD).ln();
        });
    }
}

fn emphasized(s: &Samples<'_>, p: usize) -> f32 {
    let last = s.total - 1;
    let j = match p.checked_sub(PAD) {
        None => (PAD - p).min(last),
        Some(j) if j > last => (2 * last).saturating_sub(j),
        Some(j) => j,
    };
    let x = |i: usize| s.audio[i - s.first];
    if j == 0 { x(0) } else { x(j) - PREEMPHASIS * x(j - 1) }
}

fn normalize(mel: &mut [f32]) {
    let frames = mel.len() / N_MEL;
    let (n, dof) = (frames as f64, frames.max(2) as f64 - 1.0);
    (0..N_MEL).for_each(|m| {
        let column = || mel.iter().skip(m).step_by(N_MEL).map(|&v| f64::from(v));
        let mean = column().sum::<f64>() / n;
        let var = column().map(|v| (v - mean) * (v - mean)).sum::<f64>();
        let sd = f64::from((var / dof).sqrt() as f32 + 1e-5);
        mel.iter_mut().skip(m).step_by(N_MEL).for_each(|v| *v = ((f64::from(*v) - mean) / sd) as f32);
    });
}

struct Fft {
    twiddle: [(f32, f32); HALF / 2],
    rotate: [(f32, f32); HALF + 1],
}

impl Fft {
    fn new() -> Self {
        let unit = |i: usize, n: usize| {
            let a = 2.0 * PI * i as f64 / n as f64;
            (a.cos() as f32, -a.sin() as f32)
        };
        Self { twiddle: from_fn(|i| unit(i, HALF)), rotate: from_fn(|k| unit(k, N_FFT)) }
    }

    fn power(&self, x: &[f32; N_FFT]) -> [f32; N_BIN] {
        let mut re: [f32; HALF] = from_fn(|n| x[2 * n]);
        let mut im: [f32; HALF] = from_fn(|n| x[2 * n + 1]);
        self.transform(&mut re, &mut im);
        from_fn(|k| {
            let (a, b) = (k % HALF, (HALF - k) % HALF);
            let (er, ei) = (f32::midpoint(re[a], re[b]), 0.5 * (im[a] - im[b]));
            let (or, oi) = (f32::midpoint(im[a], im[b]), -0.5 * (re[a] - re[b]));
            let (c, s) = self.rotate[k];
            let (xr, xi) = (er + c * or - s * oi, ei + c * oi + s * or);
            xr * xr + xi * xi
        })
    }

    fn transform(&self, re: &mut [f32; HALF], im: &mut [f32; HALF]) {
        (0..=u8::MAX).map(|i| (i, i.reverse_bits())).filter(|(i, j)| i < j).for_each(|(i, j)| {
            re.swap(i.into(), j.into());
            im.swap(i.into(), j.into());
        });
        (1..=HALF.ilog2()).map(|s| 1 << s).for_each(|len: usize| {
            let (half, step) = (len / 2, HALF / len);
            (0..HALF).step_by(len).for_each(|i| {
                (0..half).for_each(|k| {
                    let (wr, wi) = self.twiddle[k * step];
                    let (a, b) = (i + k, i + k + half);
                    let (xr, xi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                    (re[b], im[b]) = (re[a] - xr, im[a] - xi);
                    re[a] += xr;
                    im[a] += xi;
                });
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::{Fft, HALF, N_FFT};

    #[test]
    fn fft_power_matches_direct_dft() {
        let x: [f32; N_FFT] = std::array::from_fn(|n| ((n * 7 % 13) as f32 - 6.0) / 6.0);
        let power = Fft::new().power(&x);
        [0, 1, 37, HALF].into_iter().for_each(|k| {
            let (re, im) = x.iter().enumerate().fold((0.0_f64, 0.0_f64), |(re, im), (n, &v)| {
                let a = -2.0 * std::f64::consts::PI * (k * n) as f64 / N_FFT as f64;
                (re + f64::from(v) * a.cos(), im + f64::from(v) * a.sin())
            });
            let want = re * re + im * im;
            assert!((f64::from(power[k]) - want).abs() <= 1e-3 * want.max(1.0), "bin {k}");
        });
    }
}
