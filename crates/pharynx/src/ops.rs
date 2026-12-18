use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};
use rayon::slice::{ParallelSlice, ParallelSliceMut};

const LANES: usize = 8;
const GRAIN: usize = 1 << 14;

#[inline]
pub fn fma(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_feature = "fma", target_arch = "aarch64")) { a.mul_add(b, c) } else { a * b + c }
}

pub fn fexp(x: f32) -> f32 {
    let x = if x > -87.0 { x } else { -87.0 };
    let x = if x < 88.0 { x } else { 88.0 };
    let nf = fma(x, std::f32::consts::LOG2_E, if x >= 0.0 { 0.5 } else { -0.5 }).trunc();
    let r = fma(nf, 2.121_944_4e-4, fma(-nf, 0.693_359_4, x));
    let p = [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 0.5]
        .iter()
        .fold(1.987_569_1e-4, |p, &c| fma(p, r, c));
    (fma(p * r, r, r) + 1.0) * f32::from_bits((nf + 127.0 + 8_388_608.0).to_bits() << 23)
}

pub fn sum_by(a: &[f32], f: impl Fn(f32) -> f32) -> f32 {
    let (chunks, tail) = a.as_chunks::<LANES>();
    let lanes = chunks.iter().fold([0.0; LANES], |mut acc, c| {
        acc.iter_mut().zip(c).for_each(|(s, &v)| *s += f(v));
        acc
    });
    lanes.iter().sum::<f32>() + tail.iter().map(|&v| f(v)).sum::<f32>()
}

pub fn max_by(a: &[f32], init: f32, f: impl Fn(f32) -> f32) -> f32 {
    let pick = |m: f32, v: f32| if v > m { v } else { m };
    let (chunks, tail) = a.as_chunks::<LANES>();
    let lanes = chunks.iter().fold([init; LANES], |mut acc, c| {
        acc.iter_mut().zip(c).for_each(|(m, &v)| *m = pick(*m, f(v)));
        acc
    });
    lanes.into_iter().chain(tail.iter().map(|&v| f(v))).fold(init, pick)
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let ((ac, at), (bc, bt)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    let lanes = ac.iter().zip(bc).fold([0.0; LANES], |mut acc, (x, y)| {
        acc.iter_mut().zip(x.iter().zip(y)).for_each(|(s, (x, y))| *s += x * y);
        acc
    });
    lanes.iter().sum::<f32>() + at.iter().zip(bt).map(|(x, y)| x * y).sum::<f32>()
}

pub fn argmax(row: &[f32]) -> usize {
    row.iter().enumerate().skip(1).fold(0, |best, (i, &v)| if v > row[best] { i } else { best })
}

pub fn add(x: &mut [f32], y: &[f32]) {
    debug_assert_eq!(x.len(), y.len());
    x.par_chunks_mut(GRAIN).zip(y.par_chunks(GRAIN)).for_each(|(x, y)| x.iter_mut().zip(y).for_each(|(x, y)| *x += y));
}

pub fn relu(x: &mut [f32]) {
    x.par_chunks_mut(GRAIN).for_each(|c| c.iter_mut().for_each(|v| *v = v.max(0.0)));
}

pub fn silu(x: &mut [f32]) {
    x.par_chunks_mut(GRAIN).for_each(silu_serial);
}

pub fn silu_serial(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v /= 1.0 + fexp(-*v);
    }
}

pub fn glu(x: &[f32], d: usize, out: &mut [f32]) {
    debug_assert_eq!(x.len(), 2 * out.len());
    out.par_chunks_mut(d).zip(x.par_chunks(2 * d)).for_each(|(o, r)| {
        let (a, g) = r.split_at(d);
        o.iter_mut().zip(a.iter().zip(g)).for_each(|(o, (a, g))| *o = a / (1.0 + fexp(-g)));
    });
}

fn exp_shifted(a: &mut [f32]) -> f32 {
    let max = max_by(a, f32::NEG_INFINITY, |v| v);
    for v in a.iter_mut() {
        *v = fexp(*v - max);
    }
    1.0 / sum_by(a, |v| v)
}

pub fn softmax(a: &mut [f32]) {
    let inv = exp_shifted(a);
    for v in a.iter_mut() {
        *v *= inv;
    }
}

pub fn softmax_quantized(a: &mut [f32], q: &mut [i8]) -> f32 {
    let inv = exp_shifted(a);
    let (level_inv, scale) = range(inv);
    let (head, tail) = q.split_at_mut(a.len());
    head.iter_mut().zip(&*a).for_each(|(q, &v)| *q = level(v * inv, level_inv));
    tail.fill(0);
    scale
}

pub fn dwconv_row(x: &[f32], w: &[f32], b: &[f32], pad: usize, t: usize, o: &mut [f32]) {
    let c = b.len();
    let frames = x.len() / c;
    o.copy_from_slice(b);
    w.chunks_exact(c)
        .enumerate()
        .filter_map(|(j, wj)| (t + j).checked_sub(pad).filter(|&s| s < frames).map(|s| (wj, &x[s * c..][..c])))
        .for_each(|(wj, xs)| o.iter_mut().zip(wj.iter().zip(xs)).for_each(|(o, (w, x))| *o += w * x));
}

pub fn layer_norm(x: &[f32], d: usize, affine: Option<(&[f32], &[f32])>, out: &mut [f32]) {
    debug_assert_eq!(x.len() % d, 0);
    out.par_chunks_mut(d).zip(x.par_chunks(d)).for_each(|(o, r)| norm_row(r, affine, o));
}

pub fn layer_norm_quantized(
    x: &[f32],
    d: usize,
    affine: Option<(&[f32], &[f32])>,
    out: &mut [f32],
    q: &mut [i8],
    s: &mut [f32],
) {
    out.par_chunks_mut(d).zip(x.par_chunks(d)).zip(q.par_chunks_mut(d).zip(s.par_iter_mut())).for_each(
        |((o, r), (q, s))| {
            norm_row(r, affine, o);
            *s = quantize(o, q);
        },
    );
}

pub fn norm_row(r: &[f32], affine: Option<(&[f32], &[f32])>, o: &mut [f32]) {
    let n = r.len() as f32;
    let mean = sum_by(r, |v| v) / n;
    let inv = 1.0 / (sum_by(r, |v| (v - mean) * (v - mean)) / n + 1e-5).sqrt();
    match affine {
        Some((g, b)) => {
            o.iter_mut().zip(r).zip(g.iter().zip(b)).for_each(|((o, v), (g, b))| *o = (v - mean) * inv * g + b);
        }
        None => o.iter_mut().zip(r).for_each(|(o, v)| *o = (v - mean) * inv),
    }
}

fn level(v: f32, inv: f32) -> i8 {
    (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8
}

fn range(max: f32) -> (f32, f32) {
    (if max > 0.0 { 127.0 / max } else { 0.0 }, max / 127.0)
}

pub fn quantize(x: &[f32], q: &mut [i8]) -> f32 {
    let (inv, scale) = range(max_by(x, 0.0, f32::abs));
    q.iter_mut().zip(x).for_each(|(q, &v)| *q = level(v, inv));
    scale
}

pub fn quantize_from<I: Iterator<Item = f32>>(x: impl Fn() -> I, q: &mut [i8]) -> f32 {
    let (inv, scale) = range(x().fold(0.0_f32, |m, v| m.max(v.abs())));
    let mut q = q.iter_mut();
    q.by_ref().zip(x()).for_each(|(q, v)| *q = level(v, inv));
    q.for_each(|q| *q = 0);
    scale
}

pub fn quantize_rows(x: &[f32], k: usize, q: &mut [i8], scales: &mut [f32]) {
    q.par_chunks_mut(k).zip(scales.par_iter_mut()).zip(x.par_chunks(k)).for_each(|((q, s), x)| *s = quantize(x, q));
}

#[cfg(test)]
mod tests {
    use super::{argmax, dot, fexp, quantize, softmax};

    #[test]
    fn fexp_tracks_std_exp() {
        (-800..=800).map(|i| i as f32 / 10.0).for_each(|x| assert!((fexp(x) / x.exp() - 1.0).abs() < 1e-6, "{x}"));
        assert!((fexp(f32::NAN) - (-87.0_f32).exp()).abs() < 1e-40);
    }

    #[test]
    fn dot_matches_naive_sum() {
        let a: [f32; 19] = std::array::from_fn(|i| i as f32 * 0.5 - 3.0);
        assert!((dot(&a, &a) - a.iter().map(|v| v * v).sum::<f32>()).abs() < 1e-4);
    }

    #[test]
    fn quantize_rounds_half_to_even_and_clamps() {
        let mut q = [0i8; 4];
        let scale = quantize(&[127.0, -127.0, 0.5, 1.5], &mut q);
        assert_eq!((q, scale), ([127, -127, 0, 2], 1.0));
    }

    #[test]
    fn softmax_sums_to_one_and_argmax_takes_first() {
        let mut a = [1.0, 3.0, 3.0, -2.0];
        assert_eq!(argmax(&a), 1);
        softmax(&mut a);
        assert!((a.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }
}

#[cfg(test)]
mod fused {
    use super::{quantize, softmax, softmax_quantized};

    #[test]
    fn softmax_quantized_equals_softmax_then_quantize() {
        let row = || (0..37).map(|i| ((i * 29) % 17) as f32 * 0.7 - 5.0).collect::<Vec<_>>();
        let (mut a, mut b) = (row(), row());
        let (mut qa, mut qb) = (vec![0i8; 48], vec![0i8; 48]);
        softmax(&mut a);
        a.resize(48, 0.0);
        let want = quantize(&a, &mut qa);
        assert_eq!(softmax_quantized(&mut b, &mut qb), want);
        assert_eq!(qa, qb);
    }
}
