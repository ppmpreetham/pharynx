use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

const PANEL: usize = 64;
const ROWS: usize = 2;
const COLS: usize = 4;
const TASKS_PER_THREAD: usize = 4;

#[derive(Clone, Copy)]
pub struct Int8<'a> {
    pub q: &'a [i8],
    pub s: &'a [f32],
}

impl Int8<'_> {
    pub fn rows(self, first: usize, count: usize, width: usize) -> Self {
        Self { q: &self.q[first * width..][..count * width], s: &self.s[first..][..count] }
    }
}

#[derive(Clone, Copy)]
pub struct Product<'a> {
    pub x: Int8<'a>,
    pub w: Int8<'a>,
    pub bias: Option<&'a [f32]>,
    pub k: usize,
}

impl<'a> Product<'a> {
    pub fn run(self, y: &mut [f32]) {
        let n = self.w.s.len();
        let m = y.len() / n;
        if m == 1 {
            y.par_chunks_mut(PANEL)
                .enumerate()
                .for_each(|(p, ys)| self.block((0, 1), (p * PANEL, p * PANEL + ys.len()), ys, n));
            return;
        }
        let per = m.div_ceil(rayon::current_num_threads() * TASKS_PER_THREAD).next_multiple_of(ROWS);
        y.par_chunks_mut(per * n)
            .enumerate()
            .for_each(|(b, ys)| self.block((b * per, b * per + ys.len() / n), (0, n), ys, n));
    }

    pub fn serial(self, y: &mut [f32]) {
        let n = self.w.s.len();
        self.block((0, y.len() / n), (0, n), y, n);
    }

    fn block(self, (r0, r1): (usize, usize), (c0, c1): (usize, usize), y: &mut [f32], ld: usize) {
        (c0..c1).step_by(PANEL).for_each(|p| {
            let cols = (p, (p + PANEL).min(c1));
            let pairs = r0 + (r1 - r0) / ROWS * ROWS;
            (r0..pairs).step_by(ROWS).for_each(|r| self.strip::<ROWS>(r, cols, y, (r0, c0, ld)));
            (pairs..r1).for_each(|r| self.strip::<1>(r, cols, y, (r0, c0, ld)));
        });
    }

    fn strip<const R: usize>(self, r: usize, (j0, j1): (usize, usize), y: &mut [f32], at: (usize, usize, usize)) {
        let quads = j0 + (j1 - j0) / COLS * COLS;
        (j0..quads)
            .step_by(COLS)
            .for_each(|j| self.store(r, j, tile::<R, COLS>(self.rows(self.x, r), self.rows(self.w, j), self.k), y, at));
        (quads..j1)
            .for_each(|j| self.store(r, j, tile::<R, 1>(self.rows(self.x, r), self.rows(self.w, j), self.k), y, at));
    }

    fn rows(self, m: Int8<'a>, first: usize) -> &'a [i8] {
        &m.q[first * self.k..]
    }

    fn store<const R: usize, const C: usize>(
        self,
        r: usize,
        j: usize,
        sums: [[i32; C]; R],
        y: &mut [f32],
        (r0, c0, ld): (usize, usize, usize),
    ) {
        let mut ws = [0.0; C];
        ws.copy_from_slice(&self.w.s[j..][..C]);
        let mut b = [0.0; C];
        if let Some(bias) = self.bias {
            b.copy_from_slice(&bias[j..][..C]);
        }
        sums.iter().enumerate().for_each(|(i, row)| {
            let xs = self.x.s[r + i];
            let v: [f32; C] = std::array::from_fn(|c| row[c] as f32 * ws[c] * xs + b[c]);
            y[(r + i - r0) * ld + j - c0..][..C].copy_from_slice(&v);
        });
    }
}

#[cfg(target_feature = "avx2")]
#[inline(always)]
fn tile<const R: usize, const C: usize>(x: &[i8], w: &[i8], k: usize) -> [[i32; C]; R] {
    use safe_arch::{
        abs_i8_m256i, add_horizontal_i32_m256i, add_i32_m128i, add_i32_m256i, cast_to_m128i_from_m256i,
        extract_m128i_m256i, load_unaligned_m128i, load_unaligned_m256i, m256i, mul_i16_horizontal_add_m256i,
        mul_u8i8_add_horizontal_saturating_m256i, set_splat_i16_m256i, sign_apply_i8_m256i, zero_extend_m128i,
    };
    use std::array::from_fn;

    fn tail(t: &[i8]) -> m256i {
        t.as_chunks::<16>()
            .0
            .first()
            .map_or_else(m256i::default, |t| zero_extend_m128i(load_unaligned_m128i(bytemuck::cast_ref(t))))
    }

    let ones = set_splat_i16_m256i(1);
    let mut acc = [[m256i::default(); C]; R];
    let xs: [_; R] = from_fn(|r| x[r * k..][..k].as_chunks::<32>());
    let ws: [_; C] = from_fn(|c| w[c * k..][..k].as_chunks::<32>());
    let mut step = |a: [m256i; R], b: [m256i; C]| {
        let ua = a.map(abs_i8_m256i);
        b.iter().enumerate().for_each(|(c, &b)| {
            acc.iter_mut().zip(ua.iter().zip(a)).for_each(|(acc, (&ua, a))| {
                acc[c] = add_i32_m256i(
                    acc[c],
                    mul_i16_horizontal_add_m256i(
                        mul_u8i8_add_horizontal_saturating_m256i(ua, sign_apply_i8_m256i(b, a)),
                        ones,
                    ),
                );
            });
        });
    };
    (0..k / 32).for_each(|i| {
        step(from_fn(|r| load_unaligned_m256i(&xs[r].0[i])), from_fn(|c| load_unaligned_m256i(&ws[c].0[i])));
    });
    if !k.is_multiple_of(32) {
        step(from_fn(|r| tail(xs[r].1)), from_fn(|c| tail(ws[c].1)));
    }
    acc.map(|row| {
        let mut sums = [0; C];
        let (quads, rest) = row.as_chunks::<4>();
        sums.as_chunks_mut::<4>().0.iter_mut().zip(quads).for_each(|(s, &[a, b, c, d])| {
            let t = add_horizontal_i32_m256i(add_horizontal_i32_m256i(a, b), add_horizontal_i32_m256i(c, d));
            *s = add_i32_m128i(cast_to_m128i_from_m256i(t), extract_m128i_m256i::<1>(t)).into();
        });
        sums[quads.len() * 4..].iter_mut().zip(rest).for_each(|(s, &v)| *s = <[i32; 8]>::from(v).iter().sum());
        sums
    })
}

#[cfg(not(target_feature = "avx2"))]
#[inline(always)]
fn tile<const R: usize, const C: usize>(x: &[i8], w: &[i8], k: usize) -> [[i32; C]; R] {
    std::array::from_fn(|r| {
        std::array::from_fn(|c| {
            x[r * k..][..k].iter().zip(&w[c * k..][..k]).map(|(&x, &w)| i32::from(x) * i32::from(w)).sum()
        })
    })
}

#[cfg(test)]
mod tests {
    use super::{Int8, Product};

    #[test]
    fn tiles_and_thread_splits_give_exact_sums() {
        let (m, n, k) = (7, 69, 48);
        let values =
            |len: usize, seed: usize| (0..len).map(|i| ((i * 37 + seed * 11) % 255) as i8 / 2).collect::<Vec<_>>();
        let (xq, wq) = (values(m * k, 1), values(n * k, 2));
        let (xs, ws, b) = (vec![0.5; m], vec![0.25; n], (0..n).map(|j| j as f32).collect::<Vec<_>>());
        let product = Product { x: Int8 { q: &xq, s: &xs }, w: Int8 { q: &wq, s: &ws }, bias: Some(&b), k };
        let mut y = vec![0.0; m * n];
        product.run(&mut y);
        (0..m).for_each(|r| {
            let mut row = vec![0.0; n];
            Product { x: Int8 { q: &xq[r * k..][..k], s: &xs[r..=r] }, ..product }.run(&mut row);
            (0..n).for_each(|j| {
                let sum: i32 = (0..k).map(|i| i32::from(xq[r * k + i]) * i32::from(wq[j * k + i])).sum();
                assert_eq!(y[r * n + j], sum as f32 * 0.25 * 0.5 + j as f32, "({r}, {j})");
                assert_eq!(row[j], y[r * n + j]);
            });
        });
    }
}
