use std::ops::Range;

use crate::config::SAMPLE_RATE;

const FRAME: usize = 320;
const WINDOW: usize = 15;

pub struct Spans<'x> {
    audio: &'x [f32],
    max_frames: usize,
    next: Option<usize>,
}

#[must_use]
pub fn spans(audio: &[f32], max_seconds: f32) -> Spans<'_> {
    let max_frames = (max_seconds.max(2.0) * (SAMPLE_RATE / FRAME) as f32) as usize;
    Spans { audio, max_frames, next: Some(0) }
}

impl Spans<'_> {
    fn quietest(&self, f0: usize) -> usize {
        let frames = self.audio.len() / FRAME;
        let (lo, hi) = (f0 + self.max_frames * 3 / 5, (f0 + self.max_frames).min(frames));
        let mut ring = [0.0; WINDOW];
        let (mut sum, mut best) = (0.0, (f32::INFINITY, hi));
        ((lo + 1).saturating_sub(WINDOW).max(f0)..hi).enumerate().for_each(|(i, f)| {
            let e = self.audio[f * FRAME..][..FRAME].iter().map(|v| v * v).sum::<f32>() / FRAME as f32;
            sum += e - ring[i % WINDOW];
            ring[i % WINDOW] = e;
            if f >= lo && i + 1 >= WINDOW && sum <= best.0 {
                best = (sum, f - WINDOW / 2);
            }
        });
        if best.1 > f0 { best.1 } else { hi }
    }
}

impl Iterator for Spans<'_> {
    type Item = Range<usize>;

    fn next(&mut self) -> Option<Range<usize>> {
        let f0 = self.next.take()?;
        let start = f0 * FRAME;
        if start >= self.audio.len() {
            return None;
        }
        if self.audio.len() - start <= self.max_frames * FRAME {
            return Some(start..self.audio.len());
        }
        let cut = self.quietest(f0);
        self.next = Some(cut);
        Some(start..cut * FRAME)
    }
}

#[cfg(test)]
mod tests {
    use super::spans;

    #[test]
    fn chunks_cover_the_audio_once_and_cut_in_silence() {
        let mut audio = vec![0.5_f32; 16_000 * 9];
        audio[16_000 * 3..16_000 * 4].fill(0.0);
        let mut end = 0;
        spans(&audio, 4.0).for_each(|r| {
            assert_eq!(r.start, end);
            assert!(r.len() <= 4 * 16_000);
            end = r.end;
        });
        assert_eq!(end, audio.len());
        assert!((16_000 * 3..16_000 * 4).contains(&spans(&audio, 4.0).next().unwrap().end));
    }
}
