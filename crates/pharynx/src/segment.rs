use crate::config::SAMPLE_RATE;

pub const FRAME: usize = 320;
const FRAME_MS: f64 = (FRAME * 1000) as f64 / SAMPLE_RATE as f64;

#[derive(Clone, Copy)]
pub struct Params {
    pub silence_ms: f64,
    pub max_seconds: f64,
    pub preroll_ms: f64,
    pub tail_ms: f64,
    pub min_speech_ms: f64,
    pub margin_db: f64,
    pub min_speech_db: f64,
    pub floor_window_s: f64,
    pub cut_search_s: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            silence_ms: 700.0,
            max_seconds: 20.0,
            preroll_ms: 300.0,
            tail_ms: 300.0,
            min_speech_ms: 120.0,
            margin_db: 10.0,
            min_speech_db: -55.0,
            floor_window_s: 8.0,
            cut_search_s: 2.0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum End {
    Silence,
    MaxLength,
    Flush,
}

pub struct Segment<'s> {
    pub audio: &'s [f32],
    pub start: usize,
    pub end: End,
}

pub struct Segmenter {
    silence: usize,
    max: usize,
    preroll: usize,
    tail: usize,
    min_speech: usize,
    cut_search: usize,
    margin_db: f64,
    min_speech_db: f64,
    history: Vec<f64>,
    sorted: Vec<f64>,
    head: usize,
    floor: f64,
    seen: usize,
    pending: [f32; FRAME],
    pending_len: usize,
    frames: Vec<f32>,
    levels: Vec<f64>,
    speech: Vec<bool>,
    start: usize,
    speech_count: usize,
    silence_run: usize,
    triggered: bool,
    version: usize,
}

fn frames_of(ms: f64, at_least: usize) -> usize {
    ((ms / FRAME_MS).round_ties_even() as usize).max(at_least)
}

fn pairwise_sum(a: &[f64]) -> f64 {
    match a.len() {
        n if n < 8 => a.iter().sum(),
        n if n <= 128 => {
            let (chunks, tail) = a.as_chunks::<8>();
            let r = chunks[1..].iter().fold(chunks[0], |mut r, c| {
                r.iter_mut().zip(c).for_each(|(r, v)| *r += v);
                r
            });
            tail.iter().fold(((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7])), |s, v| s + v)
        }
        n => {
            let half = n / 2 - (n / 2) % 8;
            pairwise_sum(&a[..half]) + pairwise_sum(&a[half..])
        }
    }
}

fn level(frame: &[f32]) -> f64 {
    let mut squares = [0.0; FRAME];
    squares.iter_mut().zip(frame).for_each(|(s, &v)| *s = f64::from(v) * f64::from(v));
    10.0 * (pairwise_sum(&squares) / FRAME as f64 + 1e-10).log10()
}

fn percentile(v: &mut [f64], q: f64) -> f64 {
    v.sort_unstable_by(f64::total_cmp);
    let n = v.len();
    let virt = n as f64 * (q / 100.0) - (q / 100.0);
    let below = (virt.floor() as usize).min(n - 1);
    let above = (below + 1).min(n - 1);
    let g = virt - virt.floor();
    let (a, b) = (v[below], v[above]);
    if g >= 0.5 { b - (b - a) * (1.0 - g) } else { a + (b - a) * g }
}

impl Segmenter {
    #[must_use]
    pub fn new(p: &Params) -> Self {
        let max = frames_of(p.max_seconds * 1000.0, 10);
        let history = frames_of(p.floor_window_s * 1000.0, 10);
        Self {
            silence: frames_of(p.silence_ms, 1),
            max,
            preroll: frames_of(p.preroll_ms, 1),
            tail: frames_of(p.tail_ms, 0),
            min_speech: frames_of(p.min_speech_ms, 1),
            cut_search: frames_of(p.cut_search_s * 1000.0, 1),
            margin_db: p.margin_db,
            min_speech_db: p.min_speech_db,
            history: Vec::with_capacity(history),
            sorted: Vec::with_capacity(history),
            head: 0,
            floor: -70.0,
            seen: 0,
            pending: [0.0; FRAME],
            pending_len: 0,
            frames: Vec::with_capacity((max + 1) * FRAME),
            levels: Vec::with_capacity(max + 1),
            speech: Vec::with_capacity(max + 1),
            start: 0,
            speech_count: 0,
            silence_run: 0,
            triggered: false,
            version: 0,
        }
    }

    #[must_use]
    pub const fn has_speech(&self) -> bool {
        self.triggered
    }

    #[must_use]
    pub const fn version(&self) -> usize {
        self.version
    }

    #[must_use]
    pub fn current(&self) -> Segment<'_> {
        Segment { audio: &self.frames, start: self.start, end: End::Flush }
    }

    pub fn feed(&mut self, mut x: &[f32], mut done: impl FnMut(Segment<'_>)) {
        if self.pending_len > 0 {
            let take = (FRAME - self.pending_len).min(x.len());
            self.pending[self.pending_len..][..take].copy_from_slice(&x[..take]);
            self.pending_len += take;
            x = &x[take..];
            if self.pending_len < FRAME {
                return;
            }
            self.pending_len = 0;
            let frame = self.pending;
            self.frame(&frame, &mut done);
        }
        let (frames, rest) = x.as_chunks::<FRAME>();
        for f in frames {
            self.frame(f, &mut done);
        }
        self.pending[..rest.len()].copy_from_slice(rest);
        self.pending_len = rest.len();
    }

    pub fn flush(&mut self, mut done: impl FnMut(Segment<'_>)) {
        let n = self.levels.len();
        if self.triggered && n > 0 {
            self.emit(n, End::Flush, &mut done);
        } else {
            let start = self.start + n * FRAME;
            self.reset(start);
        }
        self.pending_len = 0;
    }

    fn reset(&mut self, start: usize) {
        self.frames.clear();
        self.levels.clear();
        self.speech.clear();
        self.start = start;
        self.speech_count = 0;
        self.silence_run = 0;
        self.triggered = false;
        self.version = 0;
    }

    fn update_floor(&mut self, level: f64) {
        if self.history.len() < self.history.capacity() {
            self.history.push(level);
        } else {
            self.history[self.head] = level;
            self.head = (self.head + 1) % self.history.len();
        }
        self.seen += 1;
        if self.seen % 10 == 1 {
            self.sorted.clear();
            self.sorted.extend_from_slice(&self.history);
            self.floor = percentile(&mut self.sorted, 10.0).clamp(-80.0, -35.0);
        }
    }

    fn drop_front(&mut self, k: usize) {
        self.frames.drain(..k * FRAME);
        self.levels.drain(..k);
        self.speech.drain(..k);
        self.start += k * FRAME;
    }

    fn emit(&mut self, k: usize, end: End, done: &mut impl FnMut(Segment<'_>)) {
        let next = self.start + k * FRAME;
        done(Segment { audio: &self.frames[..k * FRAME], start: self.start, end });
        let rest = self.levels.len() - k;
        if end == End::MaxLength {
            self.drop_front(k);
            self.speech_count = self.speech.iter().filter(|&&s| s).count();
            (self.silence_run, self.triggered, self.version) = (0, true, 1);
        } else {
            self.reset(next + rest * FRAME);
        }
    }

    fn frame(&mut self, audio: &[f32; FRAME], done: &mut impl FnMut(Segment<'_>)) {
        let level = level(audio);
        self.update_floor(level);
        let is_speech = level > (self.floor + self.margin_db).max(self.min_speech_db);
        self.frames.extend_from_slice(audio);
        self.levels.push(level);
        self.speech.push(is_speech);
        self.version += 1;
        if is_speech {
            self.speech_count += 1;
            self.silence_run = 0;
        } else {
            self.silence_run += 1;
        }
        let n = self.levels.len();
        if !self.triggered {
            if self.speech_count >= self.min_speech {
                self.triggered = true;
            } else if self.silence_run >= self.preroll {
                self.drop_front(n.saturating_sub(self.preroll));
                self.speech_count = 0;
            }
            return;
        }
        if self.silence_run >= self.silence {
            let keep = n - self.silence_run + self.tail.min(self.silence_run);
            self.emit(keep, End::Silence, done);
        } else if n >= self.max {
            let lo = n.saturating_sub(self.cut_search).max(1);
            let cut = (lo + 1..n).fold(lo, |cut, i| if self.levels[i] < self.levels[cut] { i } else { cut });
            self.emit(cut, End::MaxLength, done);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{End, FRAME, Params, Segmenter};

    #[test]
    fn speech_between_silences_becomes_one_segment() {
        let tone = |n: usize, a: f32| (0..n).map(move |i| a * (i as f32 * 0.07).sin());
        let audio: Vec<f32> = tone(16_000, 0.0001).chain(tone(24_000, 0.3)).chain(tone(24_000, 0.0001)).collect();
        let mut s = Segmenter::new(&Params::default());
        let mut found = Vec::new();
        audio.chunks(4000).for_each(|c| s.feed(c, |seg| found.push((seg.start, seg.audio.len(), seg.end))));
        s.flush(|seg| found.push((seg.start, seg.audio.len(), seg.end)));
        assert_eq!(found.len(), 1);
        let (start, len, end) = found[0];
        assert_eq!(end, End::Silence);
        assert!(start <= 16_000 && start + len >= 40_000 && start % FRAME == 0, "{found:?}");
    }
}
