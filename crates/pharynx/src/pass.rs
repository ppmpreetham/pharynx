use std::io::Write;
use std::mem;

use crate::attention::{Positions, Precision, positions};
use crate::config::{MAX_SAMPLES, N_MEL, POSITION_CACHE_BYTES};
use crate::encoder::Work;
use crate::error::{Error, Result};
use crate::frontend::Frontend;
use crate::matrix::Quant;
use crate::model::Model;
use crate::text::Text;

pub struct Session<'m, 'a> {
    model: &'m Model<'a>,
    floats: Vec<f32>,
    int8: Vec<i8>,
    cache: PositionCache,
}

#[derive(Default)]
struct PositionCache {
    q: Vec<i8>,
    s: Vec<f32>,
    frames: usize,
}

impl PositionCache {
    fn build(&mut self, model: &Model<'_>, t: usize, w: &mut Work<'_>) {
        let (lq, ls) = model.layers[0].attention().cache_len(t);
        self.q.resize(lq * model.layers.len(), 0);
        self.s.resize(ls * model.layers.len(), 0.0);
        model
            .layers
            .iter()
            .zip(self.q.chunks_mut(lq).zip(self.s.chunks_mut(ls)))
            .for_each(|(layer, (q, s))| layer.attention().cache_positions(t, w, q, s));
        self.frames = t;
    }

    fn layer(&self, model: &Model<'_>, li: usize, t: usize) -> Positions<'_> {
        let (lq, ls) = model.layers[0].attention().cache_len(self.frames);
        Positions {
            q: &self.q[li * lq..][..lq],
            s: &self.s[li * ls..][..ls],
            rows: 2 * self.frames - 1,
            first: self.frames - t,
        }
    }
}

impl<'m, 'a> Session<'m, 'a> {
    #[must_use]
    pub fn new(model: &'m Model<'a>) -> Self {
        Self { model, floats: Vec::new(), int8: Vec::new(), cache: PositionCache::default() }
    }

    #[must_use]
    pub const fn bytes(&self) -> usize {
        (self.floats.len() + self.cache.s.len()) * size_of::<f32>() + self.int8.len() + self.cache.q.len()
    }

    pub fn transcribe<W: Write>(&mut self, audio: &[f32], text: &mut Text<W>) -> Result<()> {
        if audio.len() > MAX_SAMPLES || !audio.iter().all(|s| s.is_finite()) {
            return Err(Error::Audio);
        }
        Pass::new(self, audio).map_or(Ok(()), |pass| pass.features().subsample().encode().decode(text))
    }

    fn split(&mut self, l: &Layout) -> (&mut [f32], Buffers<'_>, &mut PositionCache) {
        let scales = l.quant / 16 + 1;
        let floats = l.x + l.big + l.work + scales;
        if self.floats.len() < floats {
            self.floats.resize(floats, 0.0);
        }
        if self.int8.len() < l.quant {
            self.int8.resize(l.quant, 0);
        }
        let mut rest = &mut self.floats[..];
        let x = take(&mut rest, l.x);
        let buffers = Buffers {
            big: take(&mut rest, l.big),
            work: take(&mut rest, l.work),
            quant: Quant { q: &mut self.int8[..l.quant], s: take(&mut rest, scales) },
        };
        (x, buffers, &mut self.cache)
    }
}

#[expect(clippy::mut_mut, reason = "advances the caller's cursor over the arena")]
pub fn take<'s, T>(rest: &mut &'s mut [T], n: usize) -> &'s mut [T] {
    let (head, tail) = mem::take(rest).split_at_mut(n);
    *rest = tail;
    head
}

pub struct Buffers<'p> {
    pub big: &'p mut [f32],
    pub work: &'p mut [f32],
    pub quant: Quant<'p>,
}

#[derive(Clone, Copy)]
struct Layout {
    mel: usize,
    enc: usize,
    scores: usize,
    cache: bool,
    x: usize,
    big: usize,
    work: usize,
    quant: usize,
}

impl Layout {
    fn new(m: &Model<'_>, samples: usize) -> Option<Self> {
        let mel = Some(Frontend::frames(samples)).filter(|&f| f >= 4)?;
        let enc = m.sub.frames(mel);
        let d = m.dims.d;
        let att = m.layers[0].attention();
        let (scores, attention) = att.scratch(enc);
        let (lq, ls) = att.cache_len(enc);
        let cache =
            att.precision() == Precision::Int8 && m.layers.len() * (lq + ls * size_of::<f32>()) <= POSITION_CACHE_BYTES;
        Some(Self {
            mel,
            enc,
            scores,
            cache,
            x: enc * d,
            big: (mel * N_MEL).max(m.layers[0].hidden(enc)).max(2 * enc * d).max(m.head.big(enc)),
            work: Work::floats(enc, d, scores).max(m.sub.scratch()).max(m.head.work()),
            quant: m.layers[0].quant(enc).max(2 * enc * d).max(attention).max(m.sub.quant()).max(m.head.quant()),
        })
    }
}

pub struct Audio<'p>(&'p [f32]);
pub struct Features;
pub struct Subsampled;
pub struct Encoded;

#[must_use = "a pass does nothing until it is driven to decode"]
pub struct Pass<'p, 'a, S> {
    model: &'p Model<'a>,
    layout: Layout,
    x: &'p mut [f32],
    buf: Buffers<'p>,
    cache: &'p mut PositionCache,
    stage: S,
}

impl<'p, 'a, S> Pass<'p, 'a, S> {
    fn into<N>(self, stage: N) -> Pass<'p, 'a, N> {
        let Self { model, layout, x, buf, cache, .. } = self;
        Pass { model, layout, x, buf, cache, stage }
    }
}

impl<'p, 'a> Pass<'p, 'a, Audio<'p>> {
    pub fn new(session: &'p mut Session<'_, 'a>, audio: &'p [f32]) -> Option<Self> {
        let model = session.model;
        let layout = Layout::new(model, audio.len())?;
        let (x, buf, cache) = session.split(&layout);
        Some(Self { model, layout, x, buf, cache, stage: Audio(audio) })
    }

    pub fn features(self) -> Pass<'p, 'a, Features> {
        self.model.front.compute(self.stage.0, &mut self.buf.big[..self.layout.mel * N_MEL]);
        self.into(Features)
    }
}

impl<'p, 'a> Pass<'p, 'a, Features> {
    pub fn subsample(mut self) -> Pass<'p, 'a, Subsampled> {
        let Buffers { big, work, quant } = &mut self.buf;
        self.model.sub.run(&big[..self.layout.mel * N_MEL], self.x, work, quant);
        self.into(Subsampled)
    }
}

impl<'p, 'a> Pass<'p, 'a, Subsampled> {
    pub fn encode(mut self) -> Pass<'p, 'a, Encoded> {
        let Layout { enc: t, scores, cache, .. } = self.layout;
        let (model, d) = (self.model, self.model.dims.d);
        let mut rest = &mut *self.buf.work;
        let mut w = Work {
            h: take(&mut rest, t * d),
            q: take(&mut rest, t * d),
            k: take(&mut rest, t * d),
            v: take(&mut rest, t * d),
            att: take(&mut rest, t * d),
            tmp: take(&mut rest, t * d),
            pe: take(&mut rest, (2 * t - 1) * d),
            p: take(&mut rest, (2 * t - 1) * d),
            scores: take(&mut rest, scores),
            hidden: &mut *self.buf.big,
            quant: self.buf.quant.reborrow(),
        };
        let hit = cache && t <= self.cache.frames;
        if !hit {
            positions(w.pe, d);
        }
        if cache && !hit {
            self.cache.build(model, t, &mut w);
        }
        let held = &*self.cache;
        model.layers.iter().enumerate().for_each(|(li, layer)| {
            layer.forward(self.x, &mut w, cache.then(|| held.layer(model, li, t)));
        });
        self.into(Encoded)
    }
}

impl Pass<'_, '_, Encoded> {
    pub fn decode<W: Write>(mut self, text: &mut Text<W>) -> Result<()> {
        Ok(self.model.head.decode(self.x, &mut self.buf, &self.model.vocab, text)?)
    }
}
