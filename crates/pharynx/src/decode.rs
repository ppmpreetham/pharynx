use std::io::{self, Write};

use crate::config::{CTC_STRIP, MAX_DURATIONS};
use crate::error::{Error, Result};
use crate::file::Tensors;
use crate::matrix::{Linear, Mat, Quant};
use crate::model::Dims;
use crate::ops::argmax;
use crate::pass::{Buffers, take};
use crate::text::{Text, Vocab};

#[expect(clippy::large_enum_variant, reason = "one head per model, never moved in a hot path")]
pub enum Head<'a> {
    Ctc(Linear<'a>),
    Tdt(Tdt<'a>),
}

pub struct Tdt<'a> {
    gx: Mat<'a>,
    whh: Mat<'a>,
    pred: Linear<'a>,
    enc: Linear<'a>,
    out: Linear<'a>,
    max_symbols: usize,
    durations: &'a [u8],
}

struct State<'s> {
    h: &'s mut [f32],
    c: &'s mut [f32],
    gates: &'s mut [f32],
    pred: &'s mut [f32],
}

impl<'a> Head<'a> {
    pub fn load(t: &Tensors<'a>, dims: &Dims, ctc: bool) -> Result<Self> {
        let Dims { d, vocab, .. } = *dims;
        match dims.tdt {
            Some((hidden, joint)) if !ctc => {
                let cfg = t.bytes(name!("tdt.cfg"))?;
                let &[max, n, ref durations @ ..] = cfg else {
                    return Err(Error::Malformed(name!("tdt.cfg"), "too short"));
                };
                if max == 0 || !(1..=MAX_DURATIONS).contains(&usize::from(n)) || durations.len() != usize::from(n) {
                    return Err(Error::Malformed(name!("tdt.cfg"), "bad max_symbols or durations"));
                }
                Ok(Self::Tdt(Tdt {
                    gx: Mat::load(t, name!("tdt.gx"), vocab + 1, 4 * hidden)?,
                    whh: Mat::load(t, name!("tdt.whh.w"), 4 * hidden, hidden)?,
                    pred: Linear::load(t, name!("tdt.pred"), joint, hidden)?,
                    enc: Linear::load(t, name!("tdt.enc"), joint, d)?,
                    out: Linear::load(t, name!("tdt.out"), vocab + 1 + usize::from(n), joint)?,
                    max_symbols: usize::from(max),
                    durations,
                }))
            }
            _ => Ok(Self::Ctc(Linear::load(t, name!("dec"), vocab + 1, d)?)),
        }
    }

    pub const fn big(&self, t: usize) -> usize {
        match self {
            Self::Ctc(dec) => CTC_STRIP * dec.w.n,
            Self::Tdt(tdt) => t * tdt.enc.w.n,
        }
    }

    pub const fn work(&self) -> usize {
        match self {
            Self::Ctc(_) => 0,
            Self::Tdt(tdt) => 6 * tdt.whh.k + 2 * tdt.enc.w.n + tdt.out.w.n,
        }
    }

    pub fn quant(&self) -> usize {
        match self {
            Self::Ctc(_) => 0,
            Self::Tdt(tdt) => tdt.whh.k.max(tdt.out.w.k),
        }
    }

    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Ctc(_) => "ctc",
            Self::Tdt(_) => "tdt",
        }
    }

    pub fn decode<W: Write>(
        &self,
        x: &[f32],
        buf: &mut Buffers<'_>,
        vocab: &Vocab<'_>,
        text: &mut Text<W>,
    ) -> io::Result<()> {
        match self {
            Self::Ctc(dec) => ctc(dec, x, buf, vocab, text),
            Self::Tdt(tdt) => tdt.greedy(x, buf, vocab, text),
        }
    }
}

fn ctc<W: Write>(
    dec: &Linear<'_>,
    x: &[f32],
    buf: &mut Buffers<'_>,
    vocab: &Vocab<'_>,
    text: &mut Text<W>,
) -> io::Result<()> {
    let (d, v) = (dec.w.k, dec.w.n);
    let mut prev = None;
    for strip in x.chunks(CTC_STRIP * d) {
        let logits = &mut buf.big[..strip.len() / d * v];
        dec.apply(strip, logits, &mut buf.quant);
        for best in logits.chunks_exact(v).map(argmax) {
            if prev != Some(best) && best != v - 1 {
                text.push(vocab.piece(best))?;
            }
            prev = Some(best);
        }
    }
    Ok(())
}

impl Tdt<'_> {
    fn greedy<W: Write>(
        &self,
        x: &[f32],
        buf: &mut Buffers<'_>,
        vocab: &Vocab<'_>,
        text: &mut Text<W>,
    ) -> io::Result<()> {
        let (hidden, joint, blank) = (self.whh.k, self.enc.w.n, self.gx.n - 1);
        let frames = x.len() / self.enc.w.k;
        let enc = &mut buf.big[..frames * joint];
        self.enc.apply(x, enc, &mut buf.quant);
        let mut rest = &mut *buf.work;
        let mut state = State {
            h: take(&mut rest, hidden),
            c: take(&mut rest, hidden),
            gates: take(&mut rest, 4 * hidden),
            pred: take(&mut rest, joint),
        };
        let (z, logits) = (take(&mut rest, joint), take(&mut rest, self.out.w.n));
        state.h.fill(0.0);
        state.c.fill(0.0);
        self.predict(blank, &mut state, &mut buf.quant);
        let (mut frame, mut symbols) = (0, 0);
        while frame < frames {
            let e = &enc[frame * joint..][..joint];
            z.iter_mut().zip(e.iter().zip(&*state.pred)).for_each(|(z, (e, p))| *z = (e + p).max(0.0));
            self.out.apply(z, logits, &mut buf.quant);
            let (tokens, durations) = logits.split_at(blank + 1);
            let (token, duration) = (argmax(tokens), usize::from(self.durations[argmax(durations)]));
            if token == blank {
                (frame, symbols) = (frame + duration.max(1), 0);
                continue;
            }
            text.push(vocab.piece(token))?;
            self.predict(token, &mut state, &mut buf.quant);
            symbols += 1;
            if duration > 0 || symbols >= self.max_symbols {
                (frame, symbols) = (frame + duration.max(1), 0);
            }
        }
        Ok(())
    }

    fn predict(&self, token: usize, s: &mut State<'_>, quant: &mut Quant<'_>) {
        self.whh.apply(None, s.h, s.gates, quant);
        self.gx.add_row(token, s.gates);
        let hidden = s.h.len();
        let (i, rest) = s.gates.split_at(hidden);
        let (f, rest) = rest.split_at(hidden);
        let (g, o) = rest.split_at(hidden);
        let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
        s.c.iter_mut().zip(s.h.iter_mut()).zip(i.iter().zip(f)).zip(g.iter().zip(o)).for_each(
            |(((c, h), (i, f)), (g, o))| {
                *c = sigmoid(*f) * *c + sigmoid(*i) * g.tanh();
                *h = sigmoid(*o) * c.tanh();
            },
        );
        self.pred.apply(s.h, s.pred, quant);
    }
}
