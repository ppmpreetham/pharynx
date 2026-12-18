use std::io::{self, Write};

use crate::config::{CTC_STRIP, JOINT_BATCH, MAX_DURATIONS};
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
            Self::Tdt(tdt) => 6 * tdt.whh.k + (1 + JOINT_BATCH) * tdt.enc.w.n + JOINT_BATCH * tdt.out.w.n,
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
        let mut decoder = Decoder::new();
        let Buffers { big, work, quant } = buf;
        match self {
            Self::Ctc(dec) => decoder.ctc(dec, x, big, quant, vocab, text),
            Self::Tdt(tdt) => {
                let mut rest = &mut **work;
                let mut state = tdt.state(&mut rest);
                tdt.start(&mut state, quant);
                tdt.feed(x, 0, big, &mut state, quant, vocab, text)
            }
        }
    }

    pub const fn joint(&self) -> usize {
        match self {
            Self::Ctc(dec) => dec.w.n,
            Self::Tdt(tdt) => tdt.enc.w.n,
        }
    }
}

pub struct Decoder {
    prev: Option<usize>,
}

impl Decoder {
    pub const fn new() -> Self {
        Self { prev: None }
    }

    pub fn ctc<W: Write>(
        &mut self,
        dec: &Linear<'_>,
        x: &[f32],
        logits: &mut [f32],
        quant: &mut Quant<'_>,
        vocab: &Vocab<'_>,
        text: &mut Text<W>,
    ) -> io::Result<()> {
        let (d, v) = (dec.w.k, dec.w.n);
        for strip in x.chunks(CTC_STRIP * d) {
            let logits = &mut logits[..strip.len() / d * v];
            dec.apply(strip, logits, quant);
            for best in logits.chunks_exact(v).map(argmax) {
                if self.prev != Some(best) && best != v - 1 {
                    text.push(vocab.piece(best))?;
                }
                self.prev = Some(best);
            }
        }
        Ok(())
    }
}

pub struct TdtState<'s> {
    h: &'s mut [f32],
    c: &'s mut [f32],
    gates: &'s mut [f32],
    pred: &'s mut [f32],
    z: &'s mut [f32],
    logits: &'s mut [f32],
    pub(crate) frame: usize,
    pub(crate) symbols: usize,
}

impl Tdt<'_> {
    #[expect(clippy::mut_mut, reason = "advances the caller's cursor over its buffer")]
    pub fn state<'s>(&self, rest: &mut &'s mut [f32]) -> TdtState<'s> {
        let (hidden, joint, outputs) = (self.whh.k, self.enc.w.n, self.out.w.n);
        TdtState {
            h: take(rest, hidden),
            c: take(rest, hidden),
            gates: take(rest, 4 * hidden),
            pred: take(rest, joint),
            z: take(rest, JOINT_BATCH * joint),
            logits: take(rest, JOINT_BATCH * outputs),
            frame: 0,
            symbols: 0,
        }
    }

    pub fn start(&self, s: &mut TdtState<'_>, quant: &mut Quant<'_>) {
        s.h.fill(0.0);
        s.c.fill(0.0);
        (s.frame, s.symbols) = (0, 0);
        self.predict(self.gx.n - 1, s, quant);
    }

    #[expect(clippy::too_many_arguments, reason = "one decoding step over the caller's buffers")]
    pub fn feed<W: Write>(
        &self,
        x: &[f32],
        first: usize,
        enc: &mut [f32],
        s: &mut TdtState<'_>,
        quant: &mut Quant<'_>,
        vocab: &Vocab<'_>,
        text: &mut Text<W>,
    ) -> io::Result<()> {
        let (joint, blank, outputs) = (self.enc.w.n, self.gx.n - 1, self.out.w.n);
        let end = first + x.len() / self.enc.w.k;
        let enc = &mut enc[..(end - first) * joint];
        self.enc.apply(x, enc, quant);
        let batch = if rayon::current_num_threads() > 1 { JOINT_BATCH } else { 1 };
        while s.frame < end {
            let (start, rows) = (s.frame, batch.min(end - s.frame));
            let pred = &*s.pred;
            s.z[..rows * joint]
                .chunks_exact_mut(joint)
                .zip(enc[(start - first) * joint..].chunks_exact(joint))
                .for_each(|(z, e)| z.iter_mut().zip(e.iter().zip(pred)).for_each(|(z, (e, p))| *z = (e + p).max(0.0)));
            self.out.apply(&s.z[..rows * joint], &mut s.logits[..rows * outputs], quant);
            while s.frame < start + rows {
                let (tokens, durations) = s.logits[(s.frame - start) * outputs..][..outputs].split_at(blank + 1);
                let (token, duration) = (argmax(tokens), usize::from(self.durations[argmax(durations)]));
                if token == blank {
                    (s.frame, s.symbols) = (s.frame + duration.max(1), 0);
                    continue;
                }
                text.push(vocab.piece(token))?;
                self.predict(token, s, quant);
                s.symbols += 1;
                if duration > 0 || s.symbols >= self.max_symbols {
                    (s.frame, s.symbols) = (s.frame + duration.max(1), 0);
                }
                break;
            }
        }
        Ok(())
    }

    fn predict(&self, token: usize, s: &mut TdtState<'_>, quant: &mut Quant<'_>) {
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
