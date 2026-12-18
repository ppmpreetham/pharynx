use std::io::Write;

use crate::attention::{Cache, positions_from};
use crate::config::{CTC_STRIP, HOP, MAX_SAMPLES, N_MEL, QUERIES_PER_THREAD};
use crate::decode::{Decoder, Head};
use crate::encoder::{Layer, LayerCache, Work};
use crate::error::{Error, Result};
use crate::frontend::{Frontend, Samples};
use crate::matrix::Quant;
use crate::model::{Model, Streaming};
use crate::pass::take;
use crate::subsample::Mel;
use crate::text::Text;

pub struct Stream<'m, 'a> {
    model: &'m Model<'a>,
    cfg: Streaming,
    piece: usize,
    audio: Vec<f32>,
    audio_first: usize,
    samples: usize,
    mel: Vec<f32>,
    mel_first: usize,
    mel_rows: usize,
    next: usize,
    pending: Vec<f32>,
    pending_rows: usize,
    encoded: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
    conv: Vec<f32>,
    att_len: usize,
    conv_len: usize,
    floats: Vec<f32>,
    int8: Vec<i8>,
    decoder: Decoder,
    tdt: Vec<f32>,
    frame: usize,
    symbols: usize,
    started: bool,
}

struct Sizes {
    work: usize,
    sub: usize,
    big: usize,
    quant: usize,
}

impl<'m, 'a> Stream<'m, 'a> {
    pub fn new(model: &'m Model<'a>) -> Result<Self> {
        let cfg = model.stream.filter(|s| s.causal_subsampling && !s.normalize).ok_or(Error::NotStreaming)?;
        if !model.layers.iter().all(Layer::causal) {
            return Err(Error::NotStreaming);
        }
        let (d, chunk, left) = (model.dims.d, cfg.chunk, cfg.left);
        let kernel = model.layers[0].kernel();
        let factor = model.sub.factor();
        let piece = chunk * factor * HOP;
        let mel_rows = model.sub.lookback() + 2 * chunk * factor + 8;
        let s = Self::sizes(model, cfg);
        let layers = model.layers.len();
        Ok(Self {
            model,
            cfg,
            piece,
            audio: Vec::with_capacity(Frontend::reach() + piece + 4 * HOP),
            audio_first: 0,
            samples: 0,
            mel: Vec::with_capacity(mel_rows * N_MEL),
            mel_first: 0,
            mel_rows: 0,
            next: 0,
            pending: vec![0.0; chunk * d],
            pending_rows: 0,
            encoded: 0,
            keys: vec![0.0; layers * (left + chunk) * d],
            values: vec![0.0; layers * (left + chunk) * d],
            conv: vec![0.0; layers * (kernel - 1 + chunk) * d],
            att_len: 0,
            conv_len: 0,
            floats: vec![0.0; s.work + s.sub + s.big + s.quant / 16 + 1],
            int8: vec![0; s.quant],
            decoder: Decoder::new(),
            tdt: vec![0.0; model.head.work()],
            frame: 0,
            symbols: 0,
            started: false,
        })
    }

    fn sizes(model: &Model<'_>, cfg: Streaming) -> Sizes {
        let (d, dff, chunk, left) = (model.dims.d, model.dims.dff, cfg.chunk, cfg.left);
        let keys = left + chunk;
        let positions = left + 2 * chunk - 1;
        let layer = &model.layers[0];
        let rows = rayon::current_num_threads() * QUERIES_PER_THREAD;
        Sizes {
            work: 6 * chunk * d + 2 * positions * d + rows * keys + layer.hidden(chunk).max(2 * chunk * d),
            sub: model.sub.scratch(),
            big: (CTC_STRIP * model.head.joint()).max(chunk * model.head.joint()),
            quant: layer
                .quant(chunk)
                .max(positions * d)
                .max(model.sub.quant())
                .max(model.head.quant())
                .max(chunk * dff),
        }
    }

    pub fn push<W: Write>(&mut self, mut samples: &[f32], text: &mut Text<W>) -> Result<()> {
        if self.samples + samples.len() > MAX_SAMPLES || !samples.iter().all(|s| s.is_finite()) {
            return Err(Error::Audio);
        }
        while !samples.is_empty() {
            let n = samples.len().min(self.piece);
            self.audio.extend_from_slice(&samples[..n]);
            self.samples += n;
            samples = &samples[n..];
            self.step(false, text)?;
        }
        Ok(())
    }

    pub fn finish<W: Write>(&mut self, text: &mut Text<W>) -> Result<()> {
        if self.samples >= 2 {
            self.step(true, text)?;
        }
        Ok(())
    }

    fn step<W: Write>(&mut self, last: bool, text: &mut Text<W>) -> Result<()> {
        let front = &self.model.front;
        let ready = if last { Frontend::frames(self.samples) } else { Frontend::ready(self.samples) };
        if ready > self.mel_rows {
            let at = self.mel.len();
            self.mel.resize(at + (ready - self.mel_rows) * N_MEL, 0.0);
            let samples = Samples { audio: &self.audio, first: self.audio_first, total: self.samples };
            front.frames_into(&samples, self.mel_rows, &mut self.mel[at..]);
            self.mel_rows = ready;
            let keep = (self.mel_rows * HOP).saturating_sub(Frontend::reach()).max(self.audio_first);
            self.audio.drain(..keep - self.audio_first);
            self.audio_first = keep;
        }
        let sub = &self.model.sub;
        let target = if last { sub.frames(self.mel_rows) } else { sub.ready(self.mel_rows) };
        while self.next < target {
            let n = (target - self.next).min(self.cfg.chunk - self.pending_rows);
            self.subsample(n);
            if self.pending_rows == self.cfg.chunk {
                self.encode(text)?;
            }
        }
        if last && self.pending_rows > 0 {
            self.encode(text)?;
        }
        let keep = (self.next * sub.factor()).saturating_sub(sub.lookback()).max(self.mel_first);
        self.mel.drain(..(keep - self.mel_first) * N_MEL);
        self.mel_first = keep;
        Ok(())
    }

    fn subsample(&mut self, n: usize) {
        let d = self.model.dims.d;
        let s = Self::sizes(self.model, self.cfg);
        let mut rest = &mut self.floats[s.work..];
        let scratch = take(&mut rest, s.sub);
        let _ = take(&mut rest, s.big);
        let mut quant = Quant { q: &mut self.int8, s: rest };
        let mel = Mel { rows: &self.mel, first: self.mel_first, total: self.mel_rows };
        let out = &mut self.pending[self.pending_rows * d..][..n * d];
        self.model.sub.range(&mel, self.next, out, scratch, &mut quant);
        self.pending_rows += n;
        self.next += n;
    }

    fn encode<W: Write>(&mut self, text: &mut Text<W>) -> Result<()> {
        let (model, cfg) = (self.model, self.cfg);
        let (d, n, first) = (model.dims.d, self.pending_rows, self.encoded);
        let kernel = model.layers[0].kernel();
        let s = Self::sizes(model, cfg);
        let (len, conv_len) = (self.att_len, self.conv_len);
        let x = &mut self.pending[..n * d];
        let (work, rest) = self.floats.split_at_mut(s.work);
        let (_, rest) = rest.split_at_mut(s.sub);
        let (big, scales) = rest.split_at_mut(s.big);
        let mut quant = Quant { q: &mut self.int8, s: scales };
        let keys = len + n;
        let positions = len + 2 * n - 1;
        let mut rest = work;
        let mut w = Work {
            h: take(&mut rest, cfg.chunk * d),
            q: take(&mut rest, cfg.chunk * d),
            k: take(&mut rest, cfg.chunk * d),
            v: take(&mut rest, cfg.chunk * d),
            att: take(&mut rest, cfg.chunk * d),
            tmp: take(&mut rest, cfg.chunk * d),
            pe: take(&mut rest, (cfg.left + 2 * cfg.chunk - 1) * d),
            p: take(&mut rest, (cfg.left + 2 * cfg.chunk - 1) * d),
            scores: take(&mut rest, rayon::current_num_threads() * QUERIES_PER_THREAD * keys),
            hidden: rest,
            quant: quant.reborrow(),
        };
        positions_from(&mut w.pe[..positions * d], d, keys - 1);
        let att_block = (cfg.left + cfg.chunk) * d;
        let conv_block = (kernel - 1 + cfg.chunk) * d;
        model
            .layers
            .iter()
            .zip(self.keys.chunks_exact_mut(att_block).zip(self.values.chunks_exact_mut(att_block)))
            .zip(self.conv.chunks_exact_mut(conv_block))
            .for_each(|((layer, (k, v)), conv)| {
                let cache = LayerCache { att: Cache { k, v, len }, conv, conv_len };
                layer.forward_chunk(x, &mut w, cache, first);
                keep_last(k, keys, cfg.left, d);
                keep_last(v, keys, cfg.left, d);
                keep_last(conv, conv_len + n, kernel - 1, d);
            });
        self.att_len = keys.min(cfg.left);
        self.conv_len = (conv_len + n).min(kernel - 1);
        self.encoded += n;
        self.pending_rows = 0;
        let vocab = &model.vocab;
        match &model.head {
            Head::Ctc(dec) => self.decoder.ctc(dec, x, big, &mut quant, vocab, text)?,
            Head::Tdt(tdt) => {
                let mut rest = &mut self.tdt[..];
                let mut state = tdt.state(&mut rest);
                if self.started {
                    (state.frame, state.symbols) = (self.frame, self.symbols);
                } else {
                    tdt.start(&mut state, &mut quant);
                    self.started = true;
                }
                tdt.feed(x, first, big, &mut state, &mut quant, vocab, text)?;
                (self.frame, self.symbols) = (state.frame, state.symbols);
            }
        }
        Ok(())
    }
}

fn keep_last(block: &mut [f32], rows: usize, keep: usize, d: usize) {
    let keep = keep.min(rows);
    block.copy_within((rows - keep) * d..rows * d, 0);
}
