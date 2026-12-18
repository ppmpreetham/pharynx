use std::fmt;

use arrayvec::ArrayVec;

use crate::config::{HOP, MAX_HEAD_DIM, MAX_KERNEL, MAX_LAYERS, N_FFT, N_MEL, WIN};
use crate::decode::Head;
use crate::encoder::Layer;
use crate::error::{Error, Result};
use crate::file::Tensors;
use crate::frontend::Frontend;
use crate::image::Image;
use crate::pass::Session;
use crate::stream::Stream;
use crate::subsample::{Padding, Subsampler};
use crate::text::Vocab;

#[derive(Clone, Copy, Default)]
pub struct Options {
    pub ctc: bool,
    pub f32_attention: bool,
}

#[derive(Clone, Copy)]
pub struct Dims {
    pub layers: usize,
    pub d: usize,
    pub heads: usize,
    pub dff: usize,
    pub kernel: usize,
    pub vocab: usize,
    pub dw_channels: Option<usize>,
    pub tdt: Option<(usize, usize)>,
}

impl Dims {
    fn parse(version: u32, raw: [u32; 16]) -> Result<Self> {
        let [layers, d, heads, dff, kernel, mel, fft, hop, win, vocab, _, channels, _, sub, pred, joint] =
            raw.map(|v| v as usize);
        let width = |v: usize| (16..=4096).contains(&v) && v.is_multiple_of(16);
        let tdt = match (version, pred, joint) {
            (1, 0, 0) => Some(None),
            (2, p, j) if width(p) && width(j) => Some(Some((p, j))),
            _ => None,
        };
        let dw_channels = match sub {
            0 if channels == d => Some(None),
            1 if width(channels) => Some(Some(channels)),
            _ => None,
        };
        let shapes = (1..=MAX_LAYERS).contains(&layers)
            && (4..=4096).contains(&d)
            && d % 4 == 0
            && (1..=d).contains(&heads)
            && d % heads == 0
            && (d / heads) % 4 == 0
            && d / heads <= MAX_HEAD_DIM
            && (4..=65_536).contains(&dff)
            && dff % 4 == 0
            && (1..=MAX_KERNEL).contains(&kernel)
            && kernel % 2 == 1
            && (1..=65_535).contains(&vocab)
            && (mel, fft, hop, win) == (N_MEL, N_FFT, HOP, WIN);
        match (tdt, dw_channels) {
            (Some(tdt), Some(dw_channels)) if shapes => {
                Ok(Self { layers, d, heads, dff, kernel, vocab, dw_channels, tdt })
            }
            _ => Err(Error::Hparams),
        }
    }
}

#[derive(Clone, Copy)]
pub struct Streaming {
    pub chunk: usize,
    pub left: usize,
    pub causal_conv: bool,
    pub causal_subsampling: bool,
    pub normalize: bool,
}

impl Streaming {
    fn load(t: &Tensors<'_>) -> Result<Option<Self>> {
        if t.find(name!("stream.cfg")).is_none() {
            return Ok(None);
        }
        let bad = || Error::Malformed(name!("stream.cfg"), "bad chunk, left context or flags");
        let &[c0, c1, l0, l1, flags] = t.bytes(name!("stream.cfg"))? else { return Err(bad()) };
        let (chunk, left) = (usize::from(u16::from_le_bytes([c0, c1])), usize::from(u16::from_le_bytes([l0, l1])));
        if chunk == 0 || !left.is_multiple_of(chunk) || flags > 7 {
            return Err(bad());
        }
        Ok(Some(Self {
            chunk,
            left,
            causal_conv: flags & 1 != 0,
            causal_subsampling: flags & 2 != 0,
            normalize: flags & 4 != 0,
        }))
    }

    #[must_use]
    pub const fn window(&self, i: usize, t: usize) -> (usize, usize) {
        let c = i / self.chunk;
        (
            c.saturating_sub(self.left / self.chunk) * self.chunk,
            if (c + 1) * self.chunk < t { (c + 1) * self.chunk } else { t },
        )
    }
}

pub struct Model<'a> {
    pub(crate) dims: Dims,
    pub(crate) stream: Option<Streaming>,
    pub(crate) front: Frontend<'a>,
    pub(crate) sub: Subsampler<'a>,
    pub(crate) layers: ArrayVec<Layer<'a>, MAX_LAYERS>,
    pub(crate) head: Head<'a>,
    pub(crate) vocab: Vocab<'a>,
}

impl<'a> Model<'a> {
    pub fn parse(image: &'a Image, options: Options) -> Result<Self> {
        let ((version, raw), t) = Tensors::parse(image.bytes(), image.unpacked())?;
        let dims = Dims::parse(version, raw)?;
        let stream = Streaming::load(&t)?;
        let padding = if stream.is_some_and(|s| s.causal_subsampling) { Padding::Causal } else { Padding::Symmetric };
        Ok(Self {
            dims,
            stream,
            front: Frontend::load(&t, stream.is_none_or(|s| s.normalize))?,
            sub: Subsampler::load(&t, dims.dw_channels, dims.d, padding)?,
            layers: (0..dims.layers)
                .map(|i| Layer::load(&t, i, &dims, options.f32_attention, stream))
                .collect::<Result<_>>()?,
            head: Head::load(&t, &dims, options.ctc)?,
            vocab: Vocab::load(&t, dims.vocab)?,
        })
    }

    #[must_use]
    pub fn session(&self) -> Session<'_, 'a> {
        Session::new(self)
    }

    pub fn stream(&self) -> Result<Stream<'_, 'a>> {
        Stream::new(self)
    }
}

impl fmt::Display for Model<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Dims { layers, d, heads, dff, kernel, vocab, .. } = self.dims;
        write!(
            f,
            "{} L={layers} d={d} H={heads} ff={dff} k={kernel} vocab={vocab} head={} weights={}",
            self.sub.architecture(),
            self.head.kind(),
            self.layers.first().map_or("none", Layer::weight_kind),
        )?;
        self.stream.map_or(Ok(()), |s| write!(f, " streaming(chunk={}, left={})", s.chunk, s.left))
    }
}

#[cfg(test)]
mod tests {
    use super::Streaming;

    #[test]
    fn chunked_window_sees_own_chunk_and_left_chunks() {
        let s = Streaming { chunk: 4, left: 8, causal_conv: true, causal_subsampling: true, normalize: false };
        assert_eq!(s.window(0, 100), (0, 4));
        assert_eq!(s.window(5, 100), (0, 8));
        assert_eq!(s.window(13, 100), (4, 16));
        assert_eq!(s.window(13, 14), (4, 14));
    }
}
