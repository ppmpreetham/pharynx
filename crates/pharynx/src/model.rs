use std::fmt;

use arrayvec::ArrayVec;

use crate::config::{HOP, MAX_HEAD_DIM, MAX_KERNEL, MAX_LAYERS, N_FFT, N_MEL, WIN};
use crate::decode::Head;
use crate::encoder::Layer;
use crate::error::{Error, Result};
use crate::file::Tensors;
use crate::frontend::Frontend;
use crate::pass::Session;
use crate::subsample::Subsampler;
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

pub struct Model<'a> {
    pub(crate) dims: Dims,
    pub(crate) front: Frontend<'a>,
    pub(crate) sub: Subsampler<'a>,
    pub(crate) layers: ArrayVec<Layer<'a>, MAX_LAYERS>,
    pub(crate) head: Head<'a>,
    pub(crate) vocab: Vocab<'a>,
}

impl<'a> Model<'a> {
    pub fn parse(image: &'a [u8], options: Options) -> Result<Self> {
        let ((version, raw), t) = Tensors::parse(image)?;
        let dims = Dims::parse(version, raw)?;
        Ok(Self {
            dims,
            front: Frontend::load(&t)?,
            sub: Subsampler::load(&t, dims.dw_channels, dims.d)?,
            layers: (0..dims.layers)
                .map(|i| Layer::load(&t, i, &dims, options.f32_attention))
                .collect::<Result<_>>()?,
            head: Head::load(&t, &dims, options.ctc)?,
            vocab: Vocab::load(&t, dims.vocab)?,
        })
    }

    #[must_use]
    pub fn session(&self) -> Session<'_, 'a> {
        Session::new(self)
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
        )
    }
}
