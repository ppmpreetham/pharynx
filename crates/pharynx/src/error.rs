use std::io;

use miette::Diagnostic;
use thiserror::Error;

use crate::file::Name;

#[derive(Debug, Error, Diagnostic)]
pub enum Error {
    #[error("not a .tstt model file: bad magic or truncated header")]
    Magic,
    #[error("unsupported format version {0}")]
    Version(u32),
    #[error("bad tensor count {0}")]
    TensorCount(u32),
    #[error("unsupported hyper-parameters")]
    Hparams,
    #[error("{0}: {1}")]
    Malformed(Name, &'static str),
    #[error("missing tensor {0}")]
    Missing(Name),
    #[error("{0}: unexpected dtype or shape")]
    Shape(Name),
    #[error("model image is not 4-byte aligned")]
    Align,
    #[error("audio longer than one hour or with non-finite samples")]
    Audio,
    #[error(
        "this model cannot stream: it needs a stream.cfg with causal subsampling, causal convolutions and no per-utterance feature normalization"
    )]
    NotStreaming,
    #[error("need a 16 kHz mono/stereo PCM16 or float32 WAV file")]
    Wav,
    #[error(transparent)]
    Io(#[from] io::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
