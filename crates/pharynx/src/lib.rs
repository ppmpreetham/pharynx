#[macro_use]
mod macros;

mod attention;
mod chunk;
mod config;
mod decode;
mod encoder;
mod error;
mod file;
mod frontend;
mod image;
mod int8;
mod matrix;
mod model;
mod ops;
mod pass;
mod segment;
mod stream;
mod subsample;
mod text;
mod wav;

pub use chunk::{Spans, spans};
pub use config::SAMPLE_RATE;
pub use error::{Error, Result};
pub use file::Name;
pub use image::Image;
pub use model::{Model, Options, Streaming};
pub use pass::{Audio, Encoded, Features, Pass, Session, Subsampled};
pub use segment::{End, Params, Segment, Segmenter};
pub use stream::Stream;
pub use text::Text;
pub use wav::read_wav;
