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
mod subsample;
mod text;
mod wav;

pub use chunk::{Spans, spans};
pub use config::SAMPLE_RATE;
pub use error::{Error, Result};
pub use file::Name;
pub use image::Image;
pub use model::{Model, Options};
pub use pass::{Audio, Encoded, Features, Pass, Session, Subsampled};
pub use text::Text;
pub use wav::read_wav;
