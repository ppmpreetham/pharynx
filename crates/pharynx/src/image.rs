use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use bytemuck::{cast_slice, cast_slice_mut};

pub struct Image {
    words: Vec<u32>,
    len: usize,
}

impl Image {
    pub fn read(path: &Path) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let len = usize::try_from(file.metadata()?.len()).map_err(io::Error::other)?;
        let mut words = vec![0; len.div_ceil(size_of::<u32>())];
        file.read_exact(&mut cast_slice_mut(&mut words)[..len])?;
        Ok(Self { words, len })
    }

    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &cast_slice(&self.words)[..self.len]
    }
}
