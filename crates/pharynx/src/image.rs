use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use bytemuck::{cast_slice, cast_slice_mut};

use crate::error::Result;
use crate::file::{Tensors, Unpacked};
use crate::matrix::unpack_int4;

pub struct Image {
    words: Vec<u32>,
    len: usize,
    q: Vec<i8>,
    s: Vec<f32>,
}

impl Image {
    pub fn read(path: &Path) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let len = usize::try_from(file.metadata()?.len()).map_err(io::Error::other)?;
        let mut words = vec![0; len.div_ceil(size_of::<u32>())];
        file.read_exact(&mut cast_slice_mut(&mut words)[..len])?;
        Ok(Self { words, len, q: Vec::new(), s: Vec::new() })
    }

    pub fn unpack_int4(mut self) -> Result<Self> {
        let (_, t) = Tensors::parse(self.bytes(), Unpacked::default())?;
        let (n, nk) = t.int4().fold((0, 0), |(n, nk), m| (n + m.n, nk + m.n * m.k));
        let (mut q, mut s) = (vec![0; nk], vec![0.0; n]);
        let (mut qr, mut sr) = (&mut q[..], &mut s[..]);
        for m in t.int4() {
            let (qm, rest_q) = std::mem::take(&mut qr).split_at_mut(m.n * m.k);
            let (sm, rest_s) = std::mem::take(&mut sr).split_at_mut(m.n);
            unpack_int4(&m, qm, sm)?;
            (qr, sr) = (rest_q, rest_s);
        }
        (self.q, self.s) = (q, s);
        Ok(self)
    }

    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &cast_slice(&self.words)[..self.len]
    }

    pub(crate) fn unpacked(&self) -> Unpacked<'_> {
        Unpacked { q: &self.q, s: &self.s }
    }
}
