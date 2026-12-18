use std::fmt;

use bytemuck::{AnyBitPattern, Pod, Zeroable, pod_read_unaligned, try_cast_slice};

use crate::config::HEADER_BYTES;
use crate::error::{Error, Result};

#[derive(Clone, Copy)]
pub struct Name {
    buf: [u8; 64],
    len: usize,
}

impl Name {
    #[must_use]
    pub fn of(args: fmt::Arguments<'_>) -> Self {
        let mut name = Self { buf: [0; 64], len: 0 };
        if fmt::Write::write_fmt(&mut name, args).is_err() {
            name.len = name.buf.len();
        }
        name
    }

    fn entry(raw: &[u8; 64]) -> Self {
        Self { buf: *raw, len: raw.iter().position(|&b| b == 0).unwrap_or(raw.len()) }
    }

    fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

impl fmt::Write for Name {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let end = self.len + s.len();
        self.buf.get_mut(self.len..end).ok_or(fmt::Error)?.copy_from_slice(s.as_bytes());
        self.len = end;
        Ok(())
    }
}

impl fmt::Display for Name {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_bytes().utf8_chunks().try_for_each(|c| {
            f.write_str(c.valid())?;
            if c.invalid().is_empty() { Ok(()) } else { f.write_str("\u{fffd}") }
        })
    }
}

impl fmt::Debug for Name {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F32,
    I8,
    Q4,
    Bytes,
    F16,
}

impl Dtype {
    const fn from_raw(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::I8),
            2 => Some(Self::Q4),
            3 => Some(Self::Bytes),
            4 => Some(Self::F16),
            _ => None,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Entry {
    name: [u8; 64],
    dtype: u32,
    ndim: u32,
    shape: [u32; 4],
    group: u32,
    pad: u32,
    offset: [u32; 2],
    nbytes: [u32; 2],
    scale_offset: [u32; 2],
    scale_nbytes: [u32; 2],
}

const fn wide([lo, hi]: [u32; 2]) -> u64 {
    lo as u64 | (hi as u64) << 32
}

impl Entry {
    fn dims(&self) -> Option<&[u32]> {
        self.shape.get(..self.ndim as usize).filter(|d| !d.is_empty())
    }

    fn int4(&self) -> Option<(usize, usize)> {
        match (Dtype::from_raw(self.dtype), self.dims()?) {
            (Some(Dtype::Q4), &[n, k]) => Some((n as usize, k as usize)),
            _ => None,
        }
    }

    fn is(&self, name: &Name) -> bool {
        self.name.split(|&b| b == 0).next() == Some(name.as_bytes())
    }
}

pub struct Tensor<'a> {
    pub dtype: Dtype,
    pub dims: &'a [u32],
    pub data: &'a [u8],
    pub scales: &'a [u8],
    pub group: usize,
    pub unpacked: Option<(&'a [i8], &'a [f32])>,
}

#[derive(Clone, Copy, Default)]
pub struct Unpacked<'a> {
    pub q: &'a [i8],
    pub s: &'a [f32],
}

pub struct Int4<'a> {
    pub n: usize,
    pub k: usize,
    pub group: usize,
    pub packed: &'a [u8],
    pub scales: &'a [u8],
}

pub struct Tensors<'a> {
    image: &'a [u8],
    dir: &'a [Entry],
    unpacked: Unpacked<'a>,
}

pub type Header = (u32, [u32; 16]);

impl<'a> Tensors<'a> {
    pub fn parse(image: &'a [u8], unpacked: Unpacked<'a>) -> Result<(Header, Self)> {
        let head = image.get(..HEADER_BYTES).filter(|h| h.starts_with(b"TSTT")).ok_or(Error::Magic)?;
        let [version, count, hp @ ..] = pod_read_unaligned::<[u32; 18]>(&head[4..]);
        if !matches!(version, 1 | 2) {
            return Err(Error::Version(version));
        }
        let fits = (image.len() - HEADER_BYTES) / size_of::<Entry>();
        if !(1..=fits).contains(&(count as usize)) {
            return Err(Error::TensorCount(count));
        }
        let dir = cast(&image[HEADER_BYTES..][..count as usize * size_of::<Entry>()])?;
        let tensors = Self { image, dir, unpacked };
        dir.iter().try_for_each(|e| tensors.check(e))?;
        Ok(((version, hp), tensors))
    }

    fn check(&self, e: &Entry) -> Result<()> {
        let fail = |why| Err(Error::Malformed(Name::entry(&e.name), why));
        if !e.name.contains(&0) {
            return fail("name not nul-terminated");
        }
        let (Some(dtype), Some(dims)) = (Dtype::from_raw(e.dtype), e.dims()) else {
            return fail("bad dtype or ndim");
        };
        let Some(elems) = dims
            .iter()
            .try_fold(1u64, |n, &s| (1..=1 << 24).contains(&s).then(|| n * u64::from(s)).filter(|&n| n <= 1 << 32))
        else {
            return fail("bad shape");
        };
        let bytes = match dtype {
            Dtype::F32 => 4 * elems,
            Dtype::F16 => 2 * elems,
            Dtype::I8 | Dtype::Bytes => elems,
            Dtype::Q4 if elems % 2 == 0 => elems / 2,
            Dtype::Q4 => return fail("odd int4 element count"),
        };
        if wide(e.nbytes) != bytes || !self.inside(wide(e.offset), bytes) {
            return fail("payload size, alignment or position");
        }
        let &[n, k] = dims else {
            return if matches!(dtype, Dtype::I8 | Dtype::Q4) {
                fail("quantized tensor is not a matrix")
            } else {
                Ok(())
            };
        };
        let g = e.group;
        let scale = |width| u64::from(n) * u64::from(k / g) * width;
        let valid =
            |width| g >= 16 && g.is_multiple_of(16) && k.is_multiple_of(g) && wide(e.scale_nbytes) == scale(width);
        match dtype {
            Dtype::I8 if !valid(4) || !self.inside(wide(e.scale_offset), wide(e.scale_nbytes)) => {
                fail("bad scale block")
            }
            Dtype::Q4 if !valid(2) || !self.inside(wide(e.scale_offset), wide(e.scale_nbytes)) => {
                fail("bad scale block")
            }
            _ => Ok(()),
        }
    }

    fn inside(&self, offset: u64, len: u64) -> bool {
        offset.is_multiple_of(64) && offset.checked_add(len).is_some_and(|end| end <= self.image.len() as u64)
    }

    fn bytes_at(&self, offset: [u32; 2], len: [u32; 2]) -> &'a [u8] {
        &self.image[wide(offset) as usize..][..wide(len) as usize]
    }

    pub fn find(&self, name: Name) -> Option<Tensor<'a>> {
        let at = self.dir.iter().position(|e| e.is(&name))?;
        let e = &self.dir[at];
        Some(Tensor {
            dtype: Dtype::from_raw(e.dtype)?,
            dims: e.dims()?,
            data: self.bytes_at(e.offset, e.nbytes),
            scales: self.bytes_at(e.scale_offset, e.scale_nbytes),
            group: e.group as usize,
            unpacked: self.unpacked_at(at),
        })
    }

    pub fn int4(&self) -> impl Iterator<Item = Int4<'a>> + '_ {
        self.dir.iter().filter_map(|e| {
            let (n, k) = e.int4()?;
            Some(Int4 {
                n,
                k,
                group: e.group as usize,
                packed: self.bytes_at(e.offset, e.nbytes),
                scales: self.bytes_at(e.scale_offset, e.scale_nbytes),
            })
        })
    }

    fn unpacked_at(&self, at: usize) -> Option<(&'a [i8], &'a [f32])> {
        let (n, k) = self.dir[at].int4()?;
        let (q0, s0) = self.dir[..at].iter().filter_map(Entry::int4).fold((0, 0), |(q, s), (n, k)| (q + n * k, s + n));
        Some((self.unpacked.q.get(q0..q0 + n * k)?, self.unpacked.s.get(s0..s0 + n)?))
    }

    pub fn get(&self, name: Name) -> Result<Tensor<'a>> {
        self.find(name).ok_or(Error::Missing(name))
    }

    pub fn f32s_opt(&self, name: Name, count: usize) -> Result<Option<&'a [f32]>> {
        self.find(name)
            .map(|t| match t.dtype {
                Dtype::F32 if t.data.len() == count * size_of::<f32>() => cast(t.data),
                _ => Err(Error::Shape(name)),
            })
            .transpose()
    }

    pub fn f32s(&self, name: Name, count: usize) -> Result<&'a [f32]> {
        self.f32s_opt(name, count)?.ok_or(Error::Missing(name))
    }

    pub fn bytes(&self, name: Name) -> Result<&'a [u8]> {
        let t = self.get(name)?;
        match (t.dtype, t.dims) {
            (Dtype::Bytes, [_]) => Ok(t.data),
            _ => Err(Error::Shape(name)),
        }
    }
}

pub fn cast<T: AnyBitPattern>(bytes: &[u8]) -> Result<&[T]> {
    try_cast_slice(bytes).map_err(|_| Error::Align)
}
