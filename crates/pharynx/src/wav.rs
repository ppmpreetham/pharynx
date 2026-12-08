use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

use crate::config::SAMPLE_RATE;
use crate::error::{Error, Result};

#[derive(Clone, Copy)]
enum Encoding {
    Pcm16,
    Float32,
}

#[derive(Clone, Copy)]
struct Format {
    encoding: Encoding,
    channels: usize,
}

const fn le16(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

const fn le32(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

impl Format {
    fn parse(b: &[u8]) -> Result<Self> {
        let tag = match le16(b, 0) {
            0xFFFE if b.len() >= 26 => le16(b, 24),
            tag => tag,
        };
        let encoding = match (tag, le16(b, 14)) {
            (1, 16) => Encoding::Pcm16,
            (3, 32) => Encoding::Float32,
            _ => return Err(Error::Wav),
        };
        let channels = usize::from(le16(b, 2));
        match (le32(b, 4) as usize, channels) {
            (SAMPLE_RATE, 1 | 2) => Ok(Self { encoding, channels }),
            _ => Err(Error::Wav),
        }
    }

    fn sample(self, b: &[u8]) -> f32 {
        match self.encoding {
            Encoding::Pcm16 => f32::from(le16(b, 0).cast_signed()) / 32_768.0,
            Encoding::Float32 => f32::from_bits(le32(b, 0)),
        }
    }

    fn read(self, mut data: impl Read, out: &mut Vec<f32>) -> Result<()> {
        let width = match self.encoding {
            Encoding::Pcm16 => 2,
            Encoding::Float32 => 4,
        };
        let frame = width * self.channels;
        let mut buf = [0u8; 4096];
        loop {
            let n = fill(&mut data, &mut buf)?;
            out.extend(
                buf[..n]
                    .chunks_exact(frame)
                    .map(|f| f.chunks_exact(width).map(|s| self.sample(s)).sum::<f32>() / self.channels as f32),
            );
            if n < buf.len() {
                return Ok(());
            }
        }
    }
}

fn fill(r: &mut impl Read, buf: &mut [u8]) -> io::Result<usize> {
    let mut n = 0;
    while n < buf.len() {
        match r.read(&mut buf[n..])? {
            0 => break,
            k => n += k,
        }
    }
    Ok(n)
}

pub fn read_wav(path: &Path, out: &mut Vec<f32>) -> Result<()> {
    out.clear();
    let mut r = BufReader::new(File::open(path)?);
    let mut riff = [0u8; 12];
    r.read_exact(&mut riff)?;
    if !riff.starts_with(b"RIFF") || !riff.ends_with(b"WAVE") {
        return Err(Error::Wav);
    }
    let mut format = None;
    loop {
        let mut head = [0u8; 8];
        r.read_exact(&mut head)?;
        let size = le32(&head, 4);
        let padded = u64::from(size) + u64::from(size & 1);
        match &head[..4] {
            b"fmt " => {
                let mut b = [0u8; 40];
                let body = b.get_mut(..size as usize).filter(|b| b.len() >= 16).ok_or(Error::Wav)?;
                r.read_exact(body)?;
                format = Some(Format::parse(body)?);
                io::copy(&mut r.by_ref().take(padded - u64::from(size)), &mut io::sink())?;
            }
            b"data" => return format.ok_or(Error::Wav)?.read(r.take(u64::from(size)), out),
            _ => {
                io::copy(&mut r.by_ref().take(padded), &mut io::sink())?;
            }
        }
    }
}
