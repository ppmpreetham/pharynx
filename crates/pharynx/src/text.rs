use std::io::{self, Write};

use crate::config::WORD_MARK;
use crate::error::{Error, Result};
use crate::file::Tensors;

pub struct Vocab<'a>(&'a [u8]);

impl<'a> Vocab<'a> {
    pub fn load(t: &Tensors<'a>, len: usize) -> Result<Self> {
        let blob = t.bytes(name!("vocab"))?;
        if blob.split(|&b| b == 0).count() - 1 < len {
            return Err(Error::Malformed(name!("vocab"), "fewer pieces than the vocabulary size"));
        }
        Ok(Self(blob))
    }

    pub fn piece(&self, i: usize) -> &'a [u8] {
        self.0.split(|&b| b == 0).nth(i).unwrap_or_default()
    }
}

pub struct Text<W> {
    out: W,
    line: bool,
    segment: bool,
    spaces: usize,
}

impl<W: Write> Text<W> {
    pub const fn new(out: W) -> Self {
        Self { out, line: false, segment: false, spaces: 0 }
    }

    pub fn gap(&mut self) {
        self.spaces = usize::from(self.line);
        self.segment = false;
    }

    pub fn push(&mut self, mut piece: &[u8]) -> io::Result<()> {
        while !piece.is_empty() {
            if let Some(rest) = piece.strip_prefix(WORD_MARK) {
                self.spaces += usize::from(self.segment);
                piece = rest;
                continue;
            }
            let end = piece.windows(WORD_MARK.len()).position(|w| w == WORD_MARK).unwrap_or(piece.len());
            (0..std::mem::take(&mut self.spaces)).try_for_each(|_| self.out.write_all(b" "))?;
            self.out.write_all(&piece[..end])?;
            (self.line, self.segment) = (true, true);
            piece = &piece[end..];
        }
        Ok(())
    }

    pub fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }

    pub fn into_inner(self) -> W {
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::Text;

    #[test]
    fn word_marks_become_inner_spaces_only() {
        let mut text = Text::new(Vec::new());
        ["\u{2581}he", "llo", "\u{2581}", "\u{2581}wor\u{2581}ld", "\u{2581}"]
            .iter()
            .for_each(|p| text.push(p.as_bytes()).unwrap());
        assert_eq!(text.into_inner(), b"hello  wor ld");
    }

    #[test]
    fn segments_join_with_one_space() {
        let mut text = Text::new(Vec::new());
        [["\u{2581}a\u{2581}"], ["\u{2581}\u{2581}b"]].iter().for_each(|segment| {
            text.gap();
            segment.iter().for_each(|p| text.push(p.as_bytes()).unwrap());
        });
        assert_eq!(text.into_inner(), b"a b");
    }
}
