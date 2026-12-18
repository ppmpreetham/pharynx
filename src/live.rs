use std::fmt;
use std::io::{self, BufWriter, IsTerminal, Read, Write};
use std::path::Path;

use miette::{IntoDiagnostic, Result, WrapErr};
use pharynx::{Model, Params, SAMPLE_RATE, Segment, Segmenter, Session, Text, read_wav};
use rayon::ThreadPool;

const BLOCK: usize = SAMPLE_RATE / 4;

pub struct Live<'s, 'm, 'a> {
    session: &'s mut Session<'m, 'a>,
    pool: &'s ThreadPool,
    segmenter: Segmenter,
    out: BufWriter<io::Stdout>,
    partial: Vec<u8>,
    shown: usize,
    terminal: bool,
}

impl<'s, 'm, 'a> Live<'s, 'm, 'a> {
    pub fn new(session: &'s mut Session<'m, 'a>, pool: &'s ThreadPool) -> Self {
        Self {
            session,
            pool,
            segmenter: Segmenter::new(&Params::default()),
            out: BufWriter::new(io::stdout()),
            partial: Vec::new(),
            shown: 0,
            terminal: io::stderr().is_terminal(),
        }
    }

    pub fn run(&mut self, input: &str) -> Result<f64> {
        let samples = if input == "-" { self.stdin()? } else { self.file(Path::new(input))? };
        let mut failed = None;
        let Self { session, pool, segmenter, out, terminal, .. } = self;
        segmenter.flush(|segment| keep(&mut failed, finish(session, pool, out, *terminal, &segment)));
        failed.map_or(Ok(samples as f64 / SAMPLE_RATE as f64), Err)
    }

    fn file(&mut self, path: &Path) -> Result<usize> {
        let mut audio = Vec::new();
        read_wav(path, &mut audio).wrap_err_with(|| format!("cannot read {}", path.display()))?;
        audio.chunks(BLOCK).try_for_each(|block| self.step(block))?;
        Ok(audio.len())
    }

    fn stdin(&mut self) -> Result<usize> {
        let (mut bytes, mut block, mut held, mut total) = ([0u8; 2 * BLOCK], [0.0f32; BLOCK], 0, 0);
        let mut input = io::stdin().lock();
        loop {
            let n = input.read(&mut bytes[held..]).into_diagnostic()?;
            if n == 0 {
                return Ok(total);
            }
            let have = held + n;
            let samples = have / 2;
            block[..samples].iter_mut().zip(bytes.as_chunks::<2>().0).for_each(|(s, &b)| {
                *s = f32::from(i16::from_le_bytes(b)) / 32_768.0;
            });
            self.step(&block[..samples])?;
            total += samples;
            held = have % 2;
            bytes.copy_within(have - held..have, 0);
        }
    }

    fn step(&mut self, block: &[f32]) -> Result<()> {
        let mut failed = None;
        let Self { session, pool, segmenter, out, terminal, .. } = self;
        segmenter.feed(block, |segment| keep(&mut failed, finish(session, pool, out, *terminal, &segment)));
        if let Some(report) = failed {
            return Err(report);
        }
        if self.segmenter.has_speech() && self.segmenter.version() != self.shown {
            self.shown = self.segmenter.version();
            self.partial.clear();
            let audio = self.segmenter.current().audio;
            let (session, partial) = (&mut *self.session, &mut self.partial);
            self.pool.install(|| session.transcribe(audio, &mut Text::new(&mut *partial)))?;
            let text = String::from_utf8_lossy(&self.partial);
            if self.terminal {
                eprint!("\r\x1b[2K~ {text}");
            } else {
                eprintln!("~ {text}");
            }
        }
        Ok(())
    }
}

fn keep(failed: &mut Option<miette::Report>, result: Result<()>) {
    if let Err(report) = result {
        failed.get_or_insert(report);
    }
}

fn finish(
    session: &mut Session<'_, '_>,
    pool: &ThreadPool,
    out: &mut BufWriter<io::Stdout>,
    terminal: bool,
    segment: &Segment<'_>,
) -> Result<()> {
    if terminal {
        eprint!("\r\x1b[2K");
    }
    let (start, end) = (segment.start, segment.start + segment.audio.len());
    write!(out, "[{} - {}] ", Clock(start), Clock(end)).into_diagnostic()?;
    pool.install(|| session.transcribe(segment.audio, &mut Text::new(&mut *out)))?;
    writeln!(out).and_then(|()| out.flush()).into_diagnostic()
}

struct Clock(usize);

impl fmt::Display for Clock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let centis = self.0 / (SAMPLE_RATE / 100);
        write!(f, "{}:{:02}.{:02}", centis / 6000, centis / 100 % 60, centis % 100)
    }
}

pub fn stream(model: &Model<'_>, pool: &ThreadPool, input: &str) -> Result<f64> {
    let mut stream = model.stream()?;
    let mut out = BufWriter::new(io::stdout());
    let mut text = Text::new(&mut out);
    let mut feed = |block: &[f32]| -> Result<()> {
        pool.install(|| stream.push(block, &mut text))?;
        text.flush().into_diagnostic()
    };
    let samples = if input == "-" {
        let (mut bytes, mut block, mut held, mut total) = ([0u8; 2 * BLOCK], [0.0f32; BLOCK], 0, 0);
        let mut stdin = io::stdin().lock();
        loop {
            let n = stdin.read(&mut bytes[held..]).into_diagnostic()?;
            if n == 0 {
                break total;
            }
            let have = held + n;
            block[..have / 2].iter_mut().zip(bytes.as_chunks::<2>().0).for_each(|(s, &b)| {
                *s = f32::from(i16::from_le_bytes(b)) / 32_768.0;
            });
            feed(&block[..have / 2])?;
            total += have / 2;
            held = have % 2;
            bytes.copy_within(have - held..have, 0);
        }
    } else {
        let mut audio = Vec::new();
        read_wav(Path::new(input), &mut audio).wrap_err_with(|| format!("cannot read {input}"))?;
        audio.chunks(BLOCK).try_for_each(&mut feed)?;
        audio.len()
    };
    pool.install(|| stream.finish(&mut text))?;
    let out = text.into_inner();
    writeln!(out).and_then(|()| out.flush()).into_diagnostic()?;
    Ok(samples as f64 / SAMPLE_RATE as f64)
}
