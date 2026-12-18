mod live;

use std::env;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Stdout, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use miette::{IntoDiagnostic, Result, WrapErr, miette};
use pharynx::{Image, Model, Options, SAMPLE_RATE, Session, Text, read_wav, spans};
use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::live::Live;

const USAGE: &str = "usage: pharynx [live | stream] -m model.tstt [-t threads] [--ctc] [--attn-f32] [--q4-grouped] [--chunk] [--chunk-s S] (-l list.tsv | file.wav ... | live: file.wav or - for 16 kHz s16le on stdin)";
const DEFAULT_CHUNK_S: f32 = 20.0;

struct Runner<'m, 'a> {
    session: Session<'m, 'a>,
    pool: ThreadPool,
    chunk: Option<f32>,
    audio: Vec<f32>,
    out: BufWriter<Stdout>,
    seconds: f64,
    compute: Duration,
    failed: bool,
}

impl Runner<'_, '_> {
    fn file(&mut self, id: Option<&str>, path: &Path) {
        if let Err(report) = self.try_file(id, path) {
            eprintln!("{report:?}");
            self.failed = true;
        }
    }

    fn try_file(&mut self, id: Option<&str>, path: &Path) -> Result<()> {
        read_wav(path, &mut self.audio).wrap_err_with(|| format!("cannot read {}", path.display()))?;
        if let Some(id) = id {
            write!(self.out, "{id}\t").into_diagnostic()?;
        }
        let Self { session, pool, chunk, audio, out, .. } = self;
        let mut text = Text::new(&mut *out);
        let start = Instant::now();
        pool.install(|| match chunk {
            Some(seconds) => spans(audio, *seconds).try_for_each(|span| {
                text.gap();
                session.transcribe(&audio[span], &mut text)
            }),
            None => session.transcribe(audio, &mut text),
        })
        .wrap_err_with(|| format!("{}: transcription failed", path.display()))?;
        self.compute += start.elapsed();
        self.seconds += self.audio.len() as f64 / SAMPLE_RATE as f64;
        writeln!(self.out).and_then(|()| self.out.flush()).into_diagnostic()
    }

    fn list(&mut self, path: &Path) -> Result<()> {
        let mut reader = BufReader::new(
            File::open(path).into_diagnostic().wrap_err_with(|| format!("cannot open {}", path.display()))?,
        );
        let mut line = String::new();
        while reader.read_line(&mut line).into_diagnostic()? > 0 {
            let mut fields = line.trim_end_matches(['\r', '\n']).split('\t').filter(|f| !f.is_empty());
            if let (Some(id), Some(wav)) = (fields.next(), fields.next()) {
                self.file(Some(id), Path::new(wav));
            }
            line.clear();
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1).peekable();
    let mode = args.next_if(|a| a == "live" || a == "stream");
    let (mut model, mut list, mut threads, mut options, mut chunk) = (None, None, 1, Options::default(), None);
    let mut grouped = false;
    while let Some(flag) = args.next_if(|a| a.starts_with('-') && a != "-") {
        let mut value = || args.next().ok_or_else(|| miette!("{flag} needs a value\n{USAGE}"));
        match flag.as_str() {
            "-m" => model = Some(PathBuf::from(value()?)),
            "-l" => list = Some(PathBuf::from(value()?)),
            "-t" => threads = value()?.parse::<usize>().into_diagnostic().wrap_err("-t needs a thread count")?,
            "--ctc" => options.ctc = true,
            "--attn-f32" => options.f32_attention = true,
            "--q4-grouped" => grouped = true,
            "--chunk" => chunk = chunk.or(Some(DEFAULT_CHUNK_S)),
            "--chunk-s" => chunk = Some(value()?.parse::<f32>().into_diagnostic().wrap_err("--chunk-s needs seconds")?),
            "--version" => {
                println!("pharynx {}", env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            _ => return Err(miette!("unknown option {flag}\n{USAGE}")),
        }
    }
    let path = model.ok_or_else(|| miette!("{USAGE}"))?;
    if list.is_none() && args.peek().is_none() {
        return Err(miette!("{USAGE}"));
    }
    let start = Instant::now();
    let image = Image::read(&path).into_diagnostic().wrap_err_with(|| format!("cannot read {}", path.display()))?;
    let image = if grouped { image } else { image.unpack_int4()? };
    let model = Model::parse(&image, options)?;
    let load = start.elapsed();
    if let Some(mode) = mode {
        let input = args.next().ok_or_else(|| miette!("{USAGE}"))?;
        let pool = ThreadPoolBuilder::new().num_threads(threads.max(1)).build().into_diagnostic()?;
        let start = Instant::now();
        let seconds = if mode == "stream" {
            live::stream(&model, &pool, &input)?
        } else {
            Live::new(&mut model.session(), &pool).run(&input)?
        };
        let compute = start.elapsed().as_secs_f64();
        eprintln!("[pharynx] {mode}: {seconds:.2} s of audio in {compute:.3} s, model {model}");
        return Ok(());
    }
    let mut run = Runner {
        session: model.session(),
        pool: ThreadPoolBuilder::new().num_threads(threads.max(1)).build().into_diagnostic()?,
        chunk,
        audio: Vec::new(),
        out: BufWriter::new(io::stdout()),
        seconds: 0.0,
        compute: Duration::ZERO,
        failed: false,
    };
    match &list {
        Some(list) => run.list(list)?,
        None => args.for_each(|wav| run.file(None, Path::new(&wav))),
    }
    let compute = run.compute.as_secs_f64();
    eprintln!("[pharynx] {model} threads={}", run.pool.current_num_threads());
    eprintln!(
        "[pharynx] load {:.1} ms, audio {:.2} s, compute {compute:.3} s, RTF {:.5}",
        load.as_secs_f64() * 1e3,
        run.seconds,
        if run.seconds > 0.0 { compute / run.seconds } else { 0.0 },
    );
    eprintln!(
        "[pharynx] session heap: work memory and position cache {:.2} MiB",
        run.session.bytes() as f64 / f64::from(1 << 20)
    );
    if run.failed { Err(miette!("some files failed")) } else { Ok(()) }
}
