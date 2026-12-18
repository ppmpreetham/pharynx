# pharynx

Speech to text that runs on your own computer, written in safe Rust.

pharynx is a small speech recognition engine for
NVIDIA's NeMo models (Conformer-CTC and FastConformer TDT/CTC), ported from [tstt](https://github.com/spelabs-ai/tstt). It runs offline on the CPU, with no GPU and no
network. Given the same model and audio, it writes the same transcripts as tstt.

- **Safe Rust only:** the crates forbid `unsafe`.
- **Little memory:** weights are used in place from the model file, and each transcription reuses one block of
  work memory.
- **Fast:** int8 matrix kernels on AVX2 and NEON, and the same speed as tstt on the 110M model (see below).

## Build

You need Rust 1.88 or newer.

```sh
cargo build --release      # target/release/pharynx
```

On x86-64 the build targets `x86-64-v3` (AVX2 and FMA: Intel Haswell or AMD Zen and newer), as set in
`.cargo/config.toml`. To build for an older CPU, delete that file. The binary then runs anywhere, with slower
kernels.

On ARM64 the int8 kernels use NEON. On Apple Silicon they also use the dot-product instruction (`sdot`), because
Rust targets the M1 by default there. On other ARM CPUs that have it (Raspberry Pi 5, AWS Graviton, recent
phones), build with `RUSTFLAGS="-C target-cpu=native" cargo build --release` to get `sdot` as well.

## Get a model

pharynx reads `.tstt` model files. To make one, download NVIDIA's checkpoint and convert it with
`tools/convert.py`, which needs Python 3.10+ with `numpy`, `pyyaml` and `torch`:

```sh
mkdir -p models/accurate
curl -fL https://huggingface.co/nvidia/parakeet-tdt_ctc-110m/resolve/main/parakeet-tdt_ctc-110m.nemo \
  -o models/accurate.nemo && tar -xf models/accurate.nemo -C models/accurate
python tools/convert.py models/accurate models/accurate.q8.tstt --quant q8 --fold-ln --tdt
```

`tools/convert.py` is tstt's converter with one addition: it also converts NeMo's cache-aware streaming
FastConformers (`att_context_style: chunked_limited`, causal convolutions and subsampling) and records their chunk
size and left context in the file, for `pharynx stream` (below). For models with several look-aheads, pick one
with `--lookahead N` (default 0). These files work like any other model for whole files too.

## Transcribe

The input must be a 16 kHz WAV file (16-bit PCM or float32, mono or stereo). To convert any audio file:
`ffmpeg -i input.m4a -ar 16000 -ac 1 -c:a pcm_s16le hello.wav`.

```sh
pharynx -m models/accurate.q8.tstt hello.wav             # prints the transcript
pharynx -m models/accurate.q8.tstt -t 4 a.wav b.wav      # 4 threads, several files
pharynx -m models/accurate.q8.tstt -l list.tsv           # rows "id<TAB>path" -> "id<TAB>transcript"
pharynx -m models/accurate.q8.tstt --chunk long.wav      # split long recordings at pauses
pharynx live -m models/accurate.q8.tstt talk.wav         # utterance by utterance, with partial results
arecord -f S16_LE -r 16000 -c 1 -t raw | pharynx live -m models/accurate.q8.tstt -   # Linux microphone
pharynx stream -m models/streaming.q8.tstt talk.wav      # true streaming (streaming models only)
```

Transcripts go to stdout. Timing and memory go to stderr. More options:

| option                   | effect                                                                    |
| ------------------------ | ------------------------------------------------------------------------- |
| `-t N`                   | use N threads (default 1); the output is the same for any N               |
| `--ctc`                  | use the CTC head even if the model has a TDT head                         |
| `--chunk`, `--chunk-s S` | split long audio at pauses into windows of at most S seconds (default 20) |
| `--attn-f32`             | run the attention products in f32 instead of int8 (for comparisons)       |
| `--q4-grouped`           | keep int4 weights grouped instead of converting them to int8 at load      |

**Live mode** (`pharynx live`) works with any model. It reads a WAV file or raw 16 kHz 16-bit mono audio on
stdin (`-`) and splits it into utterances at pauses, like tstt's live demo. As it goes, it re-decodes the utterance
in progress and shows the partial text on stderr. Each finished utterance goes to stdout with its time range, for
example `[0:04.40 - 0:08.20] hello world`.

**Streaming** (`pharynx stream`) needs a model converted from a NeMo cache-aware streaming checkpoint. Audio is
processed one chunk of encoder frames at a time, and text is printed as soon as each chunk is decoded. The result
is the same as transcribing the whole file with that model. This has been checked on small random models with the
streaming layout, but not yet on a real NeMo streaming checkpoint.

int4 files are converted to per-channel int8 at load, as tstt does: about twice as fast, at the cost of holding
those weights in memory. `--q4-grouped` keeps them packed instead.

## Use it as a library

```rust
let image = pharynx::Image::read("models/accurate.q8.tstt".as_ref())?.unpack_int4()?;
let model = pharynx::Model::parse(&image, pharynx::Options::default())?;
let (mut session, mut audio) = (model.session(), Vec::new());
pharynx::read_wav("hello.wav".as_ref(), &mut audio)?;
let mut text = pharynx::Text::new(std::io::stdout().lock());
session.transcribe(&audio, &mut text)?;
```

One model can serve many sessions. A session keeps its work memory between calls, so after the first long file
it allocates nothing. For streaming models, `model.stream()?` gives a `Stream`: call `push(&samples, &mut text)` as
audio arrives and `finish(&mut text)` at the end. It allocates all its memory when it is created.

## Benchmark: 110M model, tstt vs pharynx

The 110M model is `parakeet-tdt_ctc-110m` as int8, a FastConformer with a TDT decoder. Both engines ran on the
same laptop (AMD Ryzen 7 5800U) with the same files. tstt was built as its Makefile builds it (`-O3`, with its
AVX2 kernels chosen at run time) and used its fastest default settings.

Time to transcribe, in seconds of compute (model loading and WAV reading not included), median of 3 runs:

| audio | threads |  tstt | pharynx | tstt ÷ pharynx |
| ----- | ------: | ----: | ------: | -------------: |
| 5 s   |       1 | 0.203 |   0.181 |           1.12 |
| 5 s   |       4 | 0.069 |   0.078 |           0.88 |
| 5 s   |       8 | 0.050 |   0.067 |           0.75 |
| 35 s  |       1 | 1.419 |   1.319 |           1.08 |
| 35 s  |       4 | 0.558 |   0.490 |           1.14 |
| 35 s  |       8 | 0.399 |   0.413 |           0.97 |
| 120 s |       1 | 6.062 |   5.865 |           1.03 |
| 120 s |       4 | 2.349 |   2.256 |           1.04 |
| 120 s |       8 | 1.804 |   1.860 |           0.97 |

Above 1 means pharynx is faster. On 35 s and 120 s of audio, pharynx is 3–14% faster up to 4 threads and 3%
slower with 8. On a 5 s clip it is 12% faster on one thread but 12–25% slower with threads, where tstt's
busy-waiting worker threads hand off small jobs faster than rayon's.

Peak memory of the whole process (working set), in MiB:

| audio | threads |  tstt | pharynx |
| ----- | ------: | ----: | ------: |
| 35 s  |       1 | 138.7 |   137.5 |
| 120 s |       1 | 168.4 |   165.6 |
| 35 s  |       8 | 146.9 |   141.8 |
| 120 s |       8 | 196.9 |   174.0 |

pharynx uses slightly less memory on one thread, and up to 23 MiB less with 8 threads.

About these numbers:

- **Random weights.** The model has the real model's exact shapes (the file is 116.5 MB like the real one), but
  random weights, because the real checkpoint was not available on the test machine. Speed and memory depend on
  the shapes, not the weight values. With real speech, the TDT decoder may output a different number of tokens.
- **Laptop noise.** The laptop slows down under load, and the spread between repeated runs of one measurement
  reached 57% in this run, so read differences under about 10% as ties. The two engines ran one after the other for
  every measurement, so both saw the same conditions.

## Layout

```
crates/pharynx/   the engine (library)
src/              the pharynx command line (live and stream modes in src/live.rs)
tools/convert.py  NeMo checkpoint to .tstt converter, with streaming models
others/tstt/      tstt, the original C engine, used as the reference
```

## License

See [LICENSE](LICENSE). tstt, in `others/tstt`, keeps its own license.
