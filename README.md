# pharynx

Speech to text that runs on your own computer, written in safe Rust.

pharynx is a small speech recognition engine for
NVIDIA's NeMo models (Conformer-CTC and FastConformer TDT/CTC), ported from [tstt](https://github.com/spelabs-ai/tstt). It runs offline on the CPU, with no GPU and no
network. Given the same model and audio, it writes the same transcripts as tstt.

- **Safe Rust only:** the crates forbid `unsafe`.
- **Little memory:** weights are used in place from the model file, and each transcription reuses one block of
  work memory.
- **Fast:** int8 matrix kernels on AVX2, and the same speed as tstt on the 110M model (see below).

## Build

You need Rust 1.88 or newer.

```sh
cargo build --release      # target/release/pharynx
```

On x86-64 the build targets `x86-64-v3` (AVX2 and FMA: Intel Haswell or AMD Zen and newer), as set in
`.cargo/config.toml`. To build for an older CPU, delete that file. The binary then runs anywhere, with slower
kernels.

## Get a model

pharynx reads `.tstt` model files. To make one, download NVIDIA's checkpoint and convert it with the tstt
converter, which needs Python 3.10+ with `numpy`, `pyyaml` and `torch`:

```sh
mkdir -p models/accurate
curl -fL https://huggingface.co/nvidia/parakeet-tdt_ctc-110m/resolve/main/parakeet-tdt_ctc-110m.nemo \
  -o models/accurate.nemo && tar -xf models/accurate.nemo -C models/accurate
python others/tstt/tools/convert.py models/accurate models/accurate.q8.tstt --quant q8 --fold-ln --tdt
```

## Transcribe

The input must be a 16 kHz WAV file (16-bit PCM or float32, mono or stereo). To convert any audio file:
`ffmpeg -i input.m4a -ar 16000 -ac 1 -c:a pcm_s16le hello.wav`.

```sh
pharynx -m models/accurate.q8.tstt hello.wav             # prints the transcript
pharynx -m models/accurate.q8.tstt -t 4 a.wav b.wav      # 4 threads, several files
pharynx -m models/accurate.q8.tstt -l list.tsv           # rows "id<TAB>path" -> "id<TAB>transcript"
pharynx -m models/accurate.q8.tstt --chunk long.wav      # split long recordings at pauses
```

Transcripts go to stdout. Timing and memory go to stderr. More options:

| option                   | effect                                                                    |
| ------------------------ | ------------------------------------------------------------------------- |
| `-t N`                   | use N threads (default 1); the output is the same for any N               |
| `--ctc`                  | use the CTC head even if the model has a TDT head                         |
| `--chunk`, `--chunk-s S` | split long audio at pauses into windows of at most S seconds (default 20) |
| `--attn-f32`             | run the attention products in f32 instead of int8 (for comparisons)       |

## Use it as a library

```rust
let image = pharynx::Image::read("models/accurate.q8.tstt".as_ref())?;
let model = pharynx::Model::parse(image.bytes(), pharynx::Options::default())?;
let (mut session, mut audio) = (model.session(), Vec::new());
pharynx::read_wav("hello.wav".as_ref(), &mut audio)?;
let mut text = pharynx::Text::new(std::io::stdout().lock());
session.transcribe(&audio, &mut text)?;
```

One model can serve many sessions. A session keeps its work memory between calls, so after the first long file
it allocates nothing.

## Benchmark: 110M model, tstt vs pharynx

The 110M model is `parakeet-tdt_ctc-110m` as int8, a FastConformer with a TDT decoder. Both engines ran on the
same laptop (AMD Ryzen 7 5800U) with the same files. tstt was built as its Makefile builds it (`-O3`, with its
AVX2 kernels chosen at run time) and used its fastest default settings.

Time to transcribe, in seconds of compute (model loading and WAV reading not included), median of 3 runs:

| audio | threads |  tstt | pharynx | tstt ÷ pharynx |
| ----- | ------: | ----: | ------: | -------------: |
| 5 s   |       1 | 0.161 | 0.157 |     1.03 |
| 5 s   |       8 | 0.045 | 0.066 |     0.68 |
| 35 s  |       1 | 1.247 | 1.156 |     1.08 |
| 35 s  |       4 | 0.487 | 0.476 |     1.02 |
| 35 s  |       8 | 0.363 | 0.383 |     0.95 |
| 120 s |       1 | 5.454 | 5.462 |     1.00 |
| 120 s |       4 | 2.256 | 2.177 |     1.04 |
| 120 s |       8 | 1.802 | 1.895 |     0.95 |

Above 1 means pharynx is faster. On one thread pharynx is as fast as tstt. With 8 threads it is up to 5% slower,
and on very short clips about a third slower.

Peak memory of the whole process (working set), in MiB:

| audio | threads |  tstt | pharynx |
| ----- | ------: | ----: | ------: |
| 35 s  |       1 | 138.6 | 138.8 |
| 120 s |       1 | 168.5 | 171.4 |
| 35 s  |       8 | 147.1 | 141.3 |
| 120 s |       8 | 196.9 | 176.1 |

Memory is the same on one thread. With threads, pharynx uses up to 20 MiB less on long audio because it works on
one attention head at a time.

About these numbers:

- **Random weights.** The model has the real model's exact shapes (the file is 116.5 MB like the real one), but
  random weights, because the real checkpoint was not available on the test machine. Speed and memory depend on
  the shapes, not the weight values. With real speech, the TDT decoder may output a different number of tokens.
- **Laptop noise.** The laptop slows down under load, so read differences under about 10% as ties.

## Layout

```
crates/pharynx/   the engine (library)
src/main.rs       the pharynx command line
others/tstt/      tstt, the original C engine, used as the reference
```

## License

See [LICENSE](LICENSE). tstt, in `others/tstt`, keeps its own license.
