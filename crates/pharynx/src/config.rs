pub const SAMPLE_RATE: usize = 16_000;
pub const MAX_SAMPLES: usize = SAMPLE_RATE * 3600;

pub const N_MEL: usize = 80;
pub const N_FFT: usize = 512;
pub const HOP: usize = 160;
pub const WIN: usize = 400;
pub const N_BIN: usize = N_FFT / 2 + 1;

pub const HEADER_BYTES: usize = 76;
pub const MAX_LAYERS: usize = 32;
pub const MAX_KERNEL: usize = 255;
pub const MAX_HEAD_DIM: usize = 256;
pub const MAX_MODEL_WIDTH: usize = 4096;
pub const MAX_DURATIONS: usize = 16;

pub const SUB_CHUNK: usize = 8;
pub const CTC_STRIP: usize = 16;
pub const JOINT_BATCH: usize = 4;
pub const GEMM_ROWS: usize = 8;
pub const GEMM_COLS: usize = 64;
pub const QUERIES_PER_THREAD: usize = 4;
pub const POSITION_CACHE_BYTES: usize = 16 << 20;

pub const WORD_MARK: &[u8] = "\u{2581}".as_bytes();
