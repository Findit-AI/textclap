//! textclap — CLAP (Contrastive Language-Audio Pre-training) inference library.
//!
//! See `docs/superpowers/specs/` for the full design spec.
//!
//! # `unsafe` policy
//!
//! The scalar reference is always available, and the rest of the crate is
//! `unsafe`-free by convention. SIMD backends in `simd` use `unsafe`
//! exclusively for `core::arch::*` intrinsics, gated behind runtime CPU
//! feature detection (`is_*_feature_detected!`). The
//! [`unsafe_op_in_unsafe_fn`] lint requires every intrinsic call inside an
//! `unsafe fn` to sit in an explicit `unsafe { ... }` block with its own
//! `// SAFETY:` justification — no implicit `unsafe`-fn body inheritance.
//!
//! [`unsafe_op_in_unsafe_fn`]: https://doc.rust-lang.org/rustc/lints/listing/deny-by-default.html#unsafe-op-in-unsafe-fn

#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(docsrs, feature(doc_auto_cfg))]

mod audio;
// Checkpoint-directory layout constants + the Apple-Silicon backend probe the
// auto-routing `from_dir` constructors share. The MLX probe inside is further
// target-gated; the ONNX filename constants are always available.
mod backend_select;
mod clap;
mod error;
mod mel;
// MLX (`mlxrs`) inference backend — Apple Silicon only. Crate-internal: reached
// through the platform auto-routing in the `from_dir` constructors on
// `AudioEncoder` / `TextEncoder` / `Clap` (there is no public MLX entry point and
// no `mlx` feature — the backend is chosen by platform, see Cargo.toml). `mlxrs`
// binds the MLX C++ runtime and has no other target, so the backend exists
// nowhere else.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod mlx;
mod options;
mod simd;
mod text;

pub use crate::{
  audio::{AudioEncoder, WindowEmbedding},
  clap::{Clap, Embedding, LabeledScore, LabeledScoreOwned},
  error::{Error, Result},
  options::{ChunkingOptions, GraphOptimizationLevel, Options},
  text::TextEncoder,
};

/// Bytes of the pinned Xenova `tokenizer.json` shipped with the crate (~2 MB).
/// SHA256 verified in CI against `models/MODELS.sha256`. Exposed for callers who
/// want to construct the encoders via `from_memory`; for typical use, prefer the
/// bundled-tokenizer constructors `Clap::from_onnx_files` and
/// `TextEncoder::from_onnx_file`.
pub const BUNDLED_TOKENIZER: &[u8] = include_bytes!("../models/tokenizer.json");
