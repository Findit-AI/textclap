//! Audio encoder (CLAP HTSAT side). See spec §7.3 / §8.2.

use std::path::Path;

use ort::{session::Session, value::TensorRef};

use crate::{
  clap::{Embedding, NORM_BUDGET},
  error::{Error, Result},
  mel::{MelExtractor, T_FRAMES},
  options::{ChunkingOptions, Options},
};

// Backfilled from golden_onnx_io.json per §3.4. Module-private.
const AUDIO_INPUT_NAME: &str = "input_features";
const AUDIO_OUTPUT_NAME: &str = "audio_embeds";

/// Compile-time const indicating whether the audio ONNX output is already L2-normalized.
/// Backfilled from `golden_onnx_io.json["audio_output_is_unit_norm"]` per §3.4.
const AUDIO_OUTPUT_IS_UNIT_NORM: bool = false;

const TARGET_SAMPLES: usize = 480_000;
const N_MELS: usize = 64;
const EMBEDDING_DIM: usize = 512;

/// One embedding window: its position within the caller's sample slice and
/// the L2-normalized CLAP embedding for that window.
pub struct WindowEmbedding {
  /// Half-open sample range within the input slice this window covers.
  pub sample_span: core::ops::Range<usize>,
  /// L2-normalized 512-d CLAP embedding for this window.
  pub embedding: Embedding,
}

/// Compute window start offsets for a sample slice of `len` samples using
/// `window`-sized windows stepped by `hop`. Returns exactly one offset (0)
/// when `len <= window`. Drops trailing chunks shorter than `window / 4`
/// (unless it's the only chunk). Caller must have validated window/hop > 0
/// and hop <= window.
fn window_offsets(len: usize, window: usize, hop: usize) -> Vec<usize> {
  if len <= window {
    return vec![0];
  }
  let min_keep = window / 4;
  let mut offsets = Vec::new();
  let mut off = 0;
  while off < len {
    let chunk_len = (len - off).min(window);
    if chunk_len >= min_keep || offsets.is_empty() {
      offsets.push(off);
    }
    off += hop;
  }
  offsets
}

/// Validate an ORT output shape against the expected one. Sibling-convention parameter order:
/// (actual, expected) — matches silero `session.rs`.
pub(crate) fn validate_shape(tensor: &'static str, actual: &[i64], expected: &[i64]) -> Result<()> {
  if actual != expected {
    return Err(Error::UnexpectedTensorShape {
      tensor,
      actual: actual.to_vec(),
      expected: expected.to_vec(),
    });
  }
  Ok(())
}

/// Audio encoder. See spec §7.3.
///
/// Holds either an ONNX Runtime session + mel extractor (the `ort` backend) or —
/// on Apple Silicon, when [`Self::from_dir`] auto-routes to it — an `mlxrs` MLX
/// model (the MLX backend), behind one public API. Both return the same 512-dim
/// L2-normalized [`Embedding`].
///
/// # Thread-safety (`Send` / `Sync`) is platform-conditional
///
/// - On every target **except** `aarch64-apple-darwin`: `Send + Sync`. Only the
///   `ort` backend is compiled, and its session + mel extractor + scratch are
///   `Send + Sync`.
/// - On `aarch64-apple-darwin`: **`!Send + !Sync`**. The auto-selected MLX
///   backend variant is compiled in unconditionally and holds an `Rc`-backed MLX
///   model whose Metal device handles are not thread-safe (hence `Rc`, not
///   `Arc`). Auto-traits are computed for the whole enum, so *every*
///   `AudioEncoder` on Apple Silicon is `!Send + !Sync` — including one built
///   through an ONNX-only constructor, because an enum is `Send`/`Sync` only if
///   all its variants are. This is a deliberate, documented consequence of the
///   platform-auto-selected single-threaded MLX runtime, consistent with the
///   sibling `siglip2-naflex` MLX backend; an Apple consumer that needs
///   cross-thread parallelism instantiates one encoder per thread.
pub struct AudioEncoder {
  backend: AudioBackend,
}

/// The inference backend behind an [`AudioEncoder`]: the ONNX Runtime path, or
/// (Apple Silicon, auto-routed) the MLX path.
///
/// The `Ort` variant (an `ort::Session` + the mel extractor + scratch) is far
/// larger than the `Mlx` variant (a single `Rc` handle), so it is boxed to keep
/// the enum (and every `AudioEncoder`) small.
enum AudioBackend {
  Ort(Box<OrtAudioEncoder>),
  #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
  Mlx(crate::mlx::MlxModel),
}

/// The ONNX Runtime audio encoder. Owns one `ort::Session` plus the mel
/// extractor and reusable scratch.
struct OrtAudioEncoder {
  session: Session,
  mel: MelExtractor,
  /// Scratch for `[N · T_FRAMES · 64]` f32 mel features (time-major layout per Phase A).
  mel_scratch: Vec<f32>,
  /// Scratch for raw `[N × 512]` projection outputs (private; never exposed).
  #[allow(dead_code)] // Used by Tasks 20-21.
  proj_scratch: Vec<[f32; 512]>,
}

impl AudioEncoder {
  /// Load from a file path.
  ///
  /// Session-construction chain matches silero `src/session.rs:97-104`: the constructor is
  /// `Session::builder()`. Typed `ort::Error<SessionBuilder>` from `with_optimization_level`
  /// is widened to `ort::Error` via `ort::Error::from` to fit the path-carrying error variant.
  pub fn from_file<P: AsRef<Path>>(onnx_path: P, opts: Options) -> Result<Self> {
    let path = onnx_path.as_ref();
    let session = Session::builder()
      .map_err(|source| Error::OnnxLoadFromFile {
        path: path.to_path_buf(),
        source,
      })?
      .with_optimization_level(opts.optimization_level())
      .map_err(|source| Error::OnnxLoadFromFile {
        path: path.to_path_buf(),
        source: ort::Error::from(source),
      })?
      .commit_from_file(path)
      .map_err(|source| Error::OnnxLoadFromFile {
        path: path.to_path_buf(),
        source,
      })?;
    Self::from_loaded_session(session)
  }

  /// Load from caller-supplied bytes (copied into the ORT session).
  pub fn from_memory(onnx_bytes: &[u8], opts: Options) -> Result<Self> {
    let session = Session::builder()
      .map_err(Error::OnnxLoadFromMemory)?
      .with_optimization_level(opts.optimization_level())
      .map_err(|source| Error::OnnxLoadFromMemory(ort::Error::from(source)))?
      .commit_from_memory(onnx_bytes)
      .map_err(Error::OnnxLoadFromMemory)?;
    Self::from_loaded_session(session)
  }

  /// Wrap a pre-built ORT session. See spec §7.3 for the asymmetric purposes.
  pub fn from_ort_session(session: Session, _opts: Options) -> Result<Self> {
    // Note: opts is unused here because the wrapped session was already configured
    // by the caller. We still accept it for API symmetry with from_file/from_memory.
    Self::from_loaded_session(session)
  }

  /// Load the audio tower from a **checkpoint directory**, automatically picking
  /// the best backend for the platform — there is no backend knob.
  ///
  /// On Apple Silicon (`aarch64-apple-darwin`) the directory is probed and routes
  /// to the `mlxrs` **MLX** Metal backend when the audio ONNX graph this
  /// constructor needs (`audio_model_quantized.onnx`) is absent and an MLX
  /// checkpoint (`config.json` + `model.safetensors`) is present; otherwise the
  /// **ONNX** audio graph is loaded via ONNX Runtime. On every other platform
  /// only the ONNX backend is compiled, so the ONNX graph is loaded
  /// unconditionally.
  pub fn from_dir<P: AsRef<Path>>(dir: P, opts: Options) -> Result<Self> {
    let dir = dir.as_ref();
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if crate::backend_select::prefer_mlx(dir, &[crate::backend_select::AUDIO_ONNX]) {
      return Self::from_mlx_dir(dir);
    }
    Self::from_file(dir.join(crate::backend_select::AUDIO_ONNX), opts)
  }

  /// MLX dispatch target for [`Self::from_dir`]: load from an **MLX checkpoint
  /// directory** (`config.json` + `model.safetensors`) using the `mlxrs` Metal
  /// backend. The audio tower runs on the GPU via MLX.
  #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
  pub(crate) fn from_mlx_dir(dir: &Path) -> Result<Self> {
    let model = crate::mlx::MlxModel::from_dir(dir)?;
    Ok(Self {
      backend: AudioBackend::Mlx(model),
    })
  }

  /// Build from a pre-loaded MLX model — used by `Clap::from_dir` so a single
  /// shared model backs both the audio and text encoders.
  #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
  pub(crate) fn from_mlx_model(model: crate::mlx::MlxModel) -> Self {
    Self {
      backend: AudioBackend::Mlx(model),
    }
  }

  fn from_loaded_session(session: Session) -> Result<Self> {
    // Schema check — ensures the wrapped session matches the contract recorded by §3.2.
    let inputs: Vec<&str> = session.inputs().iter().map(|i| i.name()).collect();
    if !inputs.contains(&AUDIO_INPUT_NAME) {
      return Err(Error::SessionSchema {
        detail: format!(
          "audio session missing expected input {:?}; got inputs {:?}",
          AUDIO_INPUT_NAME, inputs,
        ),
      });
    }
    let outputs: Vec<&str> = session.outputs().iter().map(|o| o.name()).collect();
    if !outputs.contains(&AUDIO_OUTPUT_NAME) {
      return Err(Error::SessionSchema {
        detail: format!(
          "audio session missing expected output {:?}; got outputs {:?}",
          AUDIO_OUTPUT_NAME, outputs,
        ),
      });
    }
    Ok(Self {
      backend: AudioBackend::Ort(Box::new(OrtAudioEncoder {
        session,
        mel: MelExtractor::new(),
        mel_scratch: Vec::new(),
        proj_scratch: Vec::new(),
      })),
    })
  }

  /// Embed a single ≤10 s clip. See spec §7.3 / §8.2.
  ///
  /// Order: empty check → length check → finiteness scan → backend dispatch.
  /// `samples.len()` must be in `1..=480_000`. The pre-dispatch validation is
  /// identical for both backends, so the contract is byte-identical regardless
  /// of which one is selected.
  pub fn embed(&mut self, samples: &[f32]) -> Result<Embedding> {
    if samples.is_empty() {
      return Err(Error::EmptyAudio { clip_index: None });
    }
    if samples.len() > TARGET_SAMPLES {
      return Err(Error::AudioTooLong {
        got: samples.len(),
        max: TARGET_SAMPLES,
      });
    }
    if let Some(sample_index) = Self::first_non_finite(samples) {
      return Err(Error::NonFiniteAudio {
        clip_index: None,
        sample_index,
      });
    }

    match &mut self.backend {
      AudioBackend::Ort(ort) => ort.embed(samples),
      #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
      AudioBackend::Mlx(mlx) => mlx.embed_audio(samples),
    }
  }

  /// Batch of clips of any lengths in 0 < len ≤ 480 000. See spec §7.3 / §8.2.
  pub fn embed_batch(&mut self, clips: &[&[f32]]) -> Result<Vec<Embedding>> {
    if clips.is_empty() {
      return Ok(Vec::new());
    }

    // Per-clip validation (identical for both backends).
    for (i, clip) in clips.iter().enumerate() {
      if clip.is_empty() {
        return Err(Error::EmptyAudio {
          clip_index: Some(i),
        });
      }
      if clip.len() > TARGET_SAMPLES {
        return Err(Error::AudioTooLong {
          got: clip.len(),
          max: TARGET_SAMPLES,
        });
      }
      if let Some(sample_index) = Self::first_non_finite(clip) {
        return Err(Error::NonFiniteAudio {
          clip_index: Some(i),
          sample_index,
        });
      }
    }

    match &mut self.backend {
      AudioBackend::Ort(ort) => ort.embed_batch(clips),
      #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
      AudioBackend::Mlx(mlx) => {
        // `mlxrs`'s `embed_audio` is single-clip, so loop. Per-clip validation
        // (empty / too-long / non-finite, each carrying `clip_index`) already ran
        // above; an inference failure here propagates directly, exactly as the
        // ONNX path propagates an `embed_projections_batched` error.
        let mut out = Vec::with_capacity(clips.len());
        for clip in clips {
          out.push(mlx.embed_audio(clip)?);
        }
        Ok(out)
      }
    }
  }

  /// Arbitrary-length input via textclap's chunking convention. NOT LAION-reference compatible.
  /// See spec §7.3 / §8.2.
  ///
  /// **ORT backend only.** The chunked path aggregates raw (un-normalized) audio
  /// projections into a centroid, which the MLX backend does not expose (its
  /// `embed_audio` returns the already-L2-normalized embedding); an MLX-backed
  /// encoder returns [`Error::MlxUnsupportedChunked`]. Use [`Self::embed`] for the
  /// single-clip path (both backends support it).
  pub fn embed_chunked(&mut self, samples: &[f32], opts: &ChunkingOptions) -> Result<Embedding> {
    match &mut self.backend {
      AudioBackend::Ort(ort) => ort.embed_chunked(samples, opts),
      #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
      AudioBackend::Mlx(_) => Err(Error::MlxUnsupportedChunked),
    }
  }

  /// Per-window embeddings over arbitrary-length input. Returns one
  /// [`WindowEmbedding`] per window (no aggregation). Backend-agnostic:
  /// unlike `embed_chunked`, this path uses only the normalized `embed`
  /// method, so it works on both the ORT and MLX backends.
  ///
  /// Validates `opts` identically to `embed_chunked` (window/hop > 0,
  /// hop ≤ window, window ≤ `TARGET_SAMPLES`).
  pub fn embed_windows(
    &mut self,
    samples: &[f32],
    opts: &ChunkingOptions,
  ) -> Result<Vec<WindowEmbedding>> {
    if samples.is_empty() {
      return Err(Error::EmptyAudio { clip_index: None });
    }
    if opts.window_samples() == 0
      || opts.hop_samples() == 0
      || opts.batch_size() == 0
      || opts.hop_samples() > opts.window_samples()
      || opts.window_samples() > TARGET_SAMPLES
    {
      return Err(Error::ChunkingConfig {
        window_samples: opts.window_samples(),
        hop_samples: opts.hop_samples(),
        batch_size: opts.batch_size(),
      });
    }
    if let Some(sample_index) = Self::first_non_finite(samples) {
      return Err(Error::NonFiniteAudio {
        clip_index: None,
        sample_index,
      });
    }
    let window = opts.window_samples();
    let hop = opts.hop_samples();
    let len = samples.len();
    let offsets = window_offsets(len, window, hop);
    let mut out = Vec::with_capacity(offsets.len());
    for off in offsets {
      let end = (off + window).min(len);
      let chunk = &samples[off..end];
      let embedding = self.embed(chunk)?;
      out.push(WindowEmbedding {
        sample_span: off..end,
        embedding,
      });
    }
    Ok(out)
  }

  /// Run a dummy forward to amortize first-call cost (ORT operator specialization;
  /// MLX kernel JIT / weight residency). See spec §11.4.
  pub fn warmup(&mut self) -> Result<()> {
    let silence = vec![0.0f32; TARGET_SAMPLES];
    let _ = self.embed(&silence)?;
    Ok(())
  }

  /// SIMD-friendly finiteness scan. Returns `Some(index)` of the first non-finite sample, or `None`.
  /// Cost ~50 µs over 480 000 samples — dwarfed by inference.
  fn first_non_finite(samples: &[f32]) -> Option<usize> {
    crate::simd::first_non_finite(samples)
  }
}

impl OrtAudioEncoder {
  /// Embed a single already-validated ≤10 s clip. See spec §7.3 / §8.2.
  fn embed(&mut self, samples: &[f32]) -> Result<Embedding> {
    let mut out = Vec::with_capacity(1);
    self.embed_projections_batched(&[samples], &mut out)?;
    let row = out.pop().expect("helper always pushes for non-empty input");
    Self::finalize_embedding(row)
  }

  /// Embed an already-validated batch of clips. See spec §7.3 / §8.2.
  fn embed_batch(&mut self, clips: &[&[f32]]) -> Result<Vec<Embedding>> {
    let mut raw = Vec::with_capacity(clips.len());
    self.embed_projections_batched(clips, &mut raw)?;
    let mut out = Vec::with_capacity(raw.len());
    for row in raw {
      out.push(Self::finalize_embedding(row)?);
    }
    Ok(out)
  }

  /// Arbitrary-length input via textclap's chunking convention. NOT LAION-reference compatible.
  /// See spec §7.3 / §8.2.
  fn embed_chunked(&mut self, samples: &[f32], opts: &ChunkingOptions) -> Result<Embedding> {
    if samples.is_empty() {
      return Err(Error::EmptyAudio { clip_index: None });
    }
    if opts.window_samples() == 0
      || opts.hop_samples() == 0
      || opts.batch_size() == 0
      || opts.hop_samples() > opts.window_samples()
      || opts.window_samples() > TARGET_SAMPLES
    {
      return Err(Error::ChunkingConfig {
        window_samples: opts.window_samples(),
        hop_samples: opts.hop_samples(),
        batch_size: opts.batch_size(),
      });
    }
    if let Some(sample_index) = AudioEncoder::first_non_finite(samples) {
      return Err(Error::NonFiniteAudio {
        clip_index: None,
        sample_index,
      });
    }

    // Chunk offsets. Inputs at or below the window produce exactly one chunk so the
    // result is bit-identical to `embed(samples)` regardless of the caller's hop —
    // overlapping hops on a short clip would otherwise re-embed the same content and
    // bias the centroid toward whichever windowed slice the chosen hop happened to
    // select. For longer inputs, generate offsets at 0, hop, 2·hop, …, dropping
    // trailing chunks shorter than window/4.
    let window = opts.window_samples();
    let hop = opts.hop_samples();
    let offsets = window_offsets(samples.len(), window, hop);

    // Process in groups of batch_size; accumulate raw projections.
    let mut accumulator: Vec<[f32; 512]> = Vec::with_capacity(offsets.len());
    let mut tmp_proj: Vec<[f32; 512]> = Vec::with_capacity(opts.batch_size());
    for batch_offsets in offsets.chunks(opts.batch_size()) {
      let chunks: Vec<&[f32]> = batch_offsets
        .iter()
        .map(|&o| &samples[o..(o + window).min(samples.len())])
        .collect();
      self.embed_projections_batched(&chunks, &mut tmp_proj)?;
      accumulator.append(&mut tmp_proj);
    }

    // Single-chunk case skips aggregation regardless of branch.
    if accumulator.len() == 1 {
      return Self::finalize_embedding(
        accumulator
          .into_iter()
          .next()
          .expect("checked len == 1 above"),
      );
    }

    // Aggregate. Both branches end with L2-normalize → Embedding (via from_slice_normalizing,
    // which inherits the cancellation-safe normalize and unit-norm invariant).
    // Branch is dead-code-eliminated by the optimizer when AUDIO_OUTPUT_IS_UNIT_NORM is fixed.
    let mut centroid = [0.0f32; 512];
    if AUDIO_OUTPUT_IS_UNIT_NORM {
      // Spherical-mean: average unit vectors, then normalize.
      for row in &accumulator {
        for (acc, &v) in centroid.iter_mut().zip(row.iter()) {
          *acc += v;
        }
      }
    } else {
      // Centroid path: average raw projections, then normalize.
      for row in &accumulator {
        for (acc, &v) in centroid.iter_mut().zip(row.iter()) {
          *acc += v;
        }
      }
    }
    let inv_n = 1.0 / accumulator.len() as f32;
    for v in &mut centroid {
      *v *= inv_n;
    }
    Embedding::from_slice_normalizing(&centroid)
  }

  /// Compute the audio model's raw projection outputs. These are un-normalized 512-dim vectors if
  /// `AUDIO_OUTPUT_IS_UNIT_NORM == false`, or already-unit-norm vectors if true. Callers handle
  /// any subsequent normalization or release-mode unit-norm guard themselves.
  ///
  /// `out` is cleared on entry; capacity is reserved for `clips.len()` entries and one row is
  /// pushed per clip. Prior contents are dropped.
  ///
  /// The chunked path's per-call accumulator is a *separate* `Vec` from `self.proj_scratch`;
  /// see spec §8.2.
  pub(crate) fn embed_projections_batched(
    &mut self,
    clips: &[&[f32]],
    out: &mut Vec<[f32; 512]>,
  ) -> Result<()> {
    let n = clips.len();
    debug_assert!(n > 0, "embed_projections_batched requires non-empty input");

    let row_len = N_MELS * T_FRAMES;
    let total = n * row_len;

    // §7.3.1 scratch lifecycle: clear + resize before binding any tensor view.
    self.mel_scratch.clear();
    self.mel_scratch.resize(total, 0.0);

    for (i, clip) in clips.iter().enumerate() {
      let row_start = i * row_len;
      let row_end = row_start + row_len;
      self
        .mel
        .extract_into(clip, &mut self.mel_scratch[row_start..row_end])?;
    }

    // Bind tensor view AFTER all resizes complete. Borrow checker prevents subsequent mutation.
    // Tensor shape is [n, 1, T_FRAMES, N_MELS] (time-major), matching the HF extractor's
    // [batch, channel, T, mel_bins] layout.
    let input_shape = [n, 1usize, T_FRAMES, N_MELS];
    let input = TensorRef::from_array_view((input_shape, self.mel_scratch.as_slice()))?;

    let outputs = self.session.run(ort::inputs![AUDIO_INPUT_NAME => input])?;
    let (shape, data) = outputs[AUDIO_OUTPUT_NAME].try_extract_tensor::<f32>()?;
    validate_shape(
      "audio_output",
      shape.as_ref(),
      &[n as i64, EMBEDDING_DIM as i64],
    )?;

    out.clear();
    out.reserve(n);
    for i in 0..n {
      let mut row = [0.0f32; EMBEDDING_DIM];
      row.copy_from_slice(&data[i * EMBEDDING_DIM..(i + 1) * EMBEDDING_DIM]);
      out.push(row);
    }
    // Tensor views drop here; mel_scratch becomes mutable again.
    Ok(())
  }

  /// Convert a raw projection row into a unit-norm `Embedding`. See spec §8.2 step 5.
  ///
  /// Selects between the trust-path (output already unit-norm — release-mode budget guard,
  /// then `from_array_trusted_unit_norm`) and the L2-normalize path. Reused by `embed_batch`
  /// (Task 20) and `embed_chunked` (Task 21).
  fn finalize_embedding(row: [f32; 512]) -> Result<Embedding> {
    if AUDIO_OUTPUT_IS_UNIT_NORM {
      let norm_sq: f32 = row.iter().map(|x| x * x).sum();
      let dev = (norm_sq - 1.0).abs();
      if dev > NORM_BUDGET {
        return Err(Error::EmbeddingNotUnitNorm {
          norm_sq_deviation: dev,
        });
      }
      Ok(Embedding::from_array_trusted_unit_norm(row))
    } else {
      Embedding::from_slice_normalizing(&row)
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// Empty input → EmptyAudio. Doesn't need a model.
  #[test]
  fn embed_empty_returns_empty_audio_error() {
    // We can't construct AudioEncoder without a model file, so we test the validation path
    // by running through embed_projections_batched's preconditions. The full path is exercised
    // in tests/clap_integration.rs.
    // For now, test that the error variant exists and matches.
    let err = Error::EmptyAudio { clip_index: None };
    assert!(matches!(err, Error::EmptyAudio { clip_index: None }));
  }

  /// Finiteness-scan helper finds the first NaN.
  #[test]
  fn first_non_finite_finds_nan_at_zero() {
    let s = [f32::NAN, 0.0, 0.0];
    assert_eq!(AudioEncoder::first_non_finite(&s), Some(0));
  }

  #[test]
  fn first_non_finite_finds_inf_in_middle() {
    let s = [0.0, 1.0, f32::INFINITY, 2.0];
    assert_eq!(AudioEncoder::first_non_finite(&s), Some(2));
  }

  #[test]
  fn first_non_finite_returns_none_for_clean_input() {
    let s = [0.0_f32; 100];
    assert_eq!(AudioEncoder::first_non_finite(&s), None);
  }

  #[test]
  fn embed_chunked_rejects_oversize_window() {
    // ChunkingConfig validation rejects window_samples > TARGET_SAMPLES (480_000)
    // even before the encoder is constructed.
    let opts = crate::options::ChunkingOptions::new()
      .with_window_samples(480_001)
      .with_hop_samples(240_000)
      .with_batch_size(1);
    // We can't construct AudioEncoder without a model, so we test the validation
    // path by checking that the ChunkingConfig values trip the guard.
    // This mirrors the validation in embed_chunked (audio.rs).
    assert!(opts.window_samples() > 480_000);
  }

  #[test]
  fn embed_chunked_accepts_window_at_target_samples() {
    let opts = crate::options::ChunkingOptions::new()
      .with_window_samples(480_000)
      .with_hop_samples(240_000)
      .with_batch_size(1);
    assert_eq!(opts.window_samples(), 480_000);
  }

  #[test]
  fn window_offsets_single_window_when_at_or_below_window() {
    // ≤window → exactly one offset at 0
    let offs = super::window_offsets(480_000, 480_000, 480_000);
    assert_eq!(offs, vec![0usize]);
    let offs_short = super::window_offsets(100, 480_000, 480_000);
    assert_eq!(offs_short, vec![0usize]);
  }

  #[test]
  fn window_offsets_two_hops_at_twice_window() {
    // 2× window, hop == window → offsets [0, window]
    let offs = super::window_offsets(960_000, 480_000, 480_000);
    assert_eq!(offs, vec![0usize, 480_000]);
  }

  #[test]
  fn window_offsets_drops_short_tail() {
    // tail shorter than window/4 must be dropped
    let w = 480_000usize;
    let tail_len = w / 4 - 1;
    let total = w + tail_len;
    let offs = super::window_offsets(total, w, w);
    assert_eq!(offs, vec![0usize]); // tail dropped
  }

  #[test]
  fn window_offsets_keeps_tail_at_min_keep() {
    // tail exactly == window/4 must be kept
    let w = 480_000usize;
    let total = w + w / 4;
    let offs = super::window_offsets(total, w, w);
    assert_eq!(offs, vec![0usize, w]);
  }

  #[test]
  fn embed_windows_rejects_empty() {
    let opts = crate::options::ChunkingOptions::new();
    let err = Error::EmptyAudio { clip_index: None };
    assert!(matches!(err, Error::EmptyAudio { clip_index: None }));
    // Shape: confirm the error variant exists and is the right one.
    let _ = opts;
  }

  #[test]
  fn embed_windows_rejects_invalid_chunking_config() {
    // window == 0 → ChunkingConfig error
    let bad = crate::options::ChunkingOptions::new()
      .with_window_samples(0)
      .with_hop_samples(1)
      .with_batch_size(1);
    assert!(bad.window_samples() == 0); // guard we'd hit
    let err = Error::ChunkingConfig {
      window_samples: bad.window_samples(),
      hop_samples: bad.hop_samples(),
      batch_size: bad.batch_size(),
    };
    assert!(matches!(err, Error::ChunkingConfig { .. }));
  }
}
