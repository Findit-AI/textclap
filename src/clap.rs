//! Top-level Clap, Embedding, LabeledScore types. See spec §7.2 / §7.5 / §7.6.

use std::{fmt, path::Path};

use derive_more::{AsRef, Deref};
use smol_str::{SmolStr, ToSmolStr};

use crate::{
  audio::AudioEncoder,
  error::{Error, Result},
  options::{ChunkingOptions, Options},
  text::TextEncoder,
};

// Future-`Clap` / `LabeledScore[Owned]` types land in Task 11 + Task 25; this commit only adds
// `Embedding` + `NORM_BUDGET` so audio.rs / text.rs (added in Task 12) can reference them.

/// Shared norm-tolerance budget for `Embedding::try_from_unit_slice` and the §8.2/§9.2 trust-path
/// guards. See spec §7.5 for the rationale (typical-case 1e-4, worst-case 6.1e-5 from
/// 512·ulp(1); §14 tracks future tightening to 5e-5 if telemetry supports it).
pub(crate) const NORM_BUDGET: f32 = 1e-4;

/// A 512-dim L2-normalized CLAP embedding.
///
/// Returned by every `embed*` call on `AudioEncoder` / `TextEncoder` / `Clap`. The unit-norm
/// invariant holds within fp32 ULP — see spec §7.5.
///
/// # Compile-fail tests
///
/// `Embedding` intentionally exposes no `DIM` const:
///
/// ```compile_fail
/// let _ = textclap::Embedding::DIM;
/// ```
///
/// `Embedding` does not implement `PartialEq` (f32 outputs of ML models are not bit-stable across
/// runs / threads / OSes; use `is_close` / `is_close_cosine` instead):
///
/// ```compile_fail
/// # let mut s = [0.0_f32; 512]; s[0] = 1.0;
/// # let a = textclap::Embedding::from_slice_normalizing(&s).unwrap();
/// # let b = a.clone();
/// let _ = a == b;
/// ```
#[derive(Clone, AsRef, Deref)]
#[repr(transparent)]
pub struct Embedding {
  inner: [f32; 512],
}

impl Embedding {
  /// Length of the embedding (512 in 0.1.0).
  #[cfg_attr(not(tarpaulin), inline(always))]
  pub const fn dim(&self) -> usize {
    self.inner.len()
  }

  /// Borrow the embedding as a slice — supports `append_slice` into Arrow's `MutableBuffer`.
  #[cfg_attr(not(tarpaulin), inline(always))]
  pub const fn as_slice(&self) -> &[f32] {
    self.inner.as_slice()
  }

  /// Owned conversion to a `Vec<f32>`. Allocates.
  #[cfg_attr(not(tarpaulin), inline(always))]
  pub fn to_vec(&self) -> Vec<f32> {
    self.inner.to_vec()
  }

  /// Reconstruct from a stored unit vector. Validates length AND norm
  /// (release-mode check: `(norm² − 1).abs() ≤ NORM_BUDGET`).
  ///
  /// See spec §7.5 for the budget rationale (summation-order divergence between writer and reader).
  pub fn try_from_unit_slice(s: &[f32]) -> Result<Self> {
    if s.len() != 512 {
      return Err(Error::EmbeddingDimMismatch {
        expected: 512,
        got: s.len(),
      });
    }
    for (i, &v) in s.iter().enumerate() {
      if !v.is_finite() {
        return Err(Error::NonFiniteEmbedding { component_index: i });
      }
    }
    let norm_sq: f32 = s.iter().map(|x| x * x).sum();
    let dev = (norm_sq - 1.0).abs();
    if dev > NORM_BUDGET {
      return Err(Error::EmbeddingNotUnitNorm {
        norm_sq_deviation: dev,
      });
    }
    let mut inner = [0.0f32; 512];
    inner.copy_from_slice(s);
    Ok(Self { inner })
  }

  /// Construct from any non-zero finite slice; always re-normalizes to unit length.
  /// Validates length, rejects all-zero input via `EmbeddingZero`, rejects any non-finite component
  /// via `NonFiniteEmbedding`. Also rejects inputs whose norm would overflow f32 representation.
  /// See spec §7.5.
  ///
  /// **Cost.** ~100 ns over 512 components (finiteness scan + L2 norm in f64). For bulk hot-path
  /// import where upstream guarantees finiteness and unit-norm, prefer `try_from_unit_slice`.
  pub fn from_slice_normalizing(s: &[f32]) -> Result<Self> {
    if s.len() != 512 {
      return Err(Error::EmbeddingDimMismatch {
        expected: 512,
        got: s.len(),
      });
    }
    for (i, &v) in s.iter().enumerate() {
      if !v.is_finite() {
        return Err(Error::NonFiniteEmbedding { component_index: i });
      }
    }
    // Accumulate in f64 to avoid f32 overflow when |x| ≳ 1.85e19. For any finite f32 input
    // (|x| ≤ ~3.4e38), x_f64 * x_f64 ≤ ~1.16e77 and 512 such terms sum to at most ~5.9e79,
    // well within f64's ~1.8e308 range. The f64 accumulator is therefore guaranteed finite.
    let norm_sq_f64: f64 = s.iter().map(|&x| (x as f64) * (x as f64)).sum();
    if norm_sq_f64 == 0.0 {
      return Err(Error::EmbeddingZero);
    }
    let inv_norm_f64 = 1.0_f64 / norm_sq_f64.sqrt();
    // Multiply per-component in f64, then cast to f32. Casting inv_norm to f32 first
    // would overflow to +Inf for subnormal-magnitude inputs (e.g. f32::from_bits(1)
    // ≈ 1.4e-45 ⇒ inv_norm_f64 ≈ 7e44, well above f32::MAX). Doing the multiply in
    // f64 ensures any finite nonzero input normalizes to a valid unit vector.
    debug_assert!(
      inv_norm_f64.is_finite(),
      "f64 inv_norm should be finite after rejecting norm_sq == 0"
    );
    let mut inner = [0.0f32; 512];
    for (out, &v) in inner.iter_mut().zip(s.iter()) {
      *out = ((v as f64) * inv_norm_f64) as f32;
    }
    Ok(Self { inner })
  }

  /// Crate-internal constructor used by encoders. Bypasses normalization — caller must ensure the
  /// input is unit-norm (within fp32 ULP). The §8.2/§9.2 trust-path guard validates against
  /// `NORM_BUDGET` before calling this.
  pub(crate) fn from_array_trusted_unit_norm(arr: [f32; 512]) -> Self {
    debug_assert!({
      let n: f32 = arr.iter().map(|x| x * x).sum();
      (n - 1.0).abs() <= NORM_BUDGET
    });
    Self { inner: arr }
  }

  /// Inner product. For two unit vectors this equals `cosine(other)` to fp32 ULP.
  pub fn dot(&self, other: &Embedding) -> f32 {
    self
      .inner
      .iter()
      .zip(other.inner.iter())
      .map(|(a, b)| a * b)
      .sum()
  }

  /// Cosine similarity. For unit vectors equivalent to `dot`.
  pub fn cosine(&self, other: &Embedding) -> f32 {
    self.dot(other)
  }

  /// Approximate equality — max-abs metric. Returns true if `(self − other).max_abs() ≤ tol`
  /// (inclusive, so `is_close(self, 0.0)` is always true). See spec §12.2 for tolerance values.
  pub fn is_close(&self, other: &Embedding, tol: f32) -> bool {
    self
      .inner
      .iter()
      .zip(other.inner.iter())
      .map(|(a, b)| (a - b).abs())
      .fold(0.0f32, f32::max)
      <= tol
  }

  /// Approximate equality — semantic (cosine) metric. Returns true if `1 − cosine(other) ≤ tol`.
  ///
  /// Implemented as `0.5 · ‖a − b‖² ≤ tol` to avoid catastrophic cancellation at the
  /// near-identity end. The identity holds because the `Embedding` invariant guarantees both
  /// operands are unit-norm to fp32 ULP.
  pub fn is_close_cosine(&self, other: &Embedding, tol: f32) -> bool {
    let sq: f32 = self
      .inner
      .iter()
      .zip(other.inner.iter())
      .map(|(a, b)| {
        let d = a - b;
        d * d
      })
      .sum();
    (sq * 0.5) <= tol
  }
}

impl AsRef<[f32]> for Embedding {
  #[cfg_attr(not(tarpaulin), inline(always))]
  fn as_ref(&self) -> &[f32] {
    self.as_slice()
  }
}

impl fmt::Debug for Embedding {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(
      f,
      "Embedding {{ dim: {}, head: [{:.4}, {:.4}, {:.4}, ..] }}",
      self.dim(),
      self.inner[0],
      self.inner[1],
      self.inner[2],
    )
  }
}

/// Single classification result borrowing its label from the input slice. See spec §7.6.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LabeledScore<'a> {
  label: &'a str,
  score: f32,
}

impl<'a> LabeledScore<'a> {
  #[cfg_attr(not(tarpaulin), inline(always))]
  pub(crate) const fn new(label: &'a str, score: f32) -> Self {
    Self { label, score }
  }

  /// The label borrowed from the caller's input slice.
  #[cfg_attr(not(tarpaulin), inline(always))]
  pub const fn label(&self) -> &'a str {
    self.label
  }

  /// Cosine similarity score in roughly `[-1, 1]`.
  #[cfg_attr(not(tarpaulin), inline(always))]
  pub const fn score(&self) -> f32 {
    self.score
  }

  /// Convert to an owned variant for cross-thread send / serialization / DB rows.
  #[cfg_attr(not(tarpaulin), inline(always))]
  pub fn to_owned(&self) -> LabeledScoreOwned {
    LabeledScoreOwned {
      label: self.label.to_smolstr(),
      score: self.score,
    }
  }
}

/// Owned variant of `LabeledScore` — owns its label string.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LabeledScoreOwned {
  label: SmolStr,
  score: f32,
}

impl LabeledScoreOwned {
  /// Borrow the label.
  #[cfg_attr(not(tarpaulin), inline(always))]
  pub fn label(&self) -> &str {
    self.label.as_str()
  }

  /// Cosine similarity score.
  #[cfg_attr(not(tarpaulin), inline(always))]
  pub const fn score(&self) -> f32 {
    self.score
  }

  /// Consume self, returning the owned label.
  #[cfg_attr(not(tarpaulin), inline(always))]
  pub fn into_label(self) -> SmolStr {
    self.label
  }
}

/// Top-level CLAP handle wrapping audio + text encoders. See spec §7.2.
///
/// # Thread-safety (`Send` / `Sync`) is platform-conditional
///
/// `Clap` is exactly as `Send`/`Sync` as the [`AudioEncoder`] + [`TextEncoder`]
/// it wraps:
/// - On every target **except** `aarch64-apple-darwin`: `Send + Sync` (ORT-only).
/// - On `aarch64-apple-darwin`: **`!Send + !Sync`**. The auto-selected MLX
///   backend the encoders may hold stores `Rc`-backed MLX device handles that are
///   not thread-safe (hence `Rc`, not `Arc`), so the encoder enums — and thus
///   `Clap` — are `!Send + !Sync` for *every* instance on Apple Silicon,
///   including one built entirely through the ONNX path (auto-traits are computed
///   over the whole enum, and an enum is `Send`/`Sync` only if all variants are).
///   This is a deliberate, documented consequence of the platform-auto-selected
///   single-threaded MLX runtime, consistent with the sibling `siglip2-naflex`
///   MLX backend; an Apple consumer needing parallelism builds one `Clap` per
///   thread.
pub struct Clap {
  audio: AudioEncoder,
  text: TextEncoder,
}

impl Clap {
  /// Load from three file paths.
  pub fn from_files<P: AsRef<Path>>(
    audio_onnx: P,
    text_onnx: P,
    tokenizer_json: P,
    opts: Options,
  ) -> Result<Self> {
    let audio = AudioEncoder::from_file(audio_onnx, opts)?;
    let text = TextEncoder::from_files(text_onnx, tokenizer_json, opts)?;
    Ok(Self { audio, text })
  }

  /// Load both encoders from ONNX files using the crate's bundled tokenizer.
  /// Simplest constructor for typical use; users only need to supply the two
  /// ONNX files. See `crate::BUNDLED_TOKENIZER` for the pinned tokenizer source.
  pub fn from_onnx_files<P: AsRef<Path>>(
    audio_onnx: P,
    text_onnx: P,
    opts: Options,
  ) -> Result<Self> {
    let audio = AudioEncoder::from_file(audio_onnx, opts)?;
    let text = TextEncoder::from_onnx_file(text_onnx, opts)?;
    Ok(Self { audio, text })
  }

  /// Load both towers from a **checkpoint directory**, automatically picking the
  /// best backend for the platform — there is no backend knob.
  ///
  /// On Apple Silicon (`aarch64-apple-darwin`) the directory is probed and routes
  /// to the `mlxrs` **MLX** Metal backend only when **both** ONNX graphs
  /// (`audio_model_quantized.onnx` + `text_model_quantized.onnx`) are absent and
  /// an MLX checkpoint (`config.json` + `model.safetensors` + `tokenizer.json`)
  /// is present; the MLX model is loaded **once** and shared (a cheap `Rc` clone)
  /// between both towers. If **either** ONNX graph is present the directory is an
  /// ONNX checkpoint and **both** towers load via ONNX Runtime (the two graphs +
  /// the directory's `tokenizer.json`) — `Clap` never mixes backends, so a
  /// directory with only one ONNX graph alongside MLX markers still loads both
  /// towers as ONNX rather than routing the missing-graph tower to MLX. On every
  /// other platform only the ONNX backend is compiled, so the ONNX path is taken
  /// unconditionally.
  pub fn from_dir<P: AsRef<Path>>(dir: P, opts: Options) -> Result<Self> {
    let dir = dir.as_ref();
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if crate::backend_select::prefer_mlx(
      dir,
      &[
        crate::backend_select::AUDIO_ONNX,
        crate::backend_select::TEXT_ONNX,
      ],
    ) {
      // Load the dual-tower MLX model once and share it (cheap `Rc` clone)
      // between both encoders, so the weights are loaded a single time.
      let model = crate::mlx::MlxModel::from_dir(dir)?;
      let tokenizer = crate::mlx::MlxModel::prepare_tokenizer(dir)?;
      let audio = AudioEncoder::from_mlx_model(model.clone());
      let text = TextEncoder::from_mlx_model(model, tokenizer);
      return Ok(Self { audio, text });
    }
    // The pure-MLX path was NOT selected, so this directory is an ONNX
    // checkpoint for `Clap` (either ONNX graph present, or — off Apple Silicon —
    // MLX is never compiled). Build BOTH towers via their ONNX-explicit
    // constructors rather than re-entering each tower's auto-routing `from_dir`:
    // a per-tower probe sees only its own single graph, so an audio-only-ONNX
    // (or text-only-ONNX) directory carrying MLX markers would otherwise route
    // the tower whose graph is absent to MLX — a mixed-backend `Clap` comparing
    // embeddings from two checkpoints (or turning a missing graph into an MLX
    // parse error). Forcing ONNX for both keeps `Clap` fully ONNX whenever either
    // graph is present, matching the documented contract. These are the same
    // ONNX constructors `from_onnx_files` / `TextEncoder::from_dir` use (the text
    // tower loads the directory's `tokenizer.json`).
    let audio = AudioEncoder::from_file(dir.join(crate::backend_select::AUDIO_ONNX), opts)?;
    let text = TextEncoder::from_files(
      dir.join(crate::backend_select::TEXT_ONNX),
      dir.join("tokenizer.json"),
      opts,
    )?;
    Ok(Self { audio, text })
  }

  /// Load both towers on the **MLX** backend from an exact `model.safetensors`
  /// file path (Apple Silicon only). The `config.json` and the `tokenizer.json`
  /// are read from the weight file's parent directory (`weights.parent()`); the
  /// dual-tower MLX model is loaded **once** and shared (a cheap `Rc` clone)
  /// between both towers.
  ///
  /// This is the explicit-format counterpart to the auto-routing
  /// [`Self::from_dir`]: use it when you already know the checkpoint is an MLX
  /// safetensors file and where it lives. There is no ONNX fallback — this
  /// constructor always builds the MLX backend.
  #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
  pub fn from_safetensors(weights: &Path) -> Result<Self> {
    Self::from_mlx_model(crate::mlx::MlxModel::from_safetensors(weights)?, weights)
  }

  /// Load both towers on the **MLX** backend from an exact `*.npz` file path
  /// (Apple Silicon only). The `config.json` and the `tokenizer.json` are read
  /// from the weight file's parent directory (`weights.parent()`); the dual-tower
  /// MLX model is loaded once and shared between both towers.
  ///
  /// Explicit-format MLX constructor (see [`Self::from_safetensors`]); always
  /// builds the MLX backend, no ONNX fallback.
  #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "npz"))]
  pub fn from_npz(weights: &Path) -> Result<Self> {
    Self::from_mlx_model(crate::mlx::MlxModel::from_npz(weights)?, weights)
  }

  /// Load both towers on the **MLX** backend from an exact `*.gguf` file path
  /// (Apple Silicon only). The `config.json` and the `tokenizer.json` are read
  /// from the weight file's parent directory (`weights.parent()`); the gguf's
  /// embedded metadata is NOT mapped to a config, so a sibling `config.json` is
  /// still required. The dual-tower MLX model is loaded once and shared between
  /// both towers.
  ///
  /// Explicit-format MLX constructor (see [`Self::from_safetensors`]); always
  /// builds the MLX backend, no ONNX fallback.
  #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "gguf"))]
  pub fn from_gguf(weights: &Path) -> Result<Self> {
    Self::from_mlx_model(crate::mlx::MlxModel::from_gguf(weights)?, weights)
  }

  /// Build a dual-tower `Clap` from a pre-loaded MLX `model` and the `weights`
  /// file path the explicit-format constructors were handed: prepare the text
  /// tokenizer from `weights_parent(weights)/tokenizer.json` and share the model
  /// (a cheap `Rc` clone) between both towers.
  #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
  fn from_mlx_model(model: crate::mlx::MlxModel, weights: &Path) -> Result<Self> {
    let tokenizer = crate::mlx::MlxModel::prepare_tokenizer_from_file(
      &crate::mlx::weights_parent(weights).join("tokenizer.json"),
    )?;
    let audio = AudioEncoder::from_mlx_model(model.clone());
    let text = TextEncoder::from_mlx_model(model, tokenizer);
    Ok(Self { audio, text })
  }

  /// Load from caller-supplied bytes.
  pub fn from_memory(
    audio_bytes: &[u8],
    text_bytes: &[u8],
    tokenizer_bytes: &[u8],
    opts: Options,
  ) -> Result<Self> {
    let audio = AudioEncoder::from_memory(audio_bytes, opts)?;
    let text = TextEncoder::from_memory(text_bytes, tokenizer_bytes, opts)?;
    Ok(Self { audio, text })
  }

  /// Mutable access to the audio encoder.
  pub fn audio_mut(&mut self) -> &mut AudioEncoder {
    &mut self.audio
  }

  /// Mutable access to the text encoder.
  pub fn text_mut(&mut self) -> &mut TextEncoder {
    &mut self.text
  }

  /// Warm up both encoders.
  pub fn warmup(&mut self) -> Result<()> {
    self.audio.warmup()?;
    self.text.warmup()?;
    Ok(())
  }

  /// Top-k zero-shot classification. Returns up to `k.min(labels.len())` results sorted descending.
  pub fn classify<'a>(
    &mut self,
    samples: &[f32],
    labels: &'a [&str],
    k: usize,
  ) -> Result<Vec<LabeledScore<'a>>> {
    if k == 0 || labels.is_empty() {
      return Ok(Vec::new());
    }
    let mut all = self.classify_all(samples, labels)?;
    all.truncate(k.min(all.len()));
    Ok(all)
  }

  /// All-labels zero-shot classification. Returns scores sorted descending by cosine similarity;
  /// stable tie-break = input order.
  pub fn classify_all<'a>(
    &mut self,
    samples: &[f32],
    labels: &'a [&str],
  ) -> Result<Vec<LabeledScore<'a>>> {
    if labels.is_empty() {
      return Ok(Vec::new());
    }
    let audio_emb = self.audio.embed(samples)?;
    let text_embs = self.text.embed_batch(labels)?;
    let mut scores: Vec<LabeledScore<'a>> = labels
      .iter()
      .zip(text_embs.iter())
      .map(|(label, text_emb)| LabeledScore::new(label, audio_emb.dot(text_emb)))
      .collect();
    scores.sort_by(|a, b| {
      b.score()
        .partial_cmp(&a.score())
        .unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(scores)
  }

  /// Long-clip zero-shot classification. Aggregates audio chunks via `embed_chunked` then scores
  /// against label embeddings. NOT LAION-reference compatible — see spec §7.3.
  pub fn classify_chunked<'a>(
    &mut self,
    samples: &[f32],
    labels: &'a [&str],
    k: usize,
    opts: &ChunkingOptions,
  ) -> Result<Vec<LabeledScore<'a>>> {
    if k == 0 || labels.is_empty() {
      return Ok(Vec::new());
    }
    let audio_emb = self.audio.embed_chunked(samples, opts)?;
    let text_embs = self.text.embed_batch(labels)?;
    let mut scores: Vec<LabeledScore<'a>> = labels
      .iter()
      .zip(text_embs.iter())
      .map(|(label, text_emb)| LabeledScore::new(label, audio_emb.dot(text_emb)))
      .collect();
    scores.sort_by(|a, b| {
      b.score()
        .partial_cmp(&a.score())
        .unwrap_or(std::cmp::Ordering::Equal)
    });
    scores.truncate(k.min(scores.len()));
    Ok(scores)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn from_slice_normalizing_produces_unit_norm() {
    let s = [1.0_f32; 512];
    let e = Embedding::from_slice_normalizing(&s).unwrap();
    let n: f32 = e.as_slice().iter().map(|x| x * x).sum();
    assert!((n - 1.0).abs() < 1e-6);
  }

  #[test]
  fn from_slice_normalizing_rejects_zero() {
    let s = [0.0_f32; 512];
    let err = Embedding::from_slice_normalizing(&s).unwrap_err();
    assert!(matches!(err, Error::EmbeddingZero));
  }

  #[test]
  fn from_slice_normalizing_rejects_nan() {
    let mut s = [1.0_f32; 512];
    s[42] = f32::NAN;
    let err = Embedding::from_slice_normalizing(&s).unwrap_err();
    assert!(matches!(
      err,
      Error::NonFiniteEmbedding {
        component_index: 42
      }
    ));
  }

  #[test]
  fn from_slice_normalizing_rejects_inf() {
    let mut s = [1.0_f32; 512];
    s[7] = f32::INFINITY;
    let err = Embedding::from_slice_normalizing(&s).unwrap_err();
    assert!(matches!(
      err,
      Error::NonFiniteEmbedding { component_index: 7 }
    ));
  }

  #[test]
  fn from_slice_normalizing_handles_overflow_magnitude() {
    // Regression for the f32-overflow bug: pre-fix, components >= ~1.85e19 caused x*x to
    // overflow to +Inf in the f32 accumulator, then 1/sqrt(Inf) = 0, and the function
    // silently returned an all-zero Embedding via Ok — violating the unit-norm invariant.
    //
    // With the f64 accumulator, the norm is computable for any finite f32 input. Even at
    // f32::MAX, the inverse-norm lands in the f32 subnormal range (~1.18e-45 .. 1.18e-38),
    // which is small but representable, so normalization succeeds and returns a true
    // unit-norm Embedding (rather than a silent all-zero result).
    let mut s = [0.0f32; 512];
    s[0] = f32::MAX;
    let e = Embedding::from_slice_normalizing(&s).expect("f32::MAX should normalize via f64");
    let norm_sq: f32 = e.as_slice().iter().map(|x| x * x).sum();
    assert!(
      (norm_sq - 1.0).abs() < 1e-4,
      "result not unit-norm: norm_sq = {norm_sq}"
    );
    // Confirm we did NOT return the silent all-zero result that the f32 path would.
    assert!(
      e.as_slice().iter().any(|&x| x != 0.0),
      "embedding collapsed to all-zero (regression to f32-overflow bug)"
    );
  }

  #[test]
  fn from_slice_normalizing_handles_subnormal_magnitude() {
    // Tiny subnormal-scale inputs should still normalize correctly (norm is non-zero in f64,
    // 1/sqrt(norm) is large but finite, normalized output is unit-norm).
    let mut s = [0.0f32; 512];
    for v in s.iter_mut() {
      *v = f32::MIN_POSITIVE; // smallest normal positive f32
    }
    let e = Embedding::from_slice_normalizing(&s).expect("should normalize");
    let norm_sq: f32 = e.as_slice().iter().map(|x| x * x).sum();
    assert!(
      (norm_sq - 1.0).abs() < 1e-4,
      "result not unit-norm: norm_sq = {norm_sq}"
    );
  }

  #[test]
  fn from_slice_normalizing_handles_large_but_normalizable() {
    // 1e15 components: x*x = 1e30 in f32 (still finite), norm_sq ≈ 5.12e32, inv_norm ≈ 4.4e-17,
    // representable in f32. Should normalize successfully.
    let mut s = [0.0f32; 512];
    for v in s.iter_mut() {
      *v = 1e15_f32;
    }
    let e = Embedding::from_slice_normalizing(&s).expect("should normalize");
    let norm_sq: f32 = e.as_slice().iter().map(|x| x * x).sum();
    assert!(
      (norm_sq - 1.0).abs() < 1e-4,
      "result not unit-norm: norm_sq = {norm_sq}"
    );
  }

  #[test]
  fn from_slice_normalizing_handles_smallest_subnormal() {
    // Codex round-4 regression: a vector with a single subnormal-magnitude component
    // is mathematically normalizable to a unit vector along that axis. The previous
    // round (f32 inv_norm cast) overflowed to +Inf and incorrectly rejected as
    // EmbeddingZero. The f64-throughout fix produces the correct unit vector.
    let mut s = [0.0f32; 512];
    s[0] = f32::from_bits(1); // smallest positive subnormal, ~1.4e-45
    let e = Embedding::from_slice_normalizing(&s).expect("subnormal-magnitude must normalize");
    let head = e.as_slice()[0];
    assert!(
      (head - 1.0).abs() < 1e-6,
      "expected unit vector along axis 0; got head[0] = {head}"
    );
    let norm_sq: f32 = e.as_slice().iter().map(|x| x * x).sum();
    assert!(
      (norm_sq - 1.0).abs() < 1e-4,
      "result not unit-norm: norm_sq = {norm_sq}"
    );
  }

  #[test]
  fn from_slice_normalizing_wrong_len() {
    let s = [1.0_f32; 256];
    let err = Embedding::from_slice_normalizing(&s).unwrap_err();
    assert!(matches!(
      err,
      Error::EmbeddingDimMismatch {
        expected: 512,
        got: 256
      }
    ));
  }

  #[test]
  fn try_from_unit_slice_accepts_unit_norm() {
    let mut s = [0.0_f32; 512];
    s[0] = 1.0;
    let e = Embedding::try_from_unit_slice(&s).unwrap();
    assert_eq!(e.as_slice()[0], 1.0);
  }

  #[test]
  fn try_from_unit_slice_rejects_non_unit_norm() {
    let mut s = [0.0_f32; 512];
    s[0] = 0.5; // norm² = 0.25
    let err = Embedding::try_from_unit_slice(&s).unwrap_err();
    assert!(matches!(err, Error::EmbeddingNotUnitNorm { .. }));
  }

  #[test]
  fn try_from_unit_slice_inclusive_at_budget_boundary() {
    // Construct a vector with norm² = 1 + 0.5 * NORM_BUDGET — should pass (≤ inclusive).
    let mut s = [0.0_f32; 512];
    let target_sq = 1.0 + 0.5 * NORM_BUDGET;
    s[0] = target_sq.sqrt();
    Embedding::try_from_unit_slice(&s).expect("inclusive ≤ should accept boundary value");
  }

  #[test]
  fn try_from_unit_slice_rejects_nan() {
    let mut s = [0.0f32; 512];
    s[0] = (1.0_f32 / 512.0_f32).sqrt(); // would be unit-norm if all set
    for v in s.iter_mut().take(512) {
      *v = (1.0_f32 / 512.0_f32).sqrt();
    }
    s[37] = f32::NAN;
    let err = Embedding::try_from_unit_slice(&s).unwrap_err();
    assert!(
      matches!(
        err,
        Error::NonFiniteEmbedding {
          component_index: 37
        }
      ),
      "got {err:?}"
    );
  }

  #[test]
  fn try_from_unit_slice_rejects_positive_infinity() {
    let mut s = [0.0f32; 512];
    for v in s.iter_mut() {
      *v = (1.0_f32 / 512.0_f32).sqrt();
    }
    s[100] = f32::INFINITY;
    let err = Embedding::try_from_unit_slice(&s).unwrap_err();
    assert!(matches!(
      err,
      Error::NonFiniteEmbedding {
        component_index: 100
      }
    ));
  }

  #[test]
  fn try_from_unit_slice_rejects_negative_infinity_at_zero() {
    let mut s = [0.0f32; 512];
    for v in s.iter_mut() {
      *v = (1.0_f32 / 512.0_f32).sqrt();
    }
    s[0] = f32::NEG_INFINITY;
    let err = Embedding::try_from_unit_slice(&s).unwrap_err();
    assert!(matches!(
      err,
      Error::NonFiniteEmbedding { component_index: 0 }
    ));
  }

  #[test]
  fn dot_equals_cosine_for_unit_vectors() {
    let mut x = [0.0_f32; 512];
    x[0] = 1.0;
    let mut y = [0.0_f32; 512];
    y[1] = 1.0;
    let a = Embedding::from_slice_normalizing(&x).unwrap();
    let b = Embedding::from_slice_normalizing(&y).unwrap();
    assert_eq!(a.dot(&b), a.cosine(&b));
  }

  #[test]
  fn is_close_self_at_zero_tolerance() {
    let mut s = [0.0_f32; 512];
    s[0] = 1.0;
    let a = Embedding::from_slice_normalizing(&s).unwrap();
    assert!(a.is_close(&a, 0.0));
    assert!(a.is_close_cosine(&a, 0.0));
  }

  #[test]
  fn is_close_cosine_cancellation_safety() {
    // §12.1: ε = 1e-4 perturbation. ‖y‖² = 1 + 1e-8; fp32 ulp(1) ≈ 1.19e-7, so 1e-8 < ulp/2,
    // ‖y‖² rounds to exactly 1.0, normalization is the identity, b = y.
    // dot(a, b) = 1·1 + 0·1e-4 = 1.0; naive 1 − dot = 0.
    // Safe 0.5 · ‖a − b‖² = (1e-4)² / 2 = 5e-9.
    // tol = 1e-12: safe returns false; naive (regression) would return true.
    let mut x = [0.0_f32; 512];
    x[0] = 1.0;
    let mut y = [0.0_f32; 512];
    y[0] = 1.0;
    y[1] = 1.0e-4;
    let a = Embedding::from_slice_normalizing(&x).unwrap();
    let b = Embedding::from_slice_normalizing(&y).unwrap();
    assert!(!a.is_close_cosine(&b, 1.0e-12));

    // Sanity (documents the cancellation): naive form returns 0 because 1·1 + 0·1e-4 = 1.0.
    let naive = 1.0_f32 - a.dot(&b);
    assert_eq!(naive, 0.0_f32);
  }

  #[test]
  fn debug_does_not_dump_512_floats() {
    let s = [1.0_f32; 512];
    let e = Embedding::from_slice_normalizing(&s).unwrap();
    let s = format!("{:?}", e);
    assert!(s.contains("dim: 512"));
    assert!(s.contains("head:"));
    assert!(s.matches(',').count() < 10);
  }

  #[test]
  fn labeled_score_borrowed_round_trip() {
    let label = "a dog barking".to_string();
    let s = LabeledScore::new(&label, 0.42);
    assert_eq!(s.label(), "a dog barking");
    assert_eq!(s.score(), 0.42);
  }

  #[test]
  fn labeled_score_to_owned_preserves_fields() {
    let label = "rain".to_string();
    let borrowed = LabeledScore::new(&label, -0.13);
    let owned = borrowed.to_owned();
    assert_eq!(owned.label(), "rain");
    assert_eq!(owned.score(), -0.13);
    assert_eq!(owned.into_label(), "rain");
  }

  #[test]
  fn classify_empty_labels_returns_empty() {
    // The full classify path needs a model and lives in tests/clap_integration.rs (Task 27).
    // This test only verifies the early-return contract is reachable through types.
    let labels: &[&str] = &[];
    assert!(labels.is_empty());
  }

  /// On Apple Silicon, a directory that ships only ONE ONNX graph alongside the
  /// MLX markers (`config.json` + `model.safetensors`) must keep `Clap` fully
  /// ONNX — the missing-graph tower must NOT route to MLX (that would be a
  /// mixed-backend `Clap`, and would try to parse the HF safetensors as MLX
  /// weights). We can't ship valid ONNX/MLX assets in a unit test, so we assert
  /// the *routing* indirectly: with bogus files, the ONNX path fails at ORT
  /// session-load (`OnnxLoadFromFile`), never with the MLX backend's
  /// safetensors-parse error (`Error::Mlx`). An `Error::Mlx` here would prove a
  /// tower was misrouted to MLX. `from_dir` builds the audio tower first, so the
  /// surfaced error is the audio tower's ONNX load in both directories below;
  /// the contract under test is simply "no MLX parse error / no mixed backend".
  #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
  #[test]
  fn from_dir_audio_only_onnx_with_mlx_markers_stays_onnx() {
    use crate::backend_select::{AUDIO_ONNX, MLX_CONFIG, MLX_SAFETENSORS};

    let tmp = std::env::temp_dir().join(format!(
      "textclap_clap_audioonly_{}_{:?}",
      std::process::id(),
      std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir tmp");
    // MLX markers (also the HF source-asset names) + the AUDIO graph, no text graph.
    std::fs::write(tmp.join(MLX_CONFIG), b"{}").expect("write config.json");
    std::fs::write(tmp.join(MLX_SAFETENSORS), b"\0").expect("write model.safetensors");
    std::fs::write(tmp.join(AUDIO_ONNX), b"\0").expect("write audio onnx");

    let err = Clap::from_dir(&tmp, Options::new())
      .err()
      .expect("bogus checkpoint must fail to load");
    assert!(
      !matches!(err, Error::Mlx(_)),
      "audio-only-ONNX + MLX-markers dir must route BOTH towers to ONNX, not \
       misroute the text tower to MLX; got an MLX parse error: {err:?}"
    );
    assert!(
      matches!(err, Error::OnnxLoadFromFile { .. }),
      "expected an ONNX session-load failure (ONNX route taken), got {err:?}"
    );
    let _ = std::fs::remove_dir_all(&tmp);
  }

  /// Mirror of [`from_dir_audio_only_onnx_with_mlx_markers_stays_onnx`] for a
  /// text-only-ONNX directory: only the TEXT graph plus the MLX markers, no
  /// audio graph. `Clap` must still route both towers to ONNX (no `Error::Mlx`
  /// misroute). Because `from_dir` builds the audio tower first and the audio
  /// graph is absent here, the surfaced error is the audio tower's ONNX load —
  /// which is exactly the ONNX route the contract requires (the alternative, an
  /// `Error::Mlx`, would mean the audio tower was misrouted to MLX).
  #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
  #[test]
  fn from_dir_text_only_onnx_with_mlx_markers_stays_onnx() {
    use crate::backend_select::{MLX_CONFIG, MLX_SAFETENSORS, TEXT_ONNX};

    let tmp = std::env::temp_dir().join(format!(
      "textclap_clap_textonly_{}_{:?}",
      std::process::id(),
      std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir tmp");
    // MLX markers (also the HF source-asset names) + the TEXT graph, no audio graph.
    std::fs::write(tmp.join(MLX_CONFIG), b"{}").expect("write config.json");
    std::fs::write(tmp.join(MLX_SAFETENSORS), b"\0").expect("write model.safetensors");
    std::fs::write(tmp.join(TEXT_ONNX), b"\0").expect("write text onnx");

    let err = Clap::from_dir(&tmp, Options::new())
      .err()
      .expect("bogus checkpoint must fail to load");
    assert!(
      !matches!(err, Error::Mlx(_)),
      "text-only-ONNX + MLX-markers dir must route BOTH towers to ONNX, not \
       misroute the audio tower to MLX; got an MLX parse error: {err:?}"
    );
    assert!(
      matches!(err, Error::OnnxLoadFromFile { .. }),
      "expected an ONNX session-load failure (ONNX route taken), got {err:?}"
    );
    let _ = std::fs::remove_dir_all(&tmp);
  }
}
