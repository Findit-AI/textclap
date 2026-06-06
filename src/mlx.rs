//! MLX (mlxrs) inference backend — Apple-Silicon only.
//!
//! This is the macOS/arm64 alternative to the default `ort` (ONNX Runtime)
//! inference path. It is compiled unconditionally on `aarch64-apple-darwin`
//! (and nowhere else), because `mlxrs` binds the Metal-backed MLX C++ runtime
//! through `mlx-c` FFI and has no other target. There is no `mlx` Cargo feature
//! — the backend is selected automatically by platform (see Cargo.toml).
//!
//! # Design
//!
//! [`crate::AudioEncoder`], [`crate::TextEncoder`], and [`crate::Clap`] hold an
//! internal backend enum (`Backend::Ort` vs `Backend::Mlx`). The ONNX path is
//! untouched; the MLX path is reached through the platform auto-routing in the
//! public `from_dir` constructors (which probe the checkpoint directory and
//! pick MLX when an MLX checkpoint is present), never a user-facing backend
//! knob. Both backends expose the **same** public API and return the same
//! [`crate::Embedding`] (512-dim, L2-normalized).
//!
//! # Thread-safety consequence on Apple Silicon
//!
//! [`MlxModel`] holds an `Rc<ClapModel>` whose MLX Metal device handles are not
//! thread-safe — `Rc`, not `Arc`, because the MLX runtime is single-threaded.
//! Since this `Mlx` variant is compiled into the backend enums unconditionally
//! on `aarch64-apple-darwin`, and auto-traits are computed over the whole enum,
//! the public [`crate::AudioEncoder`] / [`crate::TextEncoder`] / [`crate::Clap`]
//! are `!Send + !Sync` for *every* instance on this target — including ones built
//! through an ONNX-only constructor (an enum is `Send`/`Sync` only if all its
//! variants are). Off Apple Silicon, where the MLX backend does not exist, those
//! types are `Send + Sync`. This is a deliberate, documented design — the same
//! accepted single-threaded-by-construction trade-off as the sibling
//! `siglip2-naflex` MLX backend — not something the consumer can work around on
//! the ONNX path; an Apple consumer that needs parallelism builds one encoder per
//! thread.
//!
//! # Weight source
//!
//! The MLX backend consumes an **MLX-format checkpoint** (a `config.json` + a
//! weight file + a `tokenizer.json`), not the ONNX graphs. The canonical
//! checkpoint is `laion/clap-htsat-unfused` re-exported to MLX weights. The
//! loader reads `config.json`, then probes the directory for a weight file in
//! priority order — `model.safetensors` (always), then (when the `npz` feature
//! is on) a `*.npz`, then (when the `gguf` feature is on) a `*.gguf` — loads it
//! via the matching `mlxrs` loader, runs the model's `sanitize` key-remap, and
//! builds the dual tower via `mlxrs`.
//!
//! The model dimensions + quantization scheme are always read from
//! `config.json`; the gguf path is a **weight load seam only** — its embedded
//! metadata is NOT mapped to a config, so a gguf checkpoint still requires a
//! `config.json` alongside it.
//!
//! # Dual tower
//!
//! - **Audio:** `mlxrs`'s `ClapModel::embed_audio(&[f32])` takes a 48 kHz mono
//!   waveform and runs its own Slaney mel front-end (the same constants this
//!   crate's [`crate::mel`] uses) → HTSAT Swin tower → audio projection →
//!   L2-normalize, producing the identical embedding the ONNX `AudioEncoder`
//!   produces. The waveform is repeat-padded / head-truncated to the fixed 10 s
//!   window inside `mlxrs`, exactly as this crate's mel front-end does.
//! - **Text:** `mlxrs`'s `ClapModel::embed_text(input_ids, attention_mask)` runs
//!   the RoBERTa tower → CLS → pooler (dense+tanh) → text projection →
//!   L2-normalize. The RoBERTa position-id offset is derived inside `mlxrs` from
//!   the ids, so the wrapper supplies only the `(batch, seq_len)` i32 ids and a
//!   matching `{0,1}` mask. Each text is embedded **individually** (batch 1,
//!   all-`1` mask), mirroring the ONNX `TextEncoder`'s per-text dispatch so the
//!   embedding is batch-invariant.

use std::{path::Path, rc::Rc};

use mlxrs::embeddings::clap::{ClapModel, config::ClapConfig, sanitize};
use tokenizers::Tokenizer;

use crate::{
  clap::Embedding,
  error::{Error, Result},
};

/// The standard safetensors weight-file name inside an MLX checkpoint directory
/// — the always-available baseline format the detector probes first.
const SAFETENSORS_FILE: &str = "model.safetensors";
/// The standard config file name inside an MLX checkpoint directory.
const CONFIG_FILE: &str = "config.json";
/// The standard tokenizer file name inside an MLX checkpoint directory.
const TOKENIZER_FILE: &str = "tokenizer.json";

/// The dimension of a CLAP embedding (`projection_dim = 512`). Both towers
/// project into this shared contrastive space.
const EMBEDDING_DIM: usize = 512;

/// The maximum real-token sequence length CLAP's RoBERTa accepts
/// (`max_position_embeddings - 2 = 512`, the two reserved for the RoBERTa
/// `padding_idx` offset). Matches this crate's `TEXT_MAX_TOKENS` (`text.rs`) and
/// `mlxrs`'s CLAP text tower (`TextEncoding::max_length`). Tokens beyond this
/// would index past the position-embedding table; truncation is a hard model
/// constraint, not a tunable preference.
const TEXT_MAX_TOKENS: usize = 512;

/// The per-layer quantization marker `mlxrs` (and mlx-embeddings) use: a
/// quantized `nn.Linear` / `nn.Embedding` stores its packed weight alongside a
/// sibling `<prefix>.scales` tensor. Its presence ANYWHERE in the loaded weight
/// map is the sole signal that the checkpoint is quantized (mlx-embeddings'
/// `get_class_predicate`'s `f"{p}.scales" in weights`), exactly the convention
/// [`ClapModel::from_weights_quantized`] keys its per-layer dense-vs-quantized
/// choice on.
const QUANT_SCALES_SUFFIX: &str = ".scales";

/// Discriminate a dense from a quantized MLX checkpoint by the `mlxrs`
/// convention: a quantized checkpoint carries at least one `<layer>.scales`
/// sibling tensor (see [`QUANT_SCALES_SUFFIX`]); a dense one carries none. This
/// is the same `.scales`-presence signal `mlxrs` resolves per layer inside
/// [`ClapModel::from_weights_quantized`] — checked here over the whole
/// (sanitized) weight map to pick the load entry point.
fn weights_are_quantized(weights: &std::collections::HashMap<String, mlxrs::Array>) -> bool {
  weights.keys().any(|k| k.ends_with(QUANT_SCALES_SUFFIX))
}

/// Probe `dir` for an MLX weight file in priority order and load it via the
/// matching `mlxrs` loader, returning the raw (pre-`sanitize`) weight map.
///
/// Priority:
/// 1. `model.safetensors` → [`mlxrs::io::load_safetensors`] (always available).
/// 2. *(feature `npz`)* a `*.npz` (`model.npz` / `weights.npz`, else the single
///    `.npz` in the dir) → [`mlxrs::io::load_npz`].
/// 3. *(feature `gguf`)* a `*.gguf` (`model.gguf`, else the single `.gguf`) →
///    [`mlxrs::io::load_gguf`] (its `.0` weight map; the gguf metadata is NOT
///    mapped to a config — `config.json` is still read separately).
///
/// Returns [`Error::Mlx`] (no MLX checkpoint) when no weight file in any enabled
/// format is present. The npz/gguf branches are compiled only when the
/// corresponding crate feature is enabled, so a default (safetensors-only) build
/// neither compiles nor depends on them.
fn load_weights(dir: &Path) -> Result<std::collections::HashMap<String, mlxrs::Array>> {
  let safetensors = dir.join(SAFETENSORS_FILE);
  if safetensors.is_file() {
    return mlxrs::io::load_safetensors(&safetensors).map_err(Error::from_mlx);
  }

  #[cfg(feature = "npz")]
  if let Some(npz) = find_weight_file(dir, "npz", &["model.npz", "weights.npz"]) {
    return mlxrs::io::load_npz(&npz).map_err(Error::from_mlx);
  }

  #[cfg(feature = "gguf")]
  if let Some(gguf) = find_weight_file(dir, "gguf", &["model.gguf"]) {
    return mlxrs::io::load_gguf(&gguf)
      .map(|(w, _meta)| w)
      .map_err(Error::from_mlx);
  }

  Err(Error::Mlx(format!(
    "no MLX checkpoint weight file in {}: expected {SAFETENSORS_FILE}{}",
    dir.display(),
    enabled_format_hint(),
  )))
}

/// Suffix listing the additional weight formats the build accepts, for the
/// "no MLX checkpoint" error. Empty on a default (safetensors-only) build.
fn enabled_format_hint() -> &'static str {
  match (cfg!(feature = "npz"), cfg!(feature = "gguf")) {
    (true, true) => " (or a *.npz / *.gguf)",
    (true, false) => " (or a *.npz)",
    (false, true) => " (or a *.gguf)",
    (false, false) => "",
  }
}

/// Find a single weight file of the given `extension` in `dir`: prefer one of
/// the `preferred` canonical names (in order), else the **sole** file with that
/// extension. Returns `None` if none is present or the choice is ambiguous (more
/// than one candidate and no preferred name matched), so a malformed multi-shard
/// layout falls through to the typed "no checkpoint" error rather than picking
/// an arbitrary file.
///
/// Only referenced from the `npz` / `gguf` detection branches, so it is dead
/// (and `cfg`-elided) on a default build.
#[cfg(any(feature = "npz", feature = "gguf"))]
fn find_weight_file(dir: &Path, extension: &str, preferred: &[&str]) -> Option<std::path::PathBuf> {
  for name in preferred {
    let candidate = dir.join(name);
    if candidate.is_file() {
      return Some(candidate);
    }
  }
  let mut sole: Option<std::path::PathBuf> = None;
  for entry in std::fs::read_dir(dir).ok()?.flatten() {
    let path = entry.path();
    if path.extension().and_then(|e| e.to_str()) == Some(extension) && path.is_file() {
      if sole.is_some() {
        // More than one `.<ext>` file and no preferred name matched: ambiguous.
        return None;
      }
      sole = Some(path);
    }
  }
  sole
}

/// A loaded MLX CLAP-HTSAT-unfused dual-tower model. Shared (`Rc`) between an
/// [`crate::AudioEncoder`] and a [`crate::TextEncoder`] when both are built from
/// the same checkpoint (via [`crate::Clap::from_dir`]).
///
/// `mlxrs`'s `ClapModel::embed_*` take `&self`, so this is immutable after
/// construction. `Rc` (not `Arc`) because `ClapModel` is `!Send + !Sync` — it
/// holds MLX device-array handles that are not safe to move or share across
/// threads — so an MLX-backed encoder is single-threaded (`!Send`) by
/// construction, unlike the `ort`-backed `Send` encoder. The `Rc` clone is a
/// cheap refcount bump, so a single loaded model backs both towers without
/// reloading the weights.
#[derive(Clone)]
pub(crate) struct MlxModel {
  model: Rc<ClapModel>,
}

impl MlxModel {
  /// Load a model from an MLX checkpoint directory containing `config.json`
  /// and a weight file in any enabled format (`model.safetensors`, or — with
  /// the `npz`/`gguf` features — a `*.npz`/`*.gguf`; see [`load_weights`]).
  pub(crate) fn from_dir(dir: &Path) -> Result<Self> {
    let config_path = dir.join(CONFIG_FILE);

    let config_json = std::fs::read_to_string(&config_path).map_err(|source| Error::Io {
      path: config_path.clone(),
      source,
    })?;
    let config = ClapConfig::from_json(&config_json).map_err(Error::from_mlx)?;

    let raw = load_weights(dir)?;
    let weights = sanitize(raw).map_err(Error::from_mlx)?;

    // An MLX CLAP checkpoint may be a QUANTIZED safetensors (per-layer
    // `.scales` / `.biases` siblings on the RoBERTa / HTSAT / projection
    // `nn.Linear`s + the token embedding), not dense f32. Pick the load entry
    // point by the `mlxrs` convention: the presence of any `<layer>.scales`
    // sibling in the (sanitized) weight map is the sole quantized signal. A
    // dense checkpoint (no `.scales`) loads via the plain `from_weights`; a
    // quantized one loads via `from_weights_quantized` with the
    // `(group_size, bits, mode)` parsed from the `config.json` `quantization`
    // block — `mlxrs::lm::quant::parse_quantization` is the golden read-path
    // parser (it returns `None` for a dense config, so it is also the no-op for
    // the dense branch). `from_weights_quantized` then resolves the per-layer
    // dense-vs-quantized split off the same `.scales` markers.
    let model = if weights_are_quantized(&weights) {
      let quantization =
        mlxrs::lm::quant::parse_quantization(&config_json).map_err(Error::from_mlx)?;
      ClapModel::from_weights_quantized(config, weights, quantization.as_ref())
        .map_err(Error::from_mlx)?
    } else {
      ClapModel::from_weights(config, weights).map_err(Error::from_mlx)?
    };

    Ok(Self {
      model: Rc::new(model),
    })
  }

  /// Load and prepare the tokenizer for the **MLX** text path from
  /// `tokenizer.json` in the checkpoint directory.
  ///
  /// Truncation is forced to [`TEXT_MAX_TOKENS`] (`512`) — the RoBERTa
  /// position-embedding table is fixed, so this is a hard model constraint
  /// (mirrors this crate's `force_max_length_truncation`). Padding is **disabled**:
  /// the MLX text path embeds each text individually (one batch-1 forward with an
  /// all-`1` mask), so the tokenizer's padding configuration is never load-bearing
  /// — disabling it keeps `encode` returning only the real ids (+ RoBERTa's `<s>`
  /// / `</s>` special tokens) from which the per-text `(1, seq_len)` id row is
  /// built.
  pub(crate) fn prepare_tokenizer(dir: &Path) -> Result<Tokenizer> {
    let tok_path = dir.join(TOKENIZER_FILE);
    let mut tokenizer =
      Tokenizer::from_file(&tok_path).map_err(|source| Error::TokenizerLoadFromFile {
        path: tok_path,
        source,
      })?;
    // RoBERTa's position table is fixed at `max_position_embeddings`; truncation
    // at `TEXT_MAX_TOKENS` is a hard model constraint. `with_truncation` only
    // errors on `stride > max_length`, irrelevant here.
    tokenizer
      .with_truncation(Some(tokenizers::TruncationParams {
        max_length: TEXT_MAX_TOKENS,
        strategy: tokenizers::TruncationStrategy::LongestFirst,
        stride: 0,
        direction: tokenizers::TruncationDirection::Right,
      }))
      .map_err(Error::TokenizerConfig)?;
    // Embed per-text → padding is irrelevant; disable it so `encode` yields only
    // the real ids.
    tokenizer.with_padding(None);
    Ok(tokenizer)
  }

  /// Encode a single 48 kHz mono `&[f32]` waveform to its 512-dim L2-normalized
  /// [`Embedding`] via `mlxrs`'s `ClapModel::embed_audio` (its own Slaney mel
  /// front-end → HTSAT Swin tower → audio projection → L2-normalize).
  pub(crate) fn embed_audio(&self, samples: &[f32]) -> Result<Embedding> {
    let embedding = self.model.embed_audio(samples).map_err(Error::from_mlx)?;
    let row = eval_single_row(embedding.array())?;
    embedding_from_row(&row)
  }

  /// Encode a single text string to its 512-dim L2-normalized [`Embedding`].
  ///
  /// Tokenizes with RoBERTa's special tokens (truncating at [`TEXT_MAX_TOKENS`]),
  /// builds a batch-1 `(1, seq_len)` i32 id row + an all-`1` `{0,1}` mask, and
  /// runs `mlxrs`'s `ClapModel::embed_text` (RoBERTa → CLS → pooler → text
  /// projection → L2-normalize). The RoBERTa position-id offset is derived inside
  /// `mlxrs` from the ids. Embedding per-text (batch 1) makes the embedding
  /// batch-invariant, mirroring the ONNX `TextEncoder`'s per-text dispatch.
  pub(crate) fn embed_text(&self, tokenizer: &Tokenizer, text: &str) -> Result<Embedding> {
    let encoding = tokenizer.encode(text, true).map_err(Error::Tokenize)?;
    let ids = build_input_ids(encoding.get_ids())?;
    let seq = ids.len();

    let input_ids =
      mlxrs::Array::from_slice::<i32>(&ids, &(1usize, seq)).map_err(Error::from_mlx)?;
    // All-`1` mask of the same `(1, seq_len)` shape — every token is real (a
    // single text, no padding). `mlxrs`'s `encode_text` pins the mask shape to
    // the ids shape, so it must match exactly.
    let mask_data = vec![1.0f32; seq];
    let attention_mask =
      mlxrs::Array::from_slice::<f32>(&mask_data, &(1usize, seq)).map_err(Error::from_mlx)?;

    let embedding = self
      .model
      .embed_text(&input_ids, &attention_mask)
      .map_err(Error::from_mlx)?;
    let row = eval_single_row(embedding.array())?;
    embedding_from_row(&row)
  }
}

/// Convert a `tokenizers` `u32` id batch to the `i32` MLX consumes (the embedding
/// gather index dtype), rejecting any id above `i32::MAX` (which an `as` cast
/// would wrap to a negative gather index) with a typed [`Error::Mlx`] naming the
/// offending id.
///
/// Factored out so the construction is unit-testable without the GPU model.
pub(crate) fn build_input_ids(ids: &[u32]) -> Result<Vec<i32>> {
  let mut out: Vec<i32> = Vec::new();
  out.try_reserve_exact(ids.len()).map_err(|e| {
    Error::Mlx(format!(
      "failed to reserve {} text input_ids: {e}",
      ids.len()
    ))
  })?;
  for &id in ids {
    out.push(checked_id(id)?);
  }
  Ok(out)
}

/// Convert a `tokenizers` `u32` id to the `i32` MLX consumes, rejecting any id
/// above `i32::MAX` (which an `as` cast would wrap to a negative gather index)
/// with a typed [`Error::Mlx`] naming the offending id.
fn checked_id(id: u32) -> Result<i32> {
  i32::try_from(id).map_err(|_| {
    Error::Mlx(format!(
      "tokenizer id {id} exceeds i32::MAX for MLX input_ids"
    ))
  })
}

/// Evaluate a `(1, dim)` MLX embedding array and return the single owned
/// `Vec<f32>` row. The array is cast to f32 (a no-op for an already-f32
/// embedding; the needed cast for an f16/bf16/quantized-checkpoint embedding)
/// before `eval` so the model's tensors are never mutated.
fn eval_single_row(arr: &mlxrs::Array) -> Result<Vec<f32>> {
  let shape = arr.shape();
  if shape.len() != 2 || shape[0] != 1 {
    return Err(Error::Mlx(format!(
      "expected a (1, dim) embedding tensor, got shape {shape:?}"
    )));
  }
  // Cast to f32 before the host copy: a half-precision (f16/bf16) or quantized
  // MLX checkpoint yields an embedding in its activation dtype (the tower
  // preserves it through `l2_normalize`), and `to_vec::<f32>` is dtype-strict.
  // `astype` is a no-op for an already-f32 embedding and produces a NEW array,
  // so the model's tensors are never mutated (the property the prior
  // `try_clone` had).
  let mut owned = arr.astype(mlxrs::Dtype::F32).map_err(Error::from_mlx)?;
  owned.eval().map_err(Error::from_mlx)?;
  owned.to_vec::<f32>().map_err(Error::from_mlx)
}

/// Wrap one already-L2-normalized model-output row into an [`Embedding`].
///
/// `mlxrs`'s `embed_audio` / `embed_text` L2-normalize their output, so the row
/// is unit-norm to f32 ULP. [`Embedding::from_slice_normalizing`] validates the
/// dim (512), rejects all-zero / non-finite rows, and re-normalizes (a no-op
/// within ULP) — the same finalize the ONNX backend uses (its outputs are not
/// flagged unit-norm, so it always re-normalizes too).
fn embedding_from_row(row: &[f32]) -> Result<Embedding> {
  if row.len() != EMBEDDING_DIM {
    return Err(Error::EmbeddingDimMismatch {
      expected: EMBEDDING_DIM,
      got: row.len(),
    });
  }
  Embedding::from_slice_normalizing(row)
}

#[cfg(test)]
mod tests {
  use std::collections::HashMap;

  use super::*;

  /// A 1-element f32 [`mlxrs::Array`] stand-in for a weight tensor — the
  /// discriminator only inspects the map's KEYS, never a value's data, so the
  /// shape/contents are immaterial.
  fn dummy() -> mlxrs::Array {
    mlxrs::Array::from_slice::<f32>(&[0.0], &(1usize,)).expect("1-elem array")
  }

  /// A weight map whose key set mirrors a DENSE checkpoint (only `.weight` /
  /// `.bias` siblings, no `.scales`) is classified dense — it routes to
  /// `from_weights`. This pins the dense side of the dense-vs-quantized load
  /// discriminator without needing the GPU model or a real checkpoint.
  #[test]
  fn discriminator_classifies_dense_weight_map() {
    let mut weights: HashMap<String, mlxrs::Array> = HashMap::new();
    weights.insert(
      "encoder.layer.0.attention.self.query.weight".to_string(),
      dummy(),
    );
    weights.insert(
      "encoder.layer.0.attention.self.query.bias".to_string(),
      dummy(),
    );
    weights.insert("embeddings.word_embeddings.weight".to_string(), dummy());
    assert!(
      !weights_are_quantized(&weights),
      "a `.weight`/`.bias`-only map must be classified dense"
    );
  }

  /// A weight map carrying a single `<layer>.scales` sibling (a quantized
  /// projection's packed weight) is classified quantized — it routes to
  /// `from_weights_quantized`. A `.scales` ANYWHERE in the map flips the
  /// discriminator, even when most layers stay dense.
  #[test]
  fn discriminator_classifies_quantized_weight_map() {
    let mut weights: HashMap<String, mlxrs::Array> = HashMap::new();
    // A dense audio layer…
    weights.insert("patch_embed.proj.weight".to_string(), dummy());
    // …plus a quantized text projection's packed triple (`.weight` + `.scales`
    // + `.biases`). The `.scales` sibling is the signal.
    weights.insert("text_projection.linear1.weight".to_string(), dummy());
    weights.insert("text_projection.linear1.scales".to_string(), dummy());
    weights.insert("text_projection.linear1.biases".to_string(), dummy());
    assert!(
      weights_are_quantized(&weights),
      "a map with any `.scales` sibling must be classified quantized"
    );
  }

  /// A `.biases` sibling WITHOUT a `.scales` sibling does NOT trip the
  /// discriminator: a dense `nn.Linear` also has a bias, and only `.scales` is
  /// the quantization marker (a quantized layer always carries `.scales`;
  /// `.biases` alone is a dense bias). Guards against a false-positive quantized
  /// classification of a dense biased layer.
  #[test]
  fn discriminator_biases_without_scales_is_dense() {
    let mut weights: HashMap<String, mlxrs::Array> = HashMap::new();
    weights.insert("text_projection.linear1.weight".to_string(), dummy());
    weights.insert("text_projection.linear1.biases".to_string(), dummy());
    assert!(
      !weights_are_quantized(&weights),
      "a `.biases` sibling without `.scales` is a dense bias, not a quant marker"
    );
  }

  /// A tokenizer id above `i32::MAX` is rejected with a typed [`Error::Mlx`]
  /// naming the offending id, rather than wrapping (via an `as` cast) to a
  /// negative MLX gather index.
  #[test]
  fn overflowing_id_is_rejected_not_wrapped() {
    let bad = (i32::MAX as u32) + 1; // first id an i32 cannot hold
    let err = build_input_ids(&[10, bad, 20]).expect_err("overflow id must reject");
    match err {
      Error::Mlx(msg) => assert!(
        msg.contains(&bad.to_string()),
        "error must name the offending id {bad}, got {msg:?}"
      ),
      other => panic!("expected Error::Mlx, got {other}"),
    }
  }

  /// The boundary id `i32::MAX` itself is in range and converts cleanly (no
  /// off-by-one in the `try_from` guard).
  #[test]
  fn max_i32_id_is_accepted() {
    let max = i32::MAX as u32;
    let ids = build_input_ids(&[max]).expect("i32::MAX id must round-trip, not reject");
    assert_eq!(ids[0], i32::MAX);
  }

  /// A normal id batch round-trips verbatim to `i32`.
  #[test]
  fn normal_ids_round_trip() {
    let ids = build_input_ids(&[0, 5, 9, 1, 1]).expect("normal ids convert");
    assert_eq!(ids, vec![0, 5, 9, 1, 1]);
  }

  /// `embedding_from_row` rejects a wrong-dimension row with the typed
  /// dimension-mismatch error (not a panic), before normalization.
  #[test]
  fn embedding_from_row_rejects_wrong_dim() {
    let row = vec![0.0f32; 256];
    let err = embedding_from_row(&row).expect_err("wrong dim must reject");
    assert!(matches!(
      err,
      Error::EmbeddingDimMismatch {
        expected: 512,
        got: 256
      }
    ));
  }

  /// A quantized / fp16 MLX checkpoint yields an embedding in f16; the strict
  /// `to_vec::<f32>` would fail without the astype cast. Build an f16 `(1, dim)`
  /// array and assert `eval_single_row` extracts it to the right f32 row.
  #[test]
  fn eval_single_row_casts_half_precision_embedding_to_f32() {
    let dense = mlxrs::Array::from_slice::<f32>(&[1.0, 2.0, 3.0], &(1, 3)).unwrap();
    let half = dense.astype(mlxrs::Dtype::F16).unwrap();
    assert_eq!(eval_single_row(&half).unwrap(), vec![1.0_f32, 2.0, 3.0]);
  }

  /// A malformed `config.json` is rejected at construction with a typed
  /// [`Error::Mlx`] (the `ClapConfig::from_json` parse failure), BEFORE any
  /// weights are loaded — `from_dir` parses the config first. No
  /// `model.safetensors` is needed on disk because the parse fails first.
  #[test]
  fn from_dir_rejects_malformed_config() {
    let dir = std::env::temp_dir().join(format!(
      "textclap_mlx_badcfg_{}_{:?}",
      std::process::id(),
      std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir tmp");
    // Not valid JSON — `ClapConfig::from_json` (serde_json) must reject it.
    std::fs::write(dir.join(CONFIG_FILE), b"{ not json").expect("write bad config.json");
    // `MlxModel` is not `Debug` (it holds an `Rc`-backed device model), so use
    // `.err()` rather than `expect_err`.
    let err = MlxModel::from_dir(&dir)
      .err()
      .expect("a malformed config.json must be rejected");
    assert!(
      matches!(err, Error::Mlx(_)),
      "expected Error::Mlx for a malformed config, got {err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
  }

  /// A missing `config.json` is rejected at construction with a typed
  /// [`Error::Io`] naming the path (the first read `from_dir` performs), rather
  /// than a panic.
  #[test]
  fn from_dir_missing_config_is_io_error() {
    let dir = std::env::temp_dir().join(format!(
      "textclap_mlx_nocfg_{}_{:?}",
      std::process::id(),
      std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir tmp");
    // No config.json written.
    let err = MlxModel::from_dir(&dir)
      .err()
      .expect("a missing config.json must be rejected");
    assert!(
      matches!(err, Error::Io { .. }),
      "expected Error::Io for a missing config, got {err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
  }

  /// Create a fresh temp dir for a format-detection test, named for `tag`.
  fn detect_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
      "textclap_mlx_detect_{tag}_{}_{:?}",
      std::process::id(),
      std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp detect dir");
    dir
  }

  /// `load_weights` over a dir with no weight file in any enabled format returns
  /// the typed "no MLX checkpoint" [`Error::Mlx`] (naming `model.safetensors`),
  /// rather than a panic.
  #[test]
  fn load_weights_no_weight_file_is_typed_error() {
    let dir = detect_dir("none");
    // The `Ok` type (`HashMap<_, Array>`) is not `Debug`, so destructure the
    // `Result` directly rather than via `expect_err`.
    let result = load_weights(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    match result {
      Err(Error::Mlx(msg)) => assert!(
        msg.contains("model.safetensors"),
        "the no-checkpoint error must name model.safetensors, got {msg:?}"
      ),
      Err(other) => panic!("expected Error::Mlx for a weight-less dir, got {other}"),
      Ok(_) => panic!("a dir with no weight file must be rejected"),
    }
  }

  /// The npz weight-file detector prefers a canonical `model.npz` and otherwise
  /// accepts the sole `.npz` in the dir, but reports `None` (ambiguous → falls
  /// through to the typed no-checkpoint error) when several `.npz` files exist
  /// and none is a preferred name. Empty marker files suffice — the detector
  /// only inspects names/extensions, never contents.
  #[cfg(feature = "npz")]
  #[test]
  fn find_weight_file_npz_prefers_canonical_then_sole() {
    let sole = detect_dir("npz_sole");
    std::fs::write(sole.join("export.npz"), b"").expect("write export.npz");
    let picked = find_weight_file(&sole, "npz", &["model.npz", "weights.npz"])
      .expect("the sole .npz must be selected");
    assert_eq!(picked, sole.join("export.npz"));
    let _ = std::fs::remove_dir_all(&sole);

    let canon = detect_dir("npz_canon");
    std::fs::write(canon.join("export.npz"), b"").expect("write export.npz");
    std::fs::write(canon.join("model.npz"), b"").expect("write model.npz");
    let picked = find_weight_file(&canon, "npz", &["model.npz", "weights.npz"])
      .expect("model.npz must win over a non-canonical sibling");
    assert_eq!(picked, canon.join("model.npz"));
    let _ = std::fs::remove_dir_all(&canon);

    let ambig = detect_dir("npz_ambig");
    std::fs::write(ambig.join("a.npz"), b"").expect("write a.npz");
    std::fs::write(ambig.join("b.npz"), b"").expect("write b.npz");
    assert!(
      find_weight_file(&ambig, "npz", &["model.npz", "weights.npz"]).is_none(),
      "two non-canonical .npz files must be ambiguous (None)"
    );
    let _ = std::fs::remove_dir_all(&ambig);
  }

  /// The gguf weight-file detector prefers a canonical `model.gguf` and
  /// otherwise accepts the sole `.gguf` in the dir.
  #[cfg(feature = "gguf")]
  #[test]
  fn find_weight_file_gguf_prefers_canonical_then_sole() {
    let sole = detect_dir("gguf_sole");
    std::fs::write(sole.join("q8.gguf"), b"").expect("write q8.gguf");
    let picked =
      find_weight_file(&sole, "gguf", &["model.gguf"]).expect("the sole .gguf must be selected");
    assert_eq!(picked, sole.join("q8.gguf"));
    let _ = std::fs::remove_dir_all(&sole);

    let canon = detect_dir("gguf_canon");
    std::fs::write(canon.join("q8.gguf"), b"").expect("write q8.gguf");
    std::fs::write(canon.join("model.gguf"), b"").expect("write model.gguf");
    let picked = find_weight_file(&canon, "gguf", &["model.gguf"])
      .expect("model.gguf must win over a non-canonical sibling");
    assert_eq!(picked, canon.join("model.gguf"));
    let _ = std::fs::remove_dir_all(&canon);
  }

  /// `model.safetensors` wins over a present `*.npz`/`*.gguf` regardless of which
  /// features are on: the detector probes safetensors first. With an empty
  /// safetensors marker present, `load_weights` reaches the real
  /// `load_safetensors` (which surfaces an `mlxrs` parse error on the empty
  /// file — proving safetensors was the selected branch, not npz/gguf).
  #[test]
  fn load_weights_prefers_safetensors_first() {
    let dir = detect_dir("prefer_st");
    std::fs::write(dir.join(SAFETENSORS_FILE), b"").expect("write empty safetensors");
    #[cfg(feature = "npz")]
    std::fs::write(dir.join("model.npz"), b"").expect("write model.npz");
    #[cfg(feature = "gguf")]
    std::fs::write(dir.join("model.gguf"), b"").expect("write model.gguf");
    // The `Ok` type is not `Debug`, so destructure the `Result` directly.
    let result = load_weights(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    match result {
      Err(Error::Mlx(_)) => {}
      Err(other) => panic!("expected an Error::Mlx from the safetensors loader, got {other}"),
      Ok(_) => panic!("an empty safetensors must surface a load error, not succeed"),
    }
  }
}
