//! Thin wrapper over HF `tokenizers` 1.0 with archon errors.

use std::path::Path;
use std::sync::Arc;

use archon_core::{Error, Result};
use tokenizers::{DecodeOptions, EncodeOptions};

/// A loaded `tokenizer.json`. Cheap to clone.
#[derive(Clone)]
pub struct Tokenizer {
    inner: Arc<tokenizers::Tokenizer>,
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer").field("vocab_size", &self.vocab_size()).finish()
    }
}

fn err(what: &str, e: impl std::fmt::Display) -> Error {
    Error::invalid(format!("tokenizer {what}: {e}"))
}

impl Tokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let inner = tokenizers::from_file(path).map_err(|e| Error::config(format!("{}: {e}", path.display())))?;
        Ok(Self { inner: Arc::new(inner) })
    }

    /// `tokenizer.json` in an HF checkpoint directory.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        Self::from_file(dir.as_ref().join("tokenizer.json"))
    }

    /// Encode text that already carries its special tokens (a rendered chat):
    /// no BOS/EOS is added; special tokens written in the text are recognized.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut enc = self.inner.encode(text, &EncodeOptions::no_specials()).wait().map_err(|e| err("encode", e))?;
        let enc = enc.pop().ok_or_else(|| err("encode", "no encoding returned"))?;
        Ok(enc.ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        let opts = DecodeOptions::keep_specials().with_skip_special_tokens(skip_special_tokens);
        self.inner.decode(ids, &opts).map_err(|e| err("decode", e))
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }

    /// Vocabulary size including added tokens.
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    pub fn inner(&self) -> &tokenizers::Tokenizer {
        &self.inner
    }
}
