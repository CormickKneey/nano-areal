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

    /// The bytes token `id` contributes to decoded text (special tokens
    /// kept): byte-level vocab entries map back through GPT-2's byte table,
    /// added tokens are their literal text, other decoders decode the id
    /// alone. `None` outside the vocabulary.
    pub fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        let token = self.inner.id_to_token(id)?;
        if matches!(self.inner.get_decoder(), Some(tokenizers::decoders::Decoder::ByteLevel(_))) {
            let bytes = token.chars().map(gpt2_byte).collect::<Option<Vec<u8>>>();
            return Some(bytes.unwrap_or_else(|| token.into_bytes()));
        }
        self.decode(&[id], false).ok().map(String::into_bytes)
    }

    /// Vocabulary size including added tokens.
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    pub fn inner(&self) -> &tokenizers::Tokenizer {
        &self.inner
    }
}

fn gpt2_printable(b: u8) -> bool {
    matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF)
}

/// Inverse of GPT-2's `bytes_to_unicode`: printable bytes map to the same
/// code point, the other 68 to `256 + n` in byte order.
fn gpt2_byte(c: char) -> Option<u8> {
    let c = c as u32;
    if c < 256 {
        return gpt2_printable(c as u8).then_some(c as u8);
    }
    (0..=255u8).filter(|&b| !gpt2_printable(b)).nth((c - 256) as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_bytes_reassemble_the_decoded_text() {
        let tok = Tokenizer::from_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/tiny-qwen3-vl")).unwrap();
        let text = "a é\n世<|im_end|><tool_call>";
        let ids = tok.encode(text).unwrap();
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| tok.token_bytes(i).unwrap()).collect();
        assert_eq!(String::from_utf8(bytes).unwrap(), text);
        assert_eq!(tok.token_bytes(b'\n'.into()), Some(vec![b'\n']));
        assert_eq!(tok.token_bytes(100_000), None);
        assert_eq!((0..=255).filter_map(|b: u32| gpt2_byte(char::from_u32(b + 256).unwrap())).count(), 68);
    }
}
