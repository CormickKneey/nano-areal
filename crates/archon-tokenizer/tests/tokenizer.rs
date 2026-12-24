use std::path::{Path, PathBuf};

use archon_core::Error;
use archon_tokenizer::Tokenizer;

const IM_START: u32 = 257;
const IM_END: u32 = 258;
const TOOL_CALL: u32 = 259;

fn tiny_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny-qwen3-vl")
}

fn tiny() -> Tokenizer {
    Tokenizer::from_dir(tiny_dir()).unwrap()
}

#[test]
fn from_dir_and_from_file_load_the_same_tokenizer() {
    let a = tiny();
    let b = Tokenizer::from_file(tiny_dir().join("tokenizer.json")).unwrap();
    assert_eq!(a.vocab_size(), b.vocab_size());
    assert_eq!(a.encode("héllo").unwrap(), b.encode("héllo").unwrap());
    assert_eq!(format!("{a:?}"), format!("Tokenizer {{ vocab_size: {} }}", a.vocab_size()));
}

#[test]
fn missing_or_malformed_tokenizer_files_are_config_errors() {
    let scratch = Path::new(env!("CARGO_TARGET_TMPDIR")).join("archon-tokenizer-bad-tokenizer");
    std::fs::create_dir_all(&scratch).unwrap();
    std::fs::write(scratch.join("tokenizer.json"), "{\"not\": \"a tokenizer\"}").unwrap();
    for result in [
        Tokenizer::from_dir(tiny_dir().join("no-such-dir")),
        Tokenizer::from_file(tiny_dir().join("config.json")),
        Tokenizer::from_dir(&scratch),
    ] {
        assert!(matches!(result, Err(Error::Config(_))), "{result:?}");
    }
}

#[test]
fn encode_maps_bytes_without_adding_special_tokens() {
    let tok = tiny();
    assert_eq!(tok.encode("abc").unwrap(), [97, 98, 99]);
    assert_eq!(tok.encode("é").unwrap(), [0xC3, 0xA9]);
    assert!(tok.encode("").unwrap().is_empty());
}

#[test]
fn special_and_added_tokens_encode_as_single_ids() {
    let tok = tiny();
    assert_eq!(tok.encode("<|im_start|>a<|im_end|><tool_call>").unwrap(), [IM_START, 97, IM_END, TOOL_CALL]);
}

#[test]
fn decode_inverts_encode() {
    let tok = tiny();
    for text in ["", "a é\n世<|im_end|><tool_call>", "héllo 世界 🙂\t\r\n", "<|im_start|>user\nhi<|im_end|>\n"] {
        let ids = tok.encode(text).unwrap();
        assert_eq!(tok.decode(&ids, false).unwrap(), text, "{text:?}");
    }
}

#[test]
fn decode_can_skip_special_tokens_only() {
    let tok = tiny();
    let ids = tok.encode("<|im_start|>hi<|im_end|><tool_call>").unwrap();
    assert_eq!(tok.decode(&ids, true).unwrap(), "hi<tool_call>");
    assert_eq!(tok.decode(&ids, false).unwrap(), "<|im_start|>hi<|im_end|><tool_call>");
}

#[test]
fn token_and_id_lookups_are_inverse() {
    let tok = tiny();
    for (token, id) in [("<|im_start|>", IM_START), ("<|im_end|>", IM_END), ("<tool_call>", TOOL_CALL)] {
        assert_eq!(tok.token_to_id(token), Some(id));
        assert_eq!(tok.id_to_token(id).as_deref(), Some(token));
    }
    assert_eq!(tok.token_to_id("<|no such token|>"), None);
    assert_eq!(tok.id_to_token(100_000), None);
}

#[test]
fn token_bytes_cover_every_byte_value() {
    let tok = tiny();
    for b in 0..=255u8 {
        assert_eq!(tok.token_bytes(b as u32), Some(vec![b]), "byte {b}");
    }
}

#[test]
fn token_bytes_reassemble_the_encoded_text() {
    let tok = tiny();
    let text = "a é\n世<|im_end|><tool_call>";
    let ids = tok.encode(text).unwrap();
    let bytes: Vec<u8> = ids.iter().flat_map(|&i| tok.token_bytes(i).unwrap()).collect();
    assert_eq!(String::from_utf8(bytes).unwrap(), text);
}

#[test]
fn token_bytes_of_unknown_ids_are_none() {
    assert_eq!(tiny().token_bytes(100_000), None);
}
