use std::path::{Path, PathBuf};

use archon_core::{Error, HostTensor, MediaInput, MediaMeta, Modality, ProcessedMedia, Result};
use archon_tokenizer::{
    ChatFormat, ChatTemplate, HermesToolParser, NoToolParser, ParsedOutput, Prompt, PromptExpander, RenderOptions,
    Tokenizer, ToolCall,
};
use serde_json::json;

const IMAGE_PAD: &str = "<|image_pad|>";

struct PadPerPatch;

impl PromptExpander for PadPerPatch {
    fn expand(&self, text: &str, media: &[ProcessedMedia]) -> Result<String> {
        let mut parts = text.split(IMAGE_PAD);
        let mut out = parts.next().unwrap_or_default().to_string();
        let mut items = media.iter();
        for part in parts {
            let item = items.next().ok_or_else(|| Error::invalid("more placeholders than media"))?;
            out.push_str(&IMAGE_PAD.repeat(item.input.meta.grid.iter().product()));
            out.push_str(part);
        }
        if items.next().is_some() {
            return Err(Error::invalid("more media than placeholders"));
        }
        Ok(out)
    }
}

fn tiny_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/tiny-qwen3-vl")
}

fn format_with(parser: impl archon_tokenizer::ToolParser + 'static) -> ChatFormat {
    let template = ChatTemplate::from_source(
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
    )
    .unwrap();
    ChatFormat::new(template, Tokenizer::from_dir(tiny_dir()).unwrap(), PadPerPatch, parser)
}

fn image(grid: [usize; 3]) -> ProcessedMedia {
    let rows = grid.iter().product();
    let data = HostTensor::new(vec![rows, 1], vec![0.5; rows]).unwrap();
    ProcessedMedia::new(MediaInput { meta: MediaMeta { modality: Modality::Image, grid }, data }, vec![])
}

#[test]
fn render_delegates_to_the_template() {
    let f = format_with(HermesToolParser);
    let messages = json!([{"role": "user", "content": "hi"}]);
    let opts = RenderOptions { add_generation_prompt: true, ..Default::default() };
    assert_eq!(f.render(&messages, &opts).unwrap(), f.template().render(&messages, &opts).unwrap());
    assert_eq!(f.render(&messages, &opts).unwrap(), "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
    assert!(matches!(f.render(&json!("hi"), &opts), Err(Error::Invalid(_))));
}

#[test]
fn encode_expands_then_tokenizes_and_keeps_the_media() {
    let f = format_with(HermesToolParser);
    let media = vec![image([1, 1, 2]), image([1, 1, 3])];
    let rendered = format!("a{IMAGE_PAD}b{IMAGE_PAD}");
    let prompt = f.encode(&rendered, media.clone()).unwrap();
    let text = format!("a{}b{}", IMAGE_PAD.repeat(2), IMAGE_PAD.repeat(3));
    let pad = f.tokenizer().token_to_id(IMAGE_PAD).unwrap();
    assert_eq!(prompt, Prompt { ids: f.tokenizer().encode(&text).unwrap(), text, media });
    assert_eq!(prompt.ids, [97, pad, pad, 98, pad, pad, pad]);
    assert_eq!(f.expander().expand(&rendered, &prompt.media).unwrap(), prompt.text);
}

#[test]
fn encode_of_text_only_prompts() {
    let f = format_with(HermesToolParser);
    assert_eq!(f.encode("", vec![]).unwrap(), Prompt { text: String::new(), ids: vec![], media: vec![] });
    let prompt = f.encode("<|im_start|>user\nhé<|im_end|>\n", vec![]).unwrap();
    assert_eq!(prompt.ids[0], f.tokenizer().token_to_id("<|im_start|>").unwrap());
    assert_eq!(f.tokenizer().decode(&prompt.ids, false).unwrap(), prompt.text);
}

#[test]
fn expander_errors_fail_the_encode() {
    let f = format_with(HermesToolParser);
    for (rendered, media) in [(IMAGE_PAD.to_string(), vec![]), ("no placeholder".to_string(), vec![image([1, 1, 1])])] {
        assert!(matches!(f.encode(&rendered, media), Err(Error::Invalid(_))), "{rendered}");
    }
}

#[test]
fn parse_output_uses_the_configured_tool_parser() {
    let text = "ok <tool_call>{\"name\": \"f\", \"arguments\": {\"a\": 1}}</tool_call>";
    let hermes = format_with(HermesToolParser);
    assert_eq!(hermes.tool_parser().name(), "hermes");
    assert_eq!(
        hermes.parse_output(text),
        ParsedOutput {
            content: "ok".into(),
            tool_calls: vec![ToolCall { name: "f".into(), arguments: json!({"a": 1}) }]
        }
    );
    let none = format_with(NoToolParser);
    assert_eq!(none.tool_parser().name(), "none");
    assert_eq!(none.parse_output(text), ParsedOutput { content: text.into(), tool_calls: vec![] });
}

#[test]
fn fixture_chat_round_trips_through_the_format() {
    let f = ChatFormat::new(
        ChatTemplate::from_dir(tiny_dir()).unwrap(),
        Tokenizer::from_dir(tiny_dir()).unwrap(),
        PadPerPatch,
        HermesToolParser,
    );
    let messages = json!([{"role": "user", "content": "hé?"}]);
    let rendered = f.render(&messages, &RenderOptions { add_generation_prompt: true, ..Default::default() }).unwrap();
    let prompt = f.encode(&rendered, vec![]).unwrap();
    assert_eq!(prompt.text, "<|im_start|>user\nhé?<|im_end|>\n<|im_start|>assistant\n");
    assert_eq!(f.tokenizer().decode(&prompt.ids, false).unwrap(), prompt.text);
    assert_eq!(f.tokenizer().decode(&prompt.ids, true).unwrap(), "user\nhé?\nassistant\n");
}
