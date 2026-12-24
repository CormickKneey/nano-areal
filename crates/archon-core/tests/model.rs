use archon_core::{
    Adapter, AttentionStore, DType, Error, KvStore, LogitsRows, MediaEmbedding, MediaMeta, MediaSpan, Modality, Model,
    ModelSpec, SeqChunk, SeqId, SequenceLayout, SpecialTokens, Tensor, forward_step,
};
use archon_reference::Reference;

type T = Tensor<Reference>;

fn span(start: usize, len: usize, media: usize, offset: usize) -> MediaSpan {
    MediaSpan { start, len, media, offset }
}

#[test]
fn text_layout_assigns_consecutive_equal_mrope_positions() {
    let l = SequenceLayout::text(5, 3);
    assert_eq!(l.positions, [[5; 3], [6; 3], [7; 3]]);
    assert_eq!((l.len(), l.is_empty(), l.next_position, l.spans.len()), (3, false, 8, 0));
    let e = SequenceLayout::text(4, 0);
    assert_eq!((e.len(), e.is_empty(), e.next_position), (0, true, 4));
    assert_eq!(SequenceLayout::default(), SequenceLayout::text(0, 0));
}

#[test]
fn push_text_continues_from_the_next_position() {
    let mut l = SequenceLayout { positions: vec![[0; 3], [1, 2, 3]], spans: vec![span(1, 1, 0, 0)], next_position: 10 };
    l.push_text(2);
    assert_eq!(l.positions[2..], [[10; 3], [11; 3]]);
    assert_eq!((l.next_position, l.len(), l.spans.len()), (12, 4, 1));
    l.push_text(0);
    assert_eq!((l.next_position, l.len()), (12, 4));
}

#[test]
fn slice_rebases_and_clips_media_spans_and_keeps_the_next_position() {
    let mut layout = SequenceLayout::text(0, 2);
    layout.positions.extend([[2, 2, 2], [2, 2, 3], [2, 3, 2], [2, 3, 3]]);
    layout.next_position = 4;
    layout.push_text(1);
    layout.positions.extend([[5; 3], [5; 3]]);
    layout.next_position = 6;
    layout.spans = vec![span(2, 4, 0, 0), span(7, 2, 1, 0)];
    let cases = [
        (0, 9, vec![span(2, 4, 0, 0), span(7, 2, 1, 0)]),
        (3, 5, vec![span(0, 2, 0, 1)]),
        (4, 8, vec![span(0, 2, 0, 2), span(3, 1, 1, 0)]),
        (6, 7, vec![]),
        (8, 9, vec![span(0, 1, 1, 1)]),
        (5, 5, vec![]),
        (9, 9, vec![]),
    ];
    for (start, end, spans) in cases {
        let s = layout.slice(start, end).unwrap();
        assert_eq!(s.positions, layout.positions[start..end], "{start}..{end}");
        assert_eq!(s.spans, spans, "{start}..{end}");
        assert_eq!(s.next_position, 6);
    }
}

#[test]
fn slice_rejects_ranges_outside_the_layout_as_invalid() {
    let l = SequenceLayout::text(0, 3);
    for (start, end) in [(2, 1), (0, 4), (4, 4)] {
        assert!(matches!(l.slice(start, end), Err(Error::Invalid(_))), "{start}..{end}");
    }
}

#[test]
fn layout_and_media_meta_serialize_with_lowercase_modalities() {
    let meta = MediaMeta { modality: Modality::Video, grid: [2, 4, 6] };
    let json = serde_json::to_value(meta).unwrap();
    assert_eq!(json, serde_json::json!({"modality": "video", "grid": [2, 4, 6]}));
    assert_eq!(serde_json::from_value::<MediaMeta>(json).unwrap(), meta);
    let layout = SequenceLayout { positions: vec![[1, 2, 3]], spans: vec![span(0, 1, 0, 3)], next_position: 4 };
    let back: SequenceLayout = serde_json::from_str(&serde_json::to_string(&layout).unwrap()).unwrap();
    assert_eq!(back, layout);
    assert!(serde_json::from_str::<Modality>("\"Image\"").is_err());
}

#[test]
fn placeholder_is_the_token_of_each_media_modality() {
    let special = SpecialTokens { image: Some(1), video: Some(2), audio: None, ..SpecialTokens::default() };
    assert_eq!(special.placeholder(Modality::Image), Some(1));
    assert_eq!(special.placeholder(Modality::Video), Some(2));
    assert_eq!(special.placeholder(Modality::Audio), None);
    assert_eq!(special.placeholder(Modality::Text), None);
    let all = SpecialTokens { audio: Some(3), ..special.clone() };
    assert_eq!(all.placeholder(Modality::Audio), Some(3));
}

#[test]
fn media_embedding_counts_its_rows_as_tokens() {
    let e = MediaEmbedding::<Reference> { embeds: T::zeros(&[7, 4], DType::F32).unwrap(), extra: vec![] };
    assert_eq!(e.n_tokens(), 7);
}

#[derive(Default)]
struct Store {
    events: Vec<String>,
    lens: Vec<usize>,
    fail_commit: bool,
}

impl AttentionStore<Reference> for Store {
    fn query_lens(&self) -> &[usize] {
        &self.lens
    }
    fn attend(&mut self, layer: usize, q: &T, _k: &T, _v: &T, _scale: f32) -> archon_core::Result<T> {
        self.events.push(format!("attend {layer}"));
        Ok(q.clone())
    }
}

impl KvStore<Reference> for Store {
    fn num_layers(&self) -> usize {
        1
    }
    fn add_seq(&mut self) -> SeqId {
        SeqId(0)
    }
    fn remove_seq(&mut self, _seq: SeqId) -> archon_core::Result<()> {
        Ok(())
    }
    fn seq_len(&self, _seq: SeqId) -> archon_core::Result<usize> {
        Ok(0)
    }
    fn truncate(&mut self, _seq: SeqId, _len: usize) -> archon_core::Result<()> {
        Ok(())
    }
    fn begin(&mut self, batch: &[(SeqId, usize)]) -> archon_core::Result<()> {
        self.events.push(format!("begin {batch:?}"));
        if batch.iter().any(|&(_, n)| n == 0) {
            return Err(Error::invalid("empty chunk"));
        }
        self.lens = batch.iter().map(|&(_, n)| n).collect();
        Ok(())
    }
    fn commit(&mut self) -> archon_core::Result<()> {
        self.events.push("commit".into());
        if self.fail_commit { Err(Error::capacity("full")) } else { Ok(()) }
    }
    fn abort(&mut self) {
        self.events.push("abort".into());
    }
}

struct Echo {
    spec: ModelSpec,
}

impl Echo {
    fn new() -> Self {
        let spec = ModelSpec {
            model_type: "echo".into(),
            vocab_size: 8,
            hidden_size: 1,
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 1,
            dtype: DType::F32,
            modalities: vec![Modality::Text],
            special: SpecialTokens::default(),
        };
        Self { spec }
    }
}

impl Model<Reference> for Echo {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    fn media_tokens(&self, _meta: &MediaMeta) -> archon_core::Result<usize> {
        Err(Error::unsupported("text only"))
    }
    fn layout(&self, tokens: &[u32], _media: &[MediaMeta]) -> archon_core::Result<SequenceLayout> {
        Ok(SequenceLayout::text(0, tokens.len()))
    }
    fn encode_media(
        &self,
        _inputs: &[&archon_core::MediaInput],
    ) -> archon_core::Result<Vec<MediaEmbedding<Reference>>> {
        Err(Error::unsupported("text only"))
    }
    fn forward(
        &self,
        chunks: &[SeqChunk<'_, Reference>],
        attn: &mut dyn AttentionStore<Reference>,
    ) -> archon_core::Result<Vec<Option<T>>> {
        if chunks.iter().any(|c| c.tokens.contains(&7)) {
            return Err(Error::invalid("token 7"));
        }
        let tokens: Vec<f32> = chunks.iter().flat_map(|c| c.tokens.iter().map(|&t| t as f32)).collect();
        let x = T::from_f32(&tokens, &[tokens.len(), 1, 1])?;
        let y = attn.attend(0, &x, &x, &x, 1.0)?;
        assert_eq!(attn.query_lens().iter().sum::<usize>(), tokens.len());
        let mut start = 0;
        let mut out = Vec::new();
        for c in chunks {
            let n = c.tokens.len();
            out.push(match c.logits {
                LogitsRows::None => None,
                LogitsRows::All => Some(y.slice(0, start, start + n)?.reshape(&[n, 1])?),
                LogitsRows::Last => Some(y.slice(0, start + n - 1, start + n)?.reshape(&[1, 1])?),
            });
            start += n;
        }
        Ok(out)
    }
}

struct NoDelta;

impl Adapter<Reference> for NoDelta {
    fn num_sites(&self) -> usize {
        0
    }
    fn delta(&self, _site: usize, _x: &T) -> archon_core::Result<Option<T>> {
        Ok(None)
    }
}

fn chunks<'a>(
    tokens: &'a [&'a [u32]],
    layouts: &'a [SequenceLayout],
    logits: &[LogitsRows],
) -> Vec<SeqChunk<'a, Reference>> {
    tokens
        .iter()
        .zip(layouts)
        .zip(logits)
        .map(|((t, layout), &logits)| SeqChunk { tokens: t, layout, media: &[], logits })
        .collect()
}

#[test]
fn forward_step_begins_forwards_and_commits_one_step() {
    let (model, mut store) = (Echo::new(), Store::default());
    let tokens: [&[u32]; 3] = [&[1, 2], &[3], &[4, 5, 6]];
    let layouts: Vec<_> = tokens.iter().map(|t| SequenceLayout::text(0, t.len())).collect();
    let c = chunks(&tokens, &layouts, &[LogitsRows::All, LogitsRows::None, LogitsRows::Last]);
    let seqs = [SeqId(4), SeqId(1), SeqId(9)];
    let out = forward_step::<Reference>(&model, &mut store, &seqs, &c, None).unwrap();
    assert_eq!(out.len(), 3);
    assert_eq!(out[0].as_ref().unwrap().to_vec_f32().unwrap(), [1.0, 2.0]);
    assert!(out[1].is_none());
    assert_eq!(out[2].as_ref().unwrap().to_vec_f32().unwrap(), [6.0]);
    assert_eq!(store.events, ["begin [(SeqId(4), 2), (SeqId(1), 1), (SeqId(9), 3)]", "attend 0", "commit"]);
}

#[test]
fn forward_step_of_no_sequences_is_an_empty_step() {
    let (model, mut store) = (Echo::new(), Store::default());
    assert!(forward_step::<Reference>(&model, &mut store, &[], &[], None).unwrap().is_empty());
    assert_eq!(store.events, ["begin []", "attend 0", "commit"]);
}

#[test]
fn forward_step_rejects_mismatched_sequences_and_chunks_before_beginning() {
    let (model, mut store) = (Echo::new(), Store::default());
    let tokens: [&[u32]; 1] = [&[1]];
    let layouts = [SequenceLayout::text(0, 1)];
    let c = chunks(&tokens, &layouts, &[LogitsRows::Last]);
    for seqs in [&[][..], &[SeqId(0), SeqId(1)]] {
        assert!(matches!(forward_step::<Reference>(&model, &mut store, seqs, &c, None), Err(Error::Invalid(_))));
    }
    assert!(store.events.is_empty());
}

#[test]
fn forward_step_aborts_the_step_when_forward_or_commit_fails() {
    let model = Echo::new();
    let tokens: [&[u32]; 2] = [&[1], &[7]];
    let layouts = [SequenceLayout::text(0, 1), SequenceLayout::text(0, 1)];
    let c = chunks(&tokens, &layouts, &[LogitsRows::Last, LogitsRows::Last]);
    let mut store = Store::default();
    let err = forward_step::<Reference>(&model, &mut store, &[SeqId(0), SeqId(1)], &c, None).unwrap_err();
    assert!(matches!(err, Error::Invalid(m) if m == "token 7"));
    assert_eq!(store.events[1..], ["abort"]);

    let mut store = Store { fail_commit: true, ..Store::default() };
    let err = forward_step::<Reference>(&model, &mut store, &[SeqId(0)], &c[..1], None).unwrap_err();
    assert!(matches!(err, Error::Capacity(_)));
    assert_eq!(store.events[1..], ["attend 0", "commit", "abort"]);
}

#[test]
fn forward_step_propagates_begin_errors_without_forwarding() {
    let (model, mut store) = (Echo::new(), Store::default());
    let tokens: [&[u32]; 1] = [&[]];
    let layouts = [SequenceLayout::text(0, 0)];
    let c = chunks(&tokens, &layouts, &[LogitsRows::None]);
    assert!(matches!(forward_step::<Reference>(&model, &mut store, &[SeqId(0)], &c, None), Err(Error::Invalid(_))));
    assert_eq!(store.events, ["begin [(SeqId(0), 0)]"]);
}

#[test]
fn models_without_adapter_support_reject_an_adapter_as_unsupported() {
    let (model, mut store) = (Echo::new(), Store::default());
    assert!(model.adapter_sites().is_empty());
    assert!(model.layered().is_none());
    let tokens: [&[u32]; 1] = [&[1]];
    let layouts = [SequenceLayout::text(0, 1)];
    let c = chunks(&tokens, &layouts, &[LogitsRows::Last]);
    let err = forward_step::<Reference>(&model, &mut store, &[SeqId(0)], &c, Some(&NoDelta as &dyn Adapter<Reference>))
        .unwrap_err();
    assert!(matches!(err, Error::Unsupported(m) if m.contains("echo")));
    assert_eq!(store.events[1..], ["abort"]);
}
