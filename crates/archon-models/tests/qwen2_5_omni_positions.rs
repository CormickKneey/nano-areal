use archon_core::{Error, MediaMeta, MediaSpan, Modality};
use archon_models::qwen2_5_omni::Config;
use archon_models::qwen2_5_omni::positions::{chunk_bounds, interleave_chunks, layout, mrope_angles, window_index};

const IMAGE: u32 = 500;
const VIDEO: u32 = 501;
const AUDIO: u32 = 502;
const VISION_BOS: u32 = 498;
const VISION_EOS: u32 = 499;
const AUDIO_BOS: u32 = 503;
const AUDIO_EOS: u32 = 504;

fn tiny() -> Config {
    let json =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/tiny-qwen2.5-omni/config.json"))
            .unwrap();
    Config::parse(&json).unwrap()
}

fn meta(modality: Modality, grid: [usize; 3]) -> MediaMeta {
    MediaMeta { modality, grid }
}

fn span(start: usize, len: usize, media: usize, offset: usize) -> MediaSpan {
    MediaSpan { start, len, media, offset }
}

fn tokens(parts: &[(u32, usize)]) -> Vec<u32> {
    parts.iter().flat_map(|&(t, n)| std::iter::repeat_n(t, n)).collect()
}

#[test]
fn mrope_sections_are_contiguous_axis_blocks() {
    let a = mrope_angles(&[[1, 2, 3]], &[1.0; 6], [1, 2, 3]);
    assert_eq!(a, [1.0, 2.0, 2.0, 3.0, 3.0, 3.0]);
    let f = [1.0, 2.0, 4.0, 8.0, 16.0];
    assert_eq!(
        mrope_angles(&[[1, 10, 100], [2, 20, 200]], &f, [2, 1, 1]),
        [1.0, 2.0, 40.0, 800.0, 1600.0, 2.0, 4.0, 80.0, 1600.0, 3200.0]
    );
    assert!(mrope_angles(&[], &f, [2, 1, 1]).is_empty());
}

#[test]
fn window_index_clips_windows_and_skips_empty_ones() {
    let (idx, sizes) = window_index([1, 6, 6], 2, 2);
    assert_eq!(idx, [0, 1, 3, 4, 2, 5, 6, 7, 8]);
    assert_eq!(sizes, [4, 2, 2, 1]);
    let (idx, sizes) = window_index([2, 4, 4], 2, 2);
    assert_eq!(idx, [0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(sizes, [4, 4]);
    let (idx, sizes) = window_index([1, 8, 8], 2, 2);
    assert_eq!(idx, [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15]);
    assert_eq!(sizes, [4, 4, 4, 4]);
}

#[test]
fn window_index_is_a_permutation_partitioned_into_bounded_windows() {
    for (grid, merge, vmws) in [([1, 10, 14], 2, 2), ([3, 6, 4], 2, 3), ([1, 4, 4], 1, 4), ([2, 2, 2], 2, 4)] {
        let (idx, sizes) = window_index(grid, merge, vmws);
        let n = grid[0] * (grid[1] / merge) * (grid[2] / merge);
        let mut sorted = idx.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..n).collect::<Vec<_>>(), "{grid:?}");
        assert_eq!(sizes.iter().sum::<usize>(), n);
        assert!(sizes.iter().all(|&s| s > 0 && s <= vmws * vmws), "{grid:?} {sizes:?}");
    }
}

#[test]
fn chunk_bounds_split_at_multiples_of_the_chunk() {
    assert_eq!(chunk_bounds(&[0, 0, 25, 50, 50, 75, 100], 50), [(0, 3), (3, 6), (6, 7)]);
    assert_eq!(chunk_bounds(&[0, 1, 2], 50), [(0, 3)]);
    assert_eq!(chunk_bounds(&[0, 120, 121], 50), [(0, 1), (1, 2), (2, 3)]);
    assert_eq!(chunk_bounds(&[0, 1, 2], 1), [(0, 1), (1, 2), (2, 3)]);
    assert_eq!(chunk_bounds(&[49, 50], 50), [(0, 1), (1, 2)]);
    assert_eq!(chunk_bounds(&[], 50), [(0, 0)]);
}

#[test]
fn interleave_chunks_cut_video_and_audio_on_the_same_time_grid() {
    let cfg = tiny();
    let v = meta(Modality::Video, [3, 2, 2]);
    let a = meta(Modality::Audio, [21, 1, 1]);
    assert_eq!(interleave_chunks(&cfg, &v, &a), [vec![(0, 2), (2, 3)], vec![(0, 5)]]);
    let v = meta(Modality::Video, [2, 4, 2]);
    let a = meta(Modality::Audio, [400, 1, 1]);
    assert_eq!(interleave_chunks(&cfg, &v, &a), [vec![(0, 4)], vec![(0, 50), (50, 100)]]);
}

#[test]
fn text_positions_are_sequential() {
    let l = layout(&tiny(), &[1, 2, 3], &[]).unwrap();
    assert_eq!(l.positions, [[0; 3], [1; 3], [2; 3]]);
    assert!(l.spans.is_empty());
    assert_eq!(l.next_position, 3);
    let empty = layout(&tiny(), &[], &[]).unwrap();
    assert!(empty.positions.is_empty());
    assert_eq!(empty.next_position, 0);
}

#[test]
fn image_runs_start_after_the_last_position() {
    let l = layout(&tiny(), &tokens(&[(1, 1), (IMAGE, 4), (2, 1)]), &[meta(Modality::Image, [1, 4, 4])]).unwrap();
    assert_eq!(l.positions, [[0; 3], [1, 1, 1], [1, 1, 2], [1, 2, 1], [1, 2, 2], [3; 3]]);
    assert_eq!(l.spans, [span(1, 4, 0, 0)]);
    assert_eq!(l.next_position, 4);
}

#[test]
fn video_frames_advance_by_seconds_times_positions_per_second() {
    let l = layout(&tiny(), &[VIDEO, VIDEO], &[meta(Modality::Video, [2, 2, 2])]).unwrap();
    assert_eq!(l.positions, [[0, 0, 0], [25, 0, 0]]);
    assert_eq!(l.spans, [span(0, 2, 0, 0)]);
    assert_eq!(l.next_position, 26);
    let wrapped = tokens(&[(VISION_BOS, 1), (VIDEO, 2), (VISION_EOS, 1)]);
    let l = layout(&tiny(), &wrapped, &[meta(Modality::Video, [2, 2, 2])]).unwrap();
    assert_eq!(l.positions, [[0; 3], [1, 1, 1], [26, 1, 1], [27; 3]]);
    assert_eq!(l.next_position, 28);
}

#[test]
fn audio_runs_advance_all_axes_together() {
    let l = layout(&tiny(), &tokens(&[(1, 1), (AUDIO, 5), (2, 1)]), &[meta(Modality::Audio, [21, 1, 1])]).unwrap();
    assert_eq!(l.positions, [[0; 3], [1; 3], [2; 3], [3; 3], [4; 3], [5; 3], [6; 3]]);
    assert_eq!(l.spans, [span(1, 5, 0, 0)]);
    assert_eq!(l.next_position, 7);
}

#[test]
fn video_with_soundtrack_interleaves_time_aligned_chunks() {
    let toks =
        tokens(&[(VISION_BOS, 1), (AUDIO_BOS, 1), (VIDEO, 2), (AUDIO, 5), (VIDEO, 1), (AUDIO_EOS, 1), (VISION_EOS, 1)]);
    let media = [meta(Modality::Video, [3, 2, 2]), meta(Modality::Audio, [21, 1, 1])];
    let l = layout(&tiny(), &toks, &media).unwrap();
    assert_eq!(
        l.positions,
        [[0; 3], [0; 3], [1, 1, 1], [26, 1, 1], [1; 3], [2; 3], [3; 3], [4; 3], [5; 3], [51, 1, 1], [52; 3], [52; 3]]
    );
    assert_eq!(l.spans, [span(2, 2, 0, 0), span(4, 5, 1, 0), span(9, 1, 0, 2)]);
    assert_eq!(l.next_position, 53);
}

#[test]
fn media_items_are_consumed_in_prompt_order() {
    let toks = tokens(&[(AUDIO, 1), (9, 1), (IMAGE, 1)]);
    let media = [meta(Modality::Audio, [3, 1, 1]), meta(Modality::Image, [1, 2, 2])];
    let l = layout(&tiny(), &toks, &media).unwrap();
    assert_eq!(l.spans, [span(0, 1, 0, 0), span(2, 1, 1, 0)]);
    assert_eq!(l.positions, [[0; 3], [1; 3], [2; 3]]);
    let swapped = [media[1], media[0]];
    assert!(matches!(layout(&tiny(), &toks, &swapped), Err(Error::Invalid(_))));
}

#[test]
fn malformed_media_and_placeholders_are_invalid() {
    let cfg = tiny();
    let img = meta(Modality::Image, [1, 2, 2]);
    let interleave_open = tokens(&[(VISION_BOS, 1), (AUDIO_BOS, 1), (VIDEO, 2), (AUDIO, 5), (VIDEO, 1)]);
    let interleave_half_closed = tokens(&[(VISION_BOS, 1), (AUDIO_BOS, 1), (VIDEO, 2), (AUDIO, 5), (VIDEO, 1), (2, 1)]);
    let interleave_short = tokens(&[(VISION_BOS, 1), (AUDIO_BOS, 1), (VIDEO, 2), (AUDIO, 4), (2, 2)]);
    let av = vec![meta(Modality::Video, [3, 2, 2]), meta(Modality::Audio, [21, 1, 1])];
    let cases: Vec<(&str, Vec<u32>, Vec<MediaMeta>)> = vec![
        ("audio too short", vec![], vec![meta(Modality::Audio, [2, 1, 1])]),
        ("audio with height", vec![], vec![meta(Modality::Audio, [21, 2, 1])]),
        ("audio with width", vec![], vec![meta(Modality::Audio, [21, 1, 2])]),
        ("text media", vec![], vec![meta(Modality::Text, [1, 1, 1])]),
        ("odd image grid", vec![IMAGE], vec![meta(Modality::Image, [1, 3, 2])]),
        ("zero frames", vec![], vec![meta(Modality::Video, [0, 2, 2])]),
        ("zero width", vec![], vec![meta(Modality::Image, [1, 2, 0])]),
        ("modality mismatch", vec![AUDIO], vec![img]),
        ("run too long", vec![IMAGE, IMAGE], vec![img]),
        ("run too short", vec![AUDIO; 4], vec![meta(Modality::Audio, [21, 1, 1])]),
        ("placeholder without media", vec![IMAGE], vec![]),
        ("media without placeholder", vec![1], vec![img]),
        ("interleave without media", interleave_open.clone(), vec![]),
        ("interleave media order", interleave_open.clone(), vec![av[1], av[0]]),
        ("interleave not closed", interleave_open, av.clone()),
        ("interleave closed by one token", interleave_half_closed, av.clone()),
        ("interleave chunk too short", interleave_short, av),
    ];
    for (name, toks, media) in cases {
        let err = layout(&cfg, &toks, &media).unwrap_err();
        assert!(matches!(err, Error::Invalid(_)), "{name}: {err:?}");
    }
}
