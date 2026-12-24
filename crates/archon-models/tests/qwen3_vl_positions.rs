use archon_core::{Error, MediaMeta, MediaSpan, Modality};
use archon_models::qwen3_vl::Config;
use archon_models::qwen3_vl::positions::{
    block_order, inv_freq, layout, mrope_angles, pos_embed_taps, vision_rope_angles,
};

const IMAGE: u32 = 500;
const VIDEO: u32 = 501;

fn tiny() -> Config {
    let json =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/tiny-qwen3-vl/config.json"))
            .unwrap();
    Config::parse(&json).unwrap()
}

fn image(grid: [usize; 3]) -> MediaMeta {
    MediaMeta { modality: Modality::Image, grid }
}

fn video(grid: [usize; 3]) -> MediaMeta {
    MediaMeta { modality: Modality::Video, grid }
}

fn span(start: usize, len: usize, media: usize, offset: usize) -> MediaSpan {
    MediaSpan { start, len, media, offset }
}

fn text(range: std::ops::Range<i32>) -> Vec<[i32; 3]> {
    range.map(|p| [p; 3]).collect()
}

#[test]
fn block_order_walks_merge_blocks_in_raster_order() {
    assert_eq!(
        block_order(4, 6, 2),
        [
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1),
            (0, 2),
            (0, 3),
            (1, 2),
            (1, 3),
            (0, 4),
            (0, 5),
            (1, 4),
            (1, 5),
            (2, 0),
            (2, 1),
            (3, 0),
            (3, 1),
            (2, 2),
            (2, 3),
            (3, 2),
            (3, 3),
            (2, 4),
            (2, 5),
            (3, 4),
            (3, 5),
        ]
    );
}

#[test]
fn block_order_boundaries() {
    assert_eq!(block_order(2, 3, 1), [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]);
    assert_eq!(block_order(2, 2, 2), [(0, 0), (0, 1), (1, 0), (1, 1)]);
    assert!(block_order(0, 4, 2).is_empty());
    let mut all = block_order(6, 8, 2);
    all.sort_unstable();
    assert_eq!(all, (0..6).flat_map(|r| (0..8).map(move |c| (r, c))).collect::<Vec<_>>());
}

#[test]
fn pos_embed_taps_hit_corner_embeddings() {
    let (idx, w) = pos_embed_taps([1, 4, 6], 8, 2);
    assert_eq!((idx.len(), w.len()), (4 * 24, 4 * 24));
    assert_eq!((idx[0], w[0]), (0, 1.0));
    let last = idx.len() - 4;
    let (i, wt) = (&idx[last..], &w[last..]);
    let best = wt.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    assert_eq!((i[best], wt[best]), (63, 1.0));
}

#[test]
fn pos_embed_taps_of_a_two_by_two_grid_are_the_table_corners() {
    let (idx, w) = pos_embed_taps([1, 2, 2], 8, 2);
    let picked: Vec<u32> =
        idx.chunks(4).zip(w.chunks(4)).map(|(i, w)| i[w.iter().position(|&x| x == 1.0).unwrap()]).collect();
    assert_eq!(picked, [0, 7, 56, 63]);
}

#[test]
fn pos_embed_taps_of_a_table_sized_grid_are_the_identity() {
    let side = 8;
    let (idx, w) = pos_embed_taps([1, side, side], side, 2);
    for (k, (r, c)) in block_order(side, side, 2).into_iter().enumerate() {
        let (i, wt) = (&idx[k * 4..k * 4 + 4], &w[k * 4..k * 4 + 4]);
        let mass: f32 = i.iter().zip(wt).filter(|(i, _)| **i as usize == r * side + c).map(|(_, w)| w).sum();
        assert_eq!(mass, 1.0, "patch ({r}, {c})");
    }
}

#[test]
fn pos_embed_taps_are_bilinear_weights_repeated_per_frame() {
    let (one, w_one) = pos_embed_taps([1, 6, 10], 8, 2);
    let (three, w_three) = pos_embed_taps([3, 6, 10], 8, 2);
    assert_eq!(three, one.repeat(3));
    assert_eq!(w_three, w_one.repeat(3));
    for (i, w) in one.chunks(4).zip(w_one.chunks(4)) {
        assert!(i.iter().all(|&i| i < 64));
        assert!(w.iter().all(|&w| (0.0..=1.0).contains(&w)));
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-6, "{w:?}");
    }
}

#[test]
fn inv_freq_is_the_rope_frequency_ladder() {
    for (dim, theta) in [(2, 10_000.0), (16, 10_000.0), (32, 5e6), (128, 1e6)] {
        let f = inv_freq(dim, theta);
        assert_eq!(f.len(), dim / 2);
        assert_eq!(f[0], 1.0);
        for (j, &x) in f.iter().enumerate() {
            let want = 1.0 / theta.powf((2 * j) as f64 / dim as f64);
            assert!(((x as f64) - want).abs() <= want * 1e-6, "dim {dim} j {j}: {x} vs {want}");
        }
        assert!(f.windows(2).all(|p| p[1] < p[0]));
    }
    assert!(inv_freq(0, 1e4).is_empty());
}

#[test]
fn vision_rope_angles_rotate_rows_then_columns_in_block_order() {
    let f = inv_freq(4, 10_000.0);
    let angles = vision_rope_angles([2, 2, 4], 2, 8, 10_000.0);
    let frame: Vec<f32> = block_order(2, 4, 2)
        .into_iter()
        .flat_map(|(r, c)| [r as f32 * f[0], r as f32 * f[1], c as f32 * f[0], c as f32 * f[1]])
        .collect();
    assert_eq!(angles, frame.repeat(2));
    assert_eq!(&angles[..16], &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, f[1], 1.0, f[1], 0.0, 0.0, 1.0, f[1], 1.0, f[1]]);
}

#[test]
fn mrope_sections_interleave_axes() {
    let f = vec![1.0; 16];
    let a = mrope_angles(&[[1, 2, 3]], &f, [6, 5, 5]);
    let axes: Vec<i32> = a.iter().map(|&x| x as i32).collect();
    assert_eq!(axes, [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1]);
}

#[test]
fn mrope_sections_hand_leftover_dims_to_the_temporal_axis() {
    let f = vec![1.0; 64];
    let a = mrope_angles(&[[1, 2, 3]], &f, [24, 20, 20]);
    let axes: Vec<i32> = a.iter().map(|&x| x as i32).collect();
    let want: Vec<i32> = (0..64)
        .map(|j| match j % 3 {
            1 if j < 60 => 2,
            2 if j < 60 => 3,
            _ => 1,
        })
        .collect();
    assert_eq!(axes, want);
    let f: Vec<f32> = (1..=4).map(|x| x as f32).collect();
    assert_eq!(
        mrope_angles(&[[1, 10, 100], [2, 20, 200]], &f, [2, 1, 1]),
        [1.0, 20.0, 300.0, 4.0, 2.0, 40.0, 600.0, 8.0]
    );
    assert!(mrope_angles(&[], &f, [2, 1, 1]).is_empty());
}

#[test]
fn text_positions_are_sequential() {
    let l = layout(&tiny(), &[5, 6, 7, 8], &[]).unwrap();
    assert_eq!(l.positions, text(0..4));
    assert!(l.spans.is_empty());
    assert_eq!(l.next_position, 4);
    let empty = layout(&tiny(), &[], &[]).unwrap();
    assert!(empty.positions.is_empty() && empty.spans.is_empty());
    assert_eq!(empty.next_position, 0);
}

#[test]
fn image_runs_take_three_axis_positions_and_advance_by_the_longest_side() {
    let mut tokens = vec![1, 2];
    tokens.extend([IMAGE; 6]);
    tokens.push(3);
    let l = layout(&tiny(), &tokens, &[image([1, 4, 6])]).unwrap();
    let mut want = text(0..2);
    want.extend([[2, 2, 2], [2, 2, 3], [2, 2, 4], [2, 3, 2], [2, 3, 3], [2, 3, 4]]);
    want.push([5, 5, 5]);
    assert_eq!(l.positions, want);
    assert_eq!(l.spans, [span(2, 6, 0, 0)]);
    assert_eq!(l.next_position, 6);
}

#[test]
fn image_run_at_the_end_sets_next_position_from_the_largest_axis() {
    let l = layout(&tiny(), &[IMAGE; 2], &[image([1, 4, 2])]).unwrap();
    assert_eq!(l.positions, [[0, 0, 0], [0, 1, 0]]);
    assert_eq!(l.next_position, 2);
}

#[test]
fn video_frames_are_separate_runs_with_per_frame_offsets() {
    let l = layout(&tiny(), &[7, VIDEO, 8, VIDEO, 9], &[video([2, 2, 2])]).unwrap();
    assert_eq!(l.positions, [[0; 3], [1; 3], [2; 3], [3; 3], [4; 3]]);
    assert_eq!(l.spans, [span(1, 1, 0, 0), span(3, 1, 0, 1)]);
    assert_eq!(l.next_position, 5);
    let mut tokens = vec![9];
    tokens.extend([VIDEO; 4]);
    tokens.push(9);
    tokens.extend([VIDEO; 4]);
    let l = layout(&tiny(), &tokens, &[video([2, 4, 4])]).unwrap();
    assert_eq!(
        l.positions,
        [[0; 3], [1, 1, 1], [1, 1, 2], [1, 2, 1], [1, 2, 2], [3; 3], [4, 4, 4], [4, 4, 5], [4, 5, 4], [4, 5, 5]]
    );
    assert_eq!(l.spans, [span(1, 4, 0, 0), span(6, 4, 0, 4)]);
    assert_eq!(l.next_position, 6);
}

#[test]
fn images_and_videos_are_matched_independently_by_modality() {
    let media = [video([2, 2, 2]), image([1, 2, 2]), image([1, 2, 4])];
    let tokens = [IMAGE, 1, VIDEO, 2, VIDEO, IMAGE, IMAGE];
    let l = layout(&tiny(), &tokens, &media).unwrap();
    assert_eq!(l.spans, [span(0, 1, 1, 0), span(2, 1, 0, 0), span(4, 1, 0, 1), span(5, 2, 2, 0)]);
    assert_eq!(l.positions, [[0; 3], [1; 3], [2; 3], [3; 3], [4; 3], [5, 5, 5], [5, 5, 6]]);
    assert_eq!(l.next_position, 7);
}

#[test]
fn mismatched_placeholders_and_media_are_invalid() {
    let cfg = tiny();
    let cases: Vec<(&str, Vec<u32>, Vec<MediaMeta>)> = vec![
        ("run too short", vec![IMAGE; 5], vec![image([1, 4, 6])]),
        ("run too long", vec![IMAGE; 7], vec![image([1, 4, 6])]),
        ("image without media", vec![1, IMAGE], vec![]),
        ("video without media", vec![VIDEO], vec![]),
        ("image placeholder for a video", vec![IMAGE], vec![video([1, 2, 2])]),
        ("extra image", vec![IMAGE], vec![image([1, 2, 2]), image([1, 2, 2])]),
        ("extra media without placeholders", vec![1, 2], vec![image([1, 2, 2])]),
        ("missing video frame", vec![VIDEO], vec![video([2, 2, 2])]),
        ("adjacent video frames", vec![VIDEO, VIDEO], vec![video([2, 2, 2])]),
        ("zero frames", vec![], vec![video([0, 2, 2])]),
        ("odd height", vec![IMAGE], vec![image([1, 3, 2])]),
        ("odd width", vec![IMAGE], vec![image([1, 2, 5])]),
        ("zero height", vec![], vec![image([1, 0, 2])]),
        ("zero width", vec![], vec![image([1, 2, 0])]),
    ];
    for (name, tokens, media) in cases {
        let err = layout(&cfg, &tokens, &media).unwrap_err();
        assert!(matches!(err, Error::Invalid(_)), "{name}: {err:?}");
    }
}

#[test]
fn non_visual_media_are_unsupported() {
    for modality in [Modality::Audio, Modality::Text] {
        let err = layout(&tiny(), &[1], &[MediaMeta { modality, grid: [3, 1, 1] }]).unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "{modality:?}: {err:?}");
    }
}
