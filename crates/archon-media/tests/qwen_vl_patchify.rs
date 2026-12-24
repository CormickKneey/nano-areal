use archon_core::{Error, RgbImage};
use archon_media::ImageBackend;
use archon_media::qwen_vl::{Patching, patchify};

const P: Patching = Patching { patch_size: 2, temporal_patch_size: 2, merge_size: 2 };

fn identity() -> archon_media::Normalizer {
    ImageBackend::Pil.normalizer([0.0; 3], [1.0; 3], 1.0)
}

fn coded_value(c: usize, frame: usize, y: usize, x: usize) -> u8 {
    (c * 64 + frame * 32 + y * 8 + x) as u8
}

fn coded_frame(frame: usize) -> RgbImage {
    let data =
        (0..4).flat_map(|y| (0..8).flat_map(move |x| (0..3).map(move |c| coded_value(c, frame, y, x)))).collect();
    RgbImage::new(8, 4, data).unwrap()
}

fn solid(w: usize, h: usize, v: u8) -> RgbImage {
    RgbImage::new(w, h, vec![v; w * h * 3]).unwrap()
}

#[test]
fn patching_factor_and_row_length() {
    assert_eq!((P.factor(), P.row_len()), (4, 24));
    let q = Patching { patch_size: 16, temporal_patch_size: 2, merge_size: 2 };
    assert_eq!((q.factor(), q.row_len()), (32, 1536));
}

#[test]
fn grid_is_temporal_groups_by_patch_rows_by_patch_columns() {
    let frames = [coded_frame(0), coded_frame(1)];
    let (t, grid) = patchify(&[&frames[0], &frames[1]], P, &identity()).unwrap();
    assert_eq!(grid, [1, 2, 4]);
    assert_eq!(t.shape, [8, 24]);
}

#[test]
fn rows_follow_merge_blocks_and_columns_follow_channel_frame_row_pixel() {
    let frames = [coded_frame(0), coded_frame(1)];
    let (t, grid) = patchify(&[&frames[0], &frames[1]], P, &identity()).unwrap();
    let (ps, tp, m) = (P.patch_size, P.temporal_patch_size, P.merge_size);
    let blocks_w = grid[2] / m;
    for row in 0..t.shape[0] {
        let (block, within) = (row / (m * m), row % (m * m));
        let (bh, bw, mh, mw) = (block / blocks_w, block % blocks_w, within / m, within % m);
        for col in 0..t.shape[1] {
            let (c, rest) = (col / (tp * ps * ps), col % (tp * ps * ps));
            let (frame, dy, dx) = (rest / (ps * ps), rest % (ps * ps) / ps, rest % ps);
            let (y, x) = ((bh * m + mh) * ps + dy, (bw * m + mw) * ps + dx);
            let got = t.data[row * t.shape[1] + col];
            assert_eq!(got, coded_value(c, frame, y, x) as f32, "row {row} col {col}");
        }
    }
}

#[test]
fn last_frame_pads_an_incomplete_temporal_group() {
    let frames = [solid(4, 4, 10), solid(4, 4, 20), solid(4, 4, 30)];
    let (t, grid) = patchify(&[&frames[0], &frames[1], &frames[2]], P, &identity()).unwrap();
    assert_eq!(grid, [2, 2, 2]);
    let half = P.patch_size * P.patch_size;
    for (row, chunk) in t.data.chunks_exact(P.row_len()).enumerate() {
        let want: [f32; 2] = if row < 4 { [10.0, 20.0] } else { [30.0, 30.0] };
        for (i, v) in chunk.iter().enumerate() {
            assert_eq!(*v, want[i / half % 2], "row {row} col {i}");
        }
    }
}

#[test]
fn single_image_is_repeated_across_the_temporal_patch() {
    let img = coded_frame(0);
    let (t, grid) = patchify(&[&img], P, &identity()).unwrap();
    let (u, _) = patchify(&[&img, &img], P, &identity()).unwrap();
    assert_eq!(grid, [1, 2, 4]);
    assert_eq!(t, u);
}

#[test]
fn values_pass_through_the_normalizer() {
    let norm = ImageBackend::Torchvision.normalizer([0.5; 3], [0.5; 3], 1.0 / 255.0);
    let img = RgbImage::new(4, 4, [0u8, 255, 51].repeat(16)).unwrap();
    let (t, _) = patchify(&[&img], P, &norm).unwrap();
    let per_channel = P.temporal_patch_size * P.patch_size * P.patch_size;
    for row in t.data.chunks_exact(P.row_len()) {
        for (c, want) in [norm.apply(0, 0), norm.apply(1, 255), norm.apply(2, 51)].into_iter().enumerate() {
            assert!(row[c * per_channel..(c + 1) * per_channel].iter().all(|v| *v == want), "channel {c}");
        }
    }
    assert_eq!((norm.apply(0, 0), norm.apply(1, 255)), (-1.0, 1.0));
}

#[test]
fn normalizer_backends_agree_with_the_affine_formula() {
    let (mean, std, rescale) = ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711], 1.0 / 255.0);
    for backend in [ImageBackend::Torchvision, ImageBackend::Pil] {
        let norm = backend.normalizer(mean, std, rescale);
        for c in 0..3 {
            for v in 0..=255u8 {
                let want = (v as f64 * rescale - mean[c]) / std[c];
                let got = norm.apply(c, v) as f64;
                assert!((got - want).abs() <= 1e-5, "{backend:?} c{c} v{v}: {got} vs {want}");
            }
        }
    }
}

#[test]
fn image_backends_select_their_resampler() {
    assert_eq!(ImageBackend::Torchvision.resampler(), archon_media::Resampler::Torchvision);
    assert_eq!(ImageBackend::Pil.resampler(), archon_media::Resampler::Pillow);
}

#[test]
fn patchify_without_frames_is_invalid() {
    assert!(matches!(patchify(&[], P, &identity()), Err(Error::Invalid(_))));
}

#[test]
fn frames_not_aligned_to_the_factor_are_invalid() {
    for (w, h) in [(6, 4), (4, 6), (2, 2), (5, 8)] {
        let img = solid(w, h, 0);
        assert!(matches!(patchify(&[&img], P, &identity()), Err(Error::Invalid(_))), "{w}x{h}");
    }
}

#[test]
fn frames_of_different_sizes_are_invalid() {
    let (a, b) = (solid(4, 4, 0), solid(8, 4, 0));
    assert!(matches!(patchify(&[&a, &b], P, &identity()), Err(Error::Invalid(_))));
}
