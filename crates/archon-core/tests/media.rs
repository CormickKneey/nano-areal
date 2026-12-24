use archon_core::{Audio, Error, HostTensor, Media, MediaInput, MediaMeta, Modality, ProcessedMedia, RgbImage, Video};

fn image(w: usize, h: usize) -> RgbImage {
    RgbImage::new(w, h, vec![7; w * h * 3]).unwrap()
}

#[test]
fn rgb_image_needs_three_bytes_per_pixel_of_a_non_empty_frame() {
    let img = image(3, 2);
    assert_eq!((img.width, img.height, img.hw(), img.data.len()), (3, 2, (2, 3), 18));
    for (w, h, n) in [(0, 2, 0), (2, 0, 0), (2, 2, 11), (2, 2, 13), (1, 1, 0)] {
        assert!(matches!(RgbImage::new(w, h, vec![0; n]), Err(Error::Invalid(_))), "{w}x{h} {n}");
    }
}

#[test]
fn audio_needs_finite_samples_at_a_positive_rate() {
    let a = Audio::new(vec![0.0; 8000], 16000).unwrap();
    assert_eq!(a.seconds(), 0.5);
    assert_eq!(Audio::new(vec![1.0], 1).unwrap().seconds(), 1.0);
    for (samples, rate) in [
        (vec![], 16000),
        (vec![0.0], 0),
        (vec![0.0, f32::NAN], 16000),
        (vec![f32::INFINITY], 16000),
        (vec![f32::NEG_INFINITY], 8000),
    ] {
        assert!(matches!(Audio::new(samples.clone(), rate), Err(Error::Invalid(_))), "{samples:?} {rate}");
    }
}

#[test]
fn video_needs_equally_sized_frames_at_a_positive_finite_fps() {
    let v = Video::new(vec![image(4, 2), image(4, 2)], 2.0).unwrap();
    assert_eq!((v.frames.len(), v.fps, v.audio.is_none()), (2, 2.0, true));
    let audio = Audio::new(vec![0.25; 4], 4).unwrap();
    assert_eq!(v.with_audio(audio.clone()).audio, Some(audio));
    let cases = [
        (vec![], 1.0),
        (vec![image(4, 2)], 0.0),
        (vec![image(4, 2)], -1.0),
        (vec![image(4, 2)], f64::NAN),
        (vec![image(4, 2)], f64::INFINITY),
        (vec![image(4, 2), image(2, 4)], 1.0),
        (vec![image(4, 2), image(4, 2), image(4, 3)], 1.0),
    ];
    for (frames, fps) in cases {
        let n = frames.len();
        assert!(matches!(Video::new(frames, fps), Err(Error::Invalid(_))), "{n} frames at {fps}");
    }
}

#[test]
fn media_reports_its_modality() {
    let video = Video::new(vec![image(1, 1)], 1.0).unwrap();
    let audio = Audio::new(vec![0.0], 1).unwrap();
    assert_eq!(Media::Image(image(1, 1)).modality(), Modality::Image);
    assert_eq!(Media::Video(video).modality(), Modality::Video);
    assert_eq!(Media::Audio(audio).modality(), Modality::Audio);
}

#[test]
fn processed_media_starts_without_a_soundtrack() {
    let input = MediaInput {
        meta: MediaMeta { modality: Modality::Image, grid: [1, 2, 2] },
        data: HostTensor::new(vec![4, 1], vec![0.0; 4]).unwrap(),
    };
    let p = ProcessedMedia::new(input.clone(), vec![0.5]);
    assert_eq!((p.input, p.times, p.soundtrack), (input, vec![0.5], false));
}
