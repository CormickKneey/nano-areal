use archon_bench::corpus::{Corpus, synth_png};
use sha2::{Digest, Sha256};

fn decode(png_bytes: &[u8]) -> (png::OutputInfo, Vec<u8>) {
    let mut reader = png::Decoder::new(std::io::Cursor::new(png_bytes)).read_info().expect("png header");
    let mut px = vec![0; reader.output_buffer_size().expect("buffer size")];
    let info = reader.next_frame(&mut px).expect("png frame");
    px.truncate(info.buffer_size());
    (info, px)
}

#[test]
fn corpus_is_a_pure_function_of_its_arguments() {
    let a = Corpus::generate(3, 320, 200, 7);
    let b = Corpus::generate(3, 320, 200, 7);
    assert_eq!(a.pngs, b.pngs);
    assert_eq!(a.sha256, b.sha256);
    assert_eq!((a.width, a.height), (320, 200));
}

#[test]
fn corpus_images_are_distinct_across_index_and_seed() {
    let a = Corpus::generate(3, 320, 200, 7);
    assert_ne!(a.pngs[0], a.pngs[1]);
    assert_ne!(a.pngs[1], a.pngs[2]);
    assert_ne!(a.sha256, Corpus::generate(3, 320, 200, 8).sha256);
}

#[test]
fn corpus_prefixes_agree_across_sizes() {
    let small = Corpus::generate(2, 96, 64, 3);
    let large = Corpus::generate(5, 96, 64, 3);
    assert_eq!(small.pngs[..], large.pngs[..2]);
}

#[test]
fn corpus_digest_is_sha256_of_the_concatenated_pngs() {
    for n in [0, 1, 4] {
        let c = Corpus::generate(n, 64, 48, 11);
        assert_eq!(c.pngs.len(), n);
        let mut h = Sha256::new();
        c.pngs.iter().for_each(|p| h.update(p));
        assert_eq!(c.sha256, format!("{:x}", h.finalize()), "n={n}");
    }
}

#[test]
fn synth_png_is_an_rgb8_png_of_the_requested_size() {
    for (w, h) in [(320, 200), (64, 48), (17, 301)] {
        let bytes = synth_png(w, h, 5);
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
        let (info, px) = decode(&bytes);
        assert_eq!((info.width, info.height), (w, h));
        assert_eq!((info.color_type, info.bit_depth), (png::ColorType::Rgb, png::BitDepth::Eight));
        assert_eq!(px.len(), (w * h * 3) as usize);
        assert!(px.chunks(3).any(|c| c != &px[..3]), "{w}x{h} image is a flat color");
    }
}

#[test]
fn synth_png_depends_only_on_its_seed() {
    assert_eq!(synth_png(64, 48, 9), synth_png(64, 48, 9));
    assert_ne!(synth_png(64, 48, 9), synth_png(64, 48, 10));
}
