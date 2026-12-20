//! Scalar fixture exporter for one head of the frozen PFN1 model. Standard library only.
use std::{env, fs, path::Path};

const D: usize = 128;
const HEAD: usize = 32;

fn dot(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len());
    x.iter().zip(y).fold(0.0_f32, |s, (&a, &b)| s + a*b)
}

fn normalized(w: &[f32], id: usize, position: usize) -> Vec<f32> {
    // Each block consists of two gains, down, projection, packed qkv and up.
    let positions = 4*(2*D + 10*D*D) + D;
    let words = positions + 256*D;
    let x: Vec<_> = (0..D).map(|i| w[words+id*D+i] + w[positions+position*D+i]).collect();
    let mean = x.iter().sum::<f32>() / D as f32;
    let z: Vec<_> = x.iter().map(|x| x-mean).collect();
    let sigma = (dot(&z,&z) / D as f32 + 1e-5_f32).sqrt();
    (0..D).map(|i| (z[i]/sigma) * w[i]).collect()
}

fn pairs(dir: &Path, name: &str, a: &[f32], b: &[f32]) {
    let naive = dot(a,b);
    let mut data = Vec::new();
    for (x,y) in a.iter().zip(b) {
        assert!(x.is_finite() && y.is_finite());
        data.extend(x.to_le_bytes());
        data.extend(y.to_le_bytes());
    }
    fs::write(dir.join(format!("{name}.bin")), data).expect("pair file");
    println!("{name} {}", naive.to_bits());
}

fn main() {
    let args: Vec<_> = env::args_os().collect();
    assert_eq!(args.len(), 3, "head CHECKPOINT OUTPUT_DIRECTORY");
    let path = Path::new(&args[1]);
    let dir = Path::new(&args[2]);
    assert_eq!(fs::metadata(path).expect("stat").len(), 3_412_484);
    let raw = fs::read(path).expect("checkpoint");
    assert_eq!(raw.len(), 3_412_484);
    assert_eq!(&raw[..4], b"PFN1");
    let w: Vec<f32> = raw[4..].chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect();
    assert!(w.iter().all(|x| x.abs() <= 64.0));
    let offset = 2*D + 4*D*D;
    let row = |i: usize| &w[offset+i*D..offset+(i+1)*D];
    // BOS + "The little bird flew over the" encodes to [256,84,260,394,419,849,884,265].
    let start = normalized(&w,256,0);
    let last = normalized(&w,265,7);
    let q = |x: &[f32]| (0..HEAD).map(|i| dot(row(i),x)).collect::<Vec<_>>();
    let k: Vec<_> = (0..HEAD).map(|i| dot(row(D+i),&start)).collect();
    pairs(dir,"projection",row(0),&last);
    pairs(dir,"self",&q(&start),&k);
    pairs(dir,"cross",&q(&last),&k);
}
