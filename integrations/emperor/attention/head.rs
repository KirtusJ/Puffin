//! Scalar fixture exporter for the first attention block of the frozen PFN1 model. Standard library only.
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

fn alternatives(dir: &Path, key: &str, a: &[f32], b: &[f32]) {
    let mut products: Vec<_> = a.iter().zip(b).map(|(x,y)| x*y).collect();
    assert_eq!(products.len(), HEAD);
    while products.len()>1 {
        products = products.chunks_exact(2).map(|p| p[0]+p[1]).collect();
    }
    let fused=a.iter().zip(b).fold(0.0_f32, |s, (&x,&y)| x.mul_add(y,s));
    print!("{} {} ", products[0].to_bits(), fused.to_bits());
    pairs(dir,key,a,b);
}

fn main() {
    let args: Vec<_> = env::args_os().collect();
    assert!(args.len()==3 || (args.len()==4 && args[3]=="--row"), "head CHECKPOINT OUTPUT_DIRECTORY [--row]");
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
    if args.len()==4 {
        let ids=[256,84,260,394,419,849,884,265];
        let last=normalized(&w,ids[7],7);
        for head in 0..4 {
            let query: Vec<_> = (0..HEAD).map(|i| dot(row(head*HEAD+i),&last)).collect();
            for (j,&id) in ids.iter().enumerate() {
                let x=normalized(&w,id,j);
                let key: Vec<_> = (0..HEAD).map(|i| dot(row(D+head*HEAD+i),&x)).collect();
                alternatives(dir,&format!("h{head}_{j}"),&query,&key);
            }
        }
        let mut q=[0.0;HEAD];
        let mut a=q;
        let mut b=q;
        q[..4].copy_from_slice(&[16777216.,1.,-16777216.,0.5]);
        a[..3].fill(1.);
        b[3]=1.;
        alternatives(dir,"cancel",&q,&a);
        alternatives(dir,"half",&q,&b);
        return;
    }
    let start = normalized(&w,256,0);
    let last = normalized(&w,265,7);
    let q = |x: &[f32]| (0..HEAD).map(|i| dot(row(i),x)).collect::<Vec<_>>();
    let k: Vec<_> = (0..HEAD).map(|i| dot(row(D+i),&start)).collect();
    pairs(dir,"projection",row(0),&last);
    pairs(dir,"self",&q(&start),&k);
    pairs(dir,"cross",&q(&last),&k);
}
