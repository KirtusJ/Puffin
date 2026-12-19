//! Relief surface for the Puffin emblem and wordmark. Fixed-point guest rasterization.
#![no_std]
#![no_main]
use relief::{Point, GRID, AREA, illuminate};
extern "C" { fn terminate(status:i64)->!; }
#[panic_handler]
fn fail(_: &core::panic::PanicInfo) -> ! { unsafe{terminate(78)} }

struct Path {
    lo:i32, hi:i32, a:u32, b:u32, u:i32, v:i32, dx:i32, dy:i32,
    radial:bool, word:bool, light:u8, edges:&'static [[i32;4]]
}
include!("curves.rs");
static mut FIELD:[Point;AREA]=[Point::ZERO;AREA];
static mut LIGHT:[u16;AREA]=[0;AREA];
static mut ROW:[u32;5760]=[0;5760];
static mut SUM:[[u32;3];1920]=[[0;3];1920];

#[inline]
fn mix(a:u32,b:u32,t:i32)->u32 {
    let w=t.clamp(0,256) as u32;
    let ch=|s:u32| ((((a>>s)&255)*(256-w)+((b>>s)&255)*w+128)>>8)<<s;
    ch(16)|ch(8)|ch(0)
}
#[inline]
fn shade(color:u32,light:u32)->u32 {
    let ch=|s:u32| ((((color>>s)&255)*light+128)>>8).min(255)<<s;
    ch(16)|ch(8)|ch(0)
}

// A gently domed enamel surface with stronger curvature at the crown and the bill.
fn field(mesh:&mut [Point]){
    for k in 0..AREA {
        let x=(k%GRID) as i32;
        let y=(k/GRID) as i32;
        let dome=|cx:i32,cy:i32,r:i32,h:i32|{
            let v=(r*r-(x-cx)*(x-cx)-(y-cy)*(y-cy)).max(0);
            ((v as i64*v as i64*h as i64)/(r as i64).pow(4)) as i32
        };
        mesh[k]=Point::new((1+dome(213,228,198,590)+dome(381,262,116,280)) as u16,0).unwrap();
    }
    illuminate(mesh).unwrap();
}

fn smooth(mesh:&[Point], light:&mut [u16]){
    for y in 0..GRID {
        for x in 0..GRID {
            let mut n=0;
            let mut sum=0;
            for row in y.saturating_sub(2)..(y+3).min(GRID) {
                for col in x.saturating_sub(2)..(x+3).min(GRID) {
                    sum+=(mesh[row*GRID+col].rgb()>>8)&255;
                    n+=1;
                }
            }
            light[y*GRID+x]=(118+sum*2/(3*n)) as u16;
        }
    }
}

fn sweep(line:&mut [u32],grid:&[u16],y:i32,origin:i32){
    for (j,c) in line.iter_mut().enumerate(){
        let x=j as i32+origin;
        let d=(x-1100)*(x-1100)+(y-700)*(y-700);
        let t=(256-((d as i64*256)/5_200_000) as i32).clamp(0,256);
        let bg=mix(0x080f19,0x21394d,t*t/256);
        let q=(x as u32).wrapping_mul(384988159).wrapping_add((y as u32).wrapping_mul(6883193));
        let noise=(q^(q>>16)).wrapping_mul(2246822519)>>30;
        *c=bg+noise*0x010101;
    }
    for p in SHAPES {
        if y<p.lo || y>=p.hi || (origin!=0 && p.word) {continue}
        let mut hits=[0i32;32];
        let mut n=0;
        for &[x0,y0,x1,y1] in p.edges {
            if y<y0.min(y1) || y>=y0.max(y1) {continue}
            let x=x0+(2*(y-y0)+1)*(x1-x0)/(2*(y1-y0));
            let mut j=n;
            while j>0 && hits[j-1]>x {hits[j]=hits[j-1];j-=1}
            hits[j]=x;
            n+=1;
        }
        assert!(n%2==0);
        let len=p.dx*p.dx+p.dy*p.dy;
        let k=(y*511/1920) as usize*GRID;
        let shift=if p.word {-219} else if origin==0 {-120} else {0};
        for pair in hits[..n].chunks_exact(2) {
            let a=(pair[0]+shift-origin).max(0);
            let b=(pair[1]+shift-origin).min(line.len() as i32);
            for j in a..b {
                let x=j+origin-shift;
                let dx=x-p.u;
                let dy=y-p.v;
                let dot=if p.radial {dx*dx+dy*dy}else{dx*p.dx+dy*p.dy};
                let t=if p.a==p.b {0}else{dot.clamp(0,len)*256/len};
                let mut c=mix(p.a,p.b,t);
                if p.light!=0 {
                    let l=grid[k+((x-312)*511/1920).clamp(0,511) as usize];
                    c=shade(c,l as u32);
                }
                line[j as usize]=c;
            }
        }
    }
}

/// The caller provides a disjoint writable 1920*1080 pixel buffer. Single-threaded.
#[no_mangle]
pub unsafe extern "C" fn raster(buf:*mut u32,mode:usize)->i64{
    let frame=core::slice::from_raw_parts_mut(buf,1920*1080);
    frame.fill(0);
    let mesh=core::slice::from_raw_parts_mut(core::ptr::addr_of_mut!(FIELD).cast::<Point>(),AREA);
    let (w,h,ss,start)=if mode==0 {(1920,640,3,0)}else{(960,960,2,312)};
    let row=core::slice::from_raw_parts_mut(core::ptr::addr_of_mut!(ROW).cast::<u32>(),w*ss);
    let sums=core::slice::from_raw_parts_mut(core::ptr::addr_of_mut!(SUM).cast::<[u32;3]>(),w);
    field(mesh);
    let light=core::slice::from_raw_parts_mut(core::ptr::addr_of_mut!(LIGHT).cast::<u16>(),AREA);
    smooth(mesh,light);
    for y in 0..h {
        sums.fill([0;3]);
        for dy in 0..ss {
            sweep(row,light,(y*ss+dy) as i32,start);
            for (s,part) in sums.iter_mut().zip(row.chunks_exact(ss)) {
                for c in part {
                    s[0]+=c>>16;
                    s[1]+=(c>>8)&255;
                    s[2]+=c&255;
                }
            }
        }
        let n=(ss*ss) as u32;
        for (x,[r,g,b]) in sums.iter().enumerate(){
            frame[y*1920+x]=((r+n/2)/n)<<16|((g+n/2)/n)<<8|((b+n/2)/n);
        }
    }
    1
}
