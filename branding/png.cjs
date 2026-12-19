// Lossless framebuffer transport. No drawing, resampling or colour adjustment here.
const fs=require('node:fs'), path=require('node:path'), z=require('node:zlib');
const [file, id, check]=process.argv.slice(2);
const root=path.join(__dirname,'../out/brand');
const data=fs.readFileSync(file);
const header=Buffer.from('P6\n1920 1080\n255\n');
if (!data.subarray(0,header.length).equals(header)) throw Error('frame header');
const rgb=data.subarray(header.length);
if (rgb.length!==1920*1080*3) throw Error('frame extent');
let hash=0;
for(let j=0; j<1920*1080; j++)hash=(hash+Math.imul(j+1,rgb.readUIntBE(3*j,3)))>>>0;
if(hash!==Number(check))process.exit(2);
const ref=fs.readFileSync(path.join(root,id+'.bgra'));
if(ref.length!==1920*1080*4)throw Error('comparison extent');
for(let j=0; j<1920*1080; j++)if(ref.readUInt32LE(4*j)!==rgb.readUIntBE(3*j,3))
  throw Error('comparison at pixel '+j);
function word(n){const buf=Buffer.alloc(4);buf.writeUInt32BE(n>>>0);return buf;}
function chunk(kind,body){
  const p=Buffer.concat([Buffer.from(kind),body]);
  return Buffer.concat([word(body.length),p,word(z.crc32(p))]);
}
const [w,h,name]=id==='0'?[1920,640,'puffin']:[960,960,'emblem'];
const stream=Buffer.alloc((3*w+1)*h);
for(let j=0;j<h;j++)rgb.copy(stream,j*(w*3+1)+1,1920*3*j,1920*3*j+3*w);
const encoded=Buffer.concat([Buffer.from('89504e470d0a1a0a','hex'),
  chunk('IHDR',Buffer.concat([word(w),word(h),Buffer.from([8,2,0,0,0])])),
  chunk('IDAT',z.deflateSync(stream,{level:9})),chunk('IEND',Buffer.alloc(0))]);
fs.writeFileSync(path.join(root,name+'.png'),encoded);
