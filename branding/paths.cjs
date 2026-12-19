// Original curves for the Puffin head and wordmark, in 320-unit design space.
// Flatten curves into signed fixed point edges. All shading and rasterization run in Relief.
const fs = require('node:fs');
let shapes=[], offset=52, useLight=1;
function add(path, first, last=first, dir=[140,40,150,236], radial=false) {
  const pts=[], a=path.match(/[MLCQZ]|[-.0-9]+/g);
  let k=0, x=0,y=0, x0,y0,op;
  const take=()=>+a[k++];
  const r=v=>Math.round(v*6);
  function line(u,v){
    if(r(v)!==r(y)) pts.push([r(x+offset),r(y),r(u+offset),r(v)]);
    x=u; y=v;
  }
  while(k<a.length){
    if(/[MLCQZ]/.test(a[k]))op=a[k++];
    if(op==="M"){x=x0=take();y=y0=take();op="L";}
    else if(op==="Z"){line(x0,y0);}
    else if(op==="L")line(take(),take());
    else if(op==="Q"||op==="C"){
      const X=x,Y=y,c=op==="C",u=take(),v=take(),m=take(),n=take(),h=c?take():0,j=c?take():0;
      for(let i=1;i<=36;i++){
        let t=i/36,b=1-t;
        function curve(a,d,e,f){return c?b*b*b*a+3*t*b*b*d+3*t*t*b*e+t*t*t*f:b*b*a+2*t*b*d+t*t*e;}
        line(curve(X,u,m,h),curve(Y,v,n,j));
      }
    }else throw new Error(path);
  }
  if(!pts.length||!pts.flat().every(Number.isFinite))throw new Error(path);
  let [u,v,p,q]=dir;
  const ys=pts.flatMap(e=>[e[1],e[3]]);
  shapes.push('Path{lo:'+Math.min(...ys)+',hi:'+Math.max(...ys)+',a:0x'+first+',b:0x'+last+
    ',u:'+r(u+offset)+',v:'+r(v)+',dx:'+r(p-u)+',dy:'+r(q-v)+',radial:'+radial+
    ',word:'+(offset!==52)+',light:'+useLight+',edges:&['+pts.map(e=>'['+e.join(',')+']').join(',')+']}');
}
function oval(x,y,r,h=r){
  const u=r*.552285, v=h*.552285;
  return ['M',x-r,y,'C',x-r,y-v,x-u,y-h,x,y-h,x+u,y-h,x+r,y-v,x+r,y,x+r,y+v,x+u,y+h,x,y+h,x-u,y+h,x-r,y+v,x-r,y,'Z'].join(' ');
}
function disc(x,y,r,a,b=a,dir=[x-r*.7,y-r,x+r*.7,y+r],radial=false){
  add(oval(x,y,r),a,b,dir,radial);
}
const dark='060d16', steel='93aabd', pearl='f4fafc';
// Neck, dark plinth and expanding white breast
add('M21 237 Q36 197 31 153 C23 34 151 -24 223 91 L227 175 Q180 208 192 255 L197 281 Q103 302 21 237Z',dark,'364658',[100,105,154,274]);
add('M17 235 Q37 174 36 129 L85 187 L78 272 Q38 259 17 235Z','5b7288','0b1421',[19,207,44,222]);
add('M23 233 L47 147 L99 201 L67 264 Q40 253 23 233Z','182b3d',dark,[17,201,80,227]);
add('M52 248 L70 201 L159 240 L144 285 Q89 278 52 248Z',dark);
for(let j=0;j<4;j++){
 const x=52+j*11,y=239+j*6;
 add(['M',x,y,'L',x+12,y-32,x+17,y-28,x+5,y+3,'Z'].join(' '),'445565','162636',[x,y,x+12,y-32]);
}
add('M99 269 L114 228 L183 195 L175 285 Q126 287 99 269Z','536778','152331',[103,254,150,273]);
add('M105 268 L135 222 L194 189 L182 266 L159 284 Q123 282 105 268Z',dark);
add('M136 276 C147 241 184 219 174 178 L219 173 C187 224 218 237 245 262 Q197 300 136 276Z','71869b','152232',[163,223,201,278]);
add('M139 273 C154 237 186 242 178 183 L221 172 C180 230 226 243 247 259 Q204 293 139 273Z','f8fcff','889fb2',[199,219,163,274]);
add('M149 266 Q184 241 203 244 L234 263 Q200 279 149 266Z','ccdde6','8396ab',[163,243,211,276]);
// Helmet silhouette, outer rim and rear shield
add('M22 193 C12 102 44 37 129 28 C176 23 210 55 229 103 L208 186 L98 238 L67 218Z','abbfd1','233749',[64,41,131,175]);
add('M24 188 C13 112 47 40 129 30 C176 25 212 62 226 104 L212 184 L97 236 L65 215Z','142331',dark,[120,45,128,194]);
add('M26 163 C18 85 80 7 164 36 Q199 48 221 96 L152 82 L101 123 L55 148Z','536c81','0a1624',[99,30,129,90]);
add('M31 125 C41 61 100 20 157 35 Q78 28 31 125Z','e1f4ff','56758e',[67,44,116,61]);
add('M73 56 Q122 18 172 40 C102 34 108 72 60 92 Q77 75 92 57Z','243544','152333',[96,38,116,68]);
add('M41 112 Q64 57 144 49 C120 66 111 107 52 134 L33 174Z','253a4e','08111c',[48,70,97,100]);
add('M47 115 Q75 70 106 66 L69 113 L37 156Z','485e73','122435',[61,86,79,108]);
add('M81 105 Q128 19 182 50 Q212 69 219 99 L185 100 Q158 70 81 105Z','42576b','07121e',[161,43,159,87]);
add('M34 144 L61 121 L53 173 L34 189Z','0b1726','32485b',[59,153,35,150]);
for(let i=0;i<4;i++){
 let y=157+i*7,x=36-i;
 add(['M',x,y,'L',x+14,y-9,x+13,y-5,x-1,y+4,'Z'].join(' '),dark);
}
// Lower cheek mount and pivots
add('M60 125 L123 102 L207 165 Q192 225 106 248 L65 220 L46 187Z','43596d',dark,[115,196,76,236]);
add('M57 166 L149 200 L182 183 L146 224 L106 241 L72 216Z','151f2e','334759',[134,230,73,182]);
add('M105 237 L151 220 L179 193 L122 221Z','8da3b7','1e3546',[132,219,143,232]);
for(let i=0;i<3;i++){
 let x=81+10*i,y=206+6*i;
 add(['M',x,y,'L',x+4,y+2,x+1,y+13,x-3,y+10,'Z'].join(' '),dark);
}
disc(69,170,27,steel,dark);
disc(69,170,25,dark,'0b1522');
disc(69,170,19,'344a60','142334');
disc(69,170,15,dark);
disc(69,170,12,'819bad','11202c');
disc(69,170,9,'192c3e','030b13');
disc(69,170,4.2,'c4d8e1','465568');
// Ceramic face plates. The white facial disc is a puffin's key silhouette.
add('M72 134 C88 65 151 53 200 91 L209 112 L175 184 Q163 199 128 224 Q115 196 92 174Z','405769',dark);
add('M72 132 C96 69 142 56 194 88 L206 105 L168 169 Q168 190 128 217 Q115 190 92 172Z','fbfeff','92aabb',[131,80,119,198]);
add('M73 132 C102 64 168 54 203 102 Q143 48 73 132Z','ffffff');
add('M72 134 L96 101 L123 86 Q96 109 90 162Z','ccdce7','728ba2',[79,106,104,154]);
add('M89 158 L113 126 L145 158 L127 212 Q108 180 94 171Z','a3bbcd','f6fbff',[126,210,114,151]);
add('M105 172 L117 171 L136 192 L131 205Z','c6d6e1','849bae',[106,165,132,198]);
add('M134 201 L150 152 L178 159 Q173 186 134 201Z','718ba3','dbe7ef',[157,184,157,156]);
add('M111 128 C116 96 151 74 192 102 L196 128 L177 157 Q151 155 132 186 Q124 158 111 128Z','0c1d30','35495b',[124,110,160,164]);
add('M123 155 L133 176 L141 158Z',dark);
add('M98 142 L106 133 L110 135 L100 149Z','92aabb');
disc(99,157,2,'2d435c');
disc(100,156.5,.8,'eef9ff');
// Beak frame, shell and lamellae
add('M183 93 Q216 87 242 119 Q291 147 303 221 C272 190 208 198 167 177 L174 147Z','0c1623',dark);
add('M202 153 Q252 170 296 212 Q259 194 210 192 L184 182Z','b34a23','491b15',[236,181,226,198]);
add('M219 172 L278 201 L227 188 L210 183Z','ed7e35','923519',[240,178,231,191]);
add('M182 99 C212 81 255 121 286 168 L246 149 Q214 146 171 171Z','8194a1','081420',[206,90,219,130]);
add('M186 102 L208 98 Q241 112 249 145 Q209 137 178 163Z','2b4053','0b1523',[222,104,214,148]);
add('M198 115 Q207 110 223 118 L204 118Z','080d13');
add('M195 93 Q193 138 173 174 L192 169 Q215 128 211 98Z','eb872d','d4561a',[202,102,179,169]);
add('M191 96 Q186 143 169 174 L176 172 Q194 144 199 93Z','fff3bc','ffad32',[195,98,180,162]);
add('M205 95 C250 106 294 155 301 214 Q252 166 193 170 Q217 129 205 95Z','ffd771','ee471a',[227,103,247,177]);
add('M208 96 Q267 117 293 178 Q263 128 213 108Z','fff0ac','f78534',[218,104,281,160]);
add('M231 110 Q242 136 222 168 L218 168 Q234 140 229 109Z','a83a1c','91201b',[226,111,231,161]);
add('M234 115 Q243 149 223 168 L221 168 Q240 133 232 113Z','ffca60','ff8e2a');
add('M254 128 Q266 151 251 177 L247 175 Q261 154 252 126Z','992419','71151c',[254,127,250,179]);
add('M258 136 Q267 156 253 178 L251 177 Q264 155 257 133Z','ff9a34','ff6e29');
add('M266 143 Q290 164 300 212 L263 183 Q273 163 266 143Z','ff792f','cb2417',[273,147,291,201]);
add('M299 211 Q259 168 190 173 Q239 152 297 205Z','64201c','290f17',[233,160,244,176]);
disc(177,173,12.4,'ffed81','c5571d');
disc(177,173,9,'ffcb49','ed7428');
disc(177,173,5.3,'822314','e25719');
disc(177,173,2.7,'ffcf4a');
// Optical instrument with a red emissive lens
useLight=0;
disc(145,127,33.6,'46596b','030811');
disc(145,127,31.8,'0a121f');
disc(145,127,29.3,'acbbc9','19293b',[129,101,158,151]);
disc(145,127,27.7,'2e3943','0d1420');
disc(145,127,24.8,'060b14','240814');
for(let j=0;j<16;j++){
 let a=j*Math.PI/8;
 disc(145+26.1*Math.cos(a),127+26.1*Math.sin(a),.66,j%4?'687888':'e6ebef');
}
disc(145,127,21,'bd2923','150e16',[145,127,166,127],true);
disc(145,127,18.7,'ff4736','650611');
disc(145,127,17.4,'120916');
disc(145,127,15.2,'ff4622','470514',[145,128,160,128],true);
disc(145,127,10.5,'fc1a16','9e0015',[145,127,155.5,127],true);
disc(145,127,8.3,'ffffed','ff140d',[145,127,153.3,127],true);
disc(145,127,4.3,'fff3d0');
disc(138,119,2.8,'ffd3cb');
disc(134,122,1.2,'ff3d32');
add('M134 113 Q144 104 155 114 Q145 109 134 113Z','db9195');
// Custom six-letter geometric wordmark
offset=0;
function ink(path){add(path,'ffffff','d3e3ef',[660,80,660,238]);}
ink('M406 226 L406 92 L465 92 C532 92 532 183 465 183 L434 183 L434 226 Z M434 116 L434 159 L462 159 C495 159 495 116 462 116 Z');
ink('M529 127 L556 127 L556 183 Q556 204 575 204 Q598 204 598 179 L598 127 L625 127 L625 226 L599 226 L599 213 Q589 229 566 229 Q529 229 529 188 Z');
for(let x of [643,716]){
 offset=x;
 ink('M15 226 L15 149 L0 149 L0 127 L15 127 L15 120 Q15 84 52 84 L69 84 L69 106 L55 106 Q42 106 42 120 L42 127 L66 127 L66 149 L42 149 L42 226 Z');
}
offset=0;
ink('M800 127 L827 127 L827 226 L800 226 Z');
ink(oval(813.5,98,15));
ink('M850 127 L876 127 L876 140 Q887 124 910 124 Q946 124 946 165 L946 226 L919 226 L919 170 Q919 148 900 148 Q877 148 877 174 L877 226 L850 226 Z');
// Center the text within the right-hand panel.
fs.writeFileSync('curves.rs','static SHAPES:&[Path]=&[\n'+shapes.join(',\n')+'\n];\n');
