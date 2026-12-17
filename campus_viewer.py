"""Create an offline, draggable view of the facade geometry."""
import base64
import json
import math
from campus_render import ROOT, OUT, models

from glass_render import geometry, PHOTO
import numpy as np
assets={}
for key,faces in models().items():
    assets[key]=[]
    for i,(p,_) in enumerate(faces):
        x,y,z=p[0]
        dx,dy,dz=p[1]-p[0]
        encoded=base64.b64encode((OUT/f'{key}_{i}.jpg').read_bytes()).decode()
        assets[key].append([x,y,z,math.hypot(dx,dz),y-p[3,1],-math.atan2(dz,dx),encoded])
# One affine transform per textured triangle for the single-image study.
glass=[]
for xyz,uv in geometry():
    transform=np.linalg.solve(np.c_[uv,np.ones(3)],np.c_[xyz[:,0],134-xyz[:,1],xyz[:,2]])
    glass.append([uv.tolist(),transform.tolist()])
assets['glass']=[base64.b64encode(PHOTO.read_bytes()).decode(),glass]
html="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TerraVision | IIIT Bhagalpur</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#122f39;background:#f4f5ef;font:16px system-ui}
main{width:min(1120px,94%);margin:4vh auto}header,footer,nav{display:flex;align-items:center;flex-wrap:wrap;gap:12px}header,footer{justify-content:space-between}
b{letter-spacing:.13em;color:#176956;font-size:13px}h1{font-size:clamp(28px,5vw,52px);letter-spacing:-.05em;margin:12px 0 20px}
button{cursor:pointer;border:1px solid #aec1bf;background:transparent;color:inherit;padding:10px 16px;border-radius:25px;font:inherit}
button[aria-pressed=true]{background:#103e3a;color:white}section{position:relative;overflow:hidden;height:clamp(280px,55vw,580px);background:linear-gradient(#bad7e6,#edf2ec 53%,#ced7c3 53%,#c1c8b6);border-radius:16px;margin:20px 0;touch-action:none;cursor:grab}
#model{position:absolute;left:50%;top:50%;transform-style:preserve-3d}
img{position:absolute;transform-origin:0 0;backface-visibility:hidden;pointer-events:none}
input{accent-color:#176956;flex:1;min-width:110px}p,small{color:#506662}output{min-width:4em;text-align:center}
</style><main><header><b>TERRAVISION / 01</b><small>PHOTO-BASED FACADES</small></header>
<h1>IIIT Bhagalpur</h1><nav></nav><section><div id="model"></div></section>
<footer><span>Drag to rotate</span><input aria-label="Camera angle" type="range" min="-40" max="40" value="20"><output></output><button id="reset">Front view</button></footer>
<p>Approximate geometry from public and user-supplied photographs. Each building is shown separately. Unseen sides, distances and campus layout are unknown.</p></main>
<script>
const assets=DATA;
const names=['Academic block','Hostel entrance','Tower','Boys’ hostel','Glass building'];
const el=s=>document.querySelector(s), stage=el('section'), model=el('#model'), slider=el('input');
let index=0,start;
function rotate(){model.style.transform='rotateY('+slider.value+'deg)';el('output').textContent=slider.value+'°'}
function show(i){
 index=i;model.replaceChildren();let faces=Object.values(assets)[i];
 const w=[4.7,3.1,1.95,4.2][i],h=[1.29,1.65,2.05,1.57][i];
 let scale=.74*Math.min(stage.clientWidth/w,stage.clientHeight/h);
 stage.style.perspective=(stage.clientWidth*1.25)+'px';
 slider.min=i===4?-18:-40;slider.max=i===4?18:40;
 if(i===4){
  const unit=.82*Math.min(stage.clientWidth/440,stage.clientHeight/340);
  stage.style.perspective='none';
  for(const [uv,m] of faces[1]){
   const face=new Image();face.alt='';face.src='data:image/png;base64,'+faces[0];
   face.style.clipPath='polygon('+uv.map(([x,y])=>x+'px '+y+'px').join(',')+')';
   face.style.backfaceVisibility='visible';
   const [a,b,t]=m.map(row=>row.map(x=>x*unit));
   face.style.transform='matrix3d('+[...a,0,...b,0,0,0,1,0,...t,1].join(',')+')';
   model.append(face);
  }
 } else for(const [x,y,z,a,b,r,jpg] of faces){
  let face=new Image();face.alt='';face.src='data:image/jpeg;base64,'+jpg;
  face.style.width=(a*scale+.35)+'px';face.style.height=(b*scale+.35)+'px';
  face.style.transform='translate3d('+x*scale+'px,'+(h/2-y)*scale+'px,'+z*scale+'px) rotateY('+r+'rad)';
  model.append(face)
 }
 document.querySelectorAll('nav button').forEach((b,j)=>b.setAttribute('aria-pressed',i===j));rotate()
}
names.forEach((n,i)=>{const b=document.createElement('button');b.textContent=n;b.onclick=()=>show(i);el('nav').append(b)});
slider.oninput=rotate;el('#reset').onclick=()=>{slider.value=0;rotate()};
stage.onpointerdown=e=>{stage.setPointerCapture(e.pointerId);start=[e.clientX,+slider.value]};
stage.onpointermove=e=>{if(stage.hasPointerCapture(e.pointerId)){slider.value=start[1]+(e.clientX-start[0])*120/stage.clientWidth;rotate()}};
window.onresize=()=>show(index);show(4)
</script></html>"""
(ROOT/'viewer.html').write_text(html.replace('DATA',json.dumps(assets)),encoding='utf8')
