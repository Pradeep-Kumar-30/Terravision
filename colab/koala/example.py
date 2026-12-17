#@title Multi-view reconstruction • 72 training views and 24 unseen views
import numpy as np, json
from PIL import Image
from pathlib import Path
scene=Path('/content/koala'); scene.mkdir(exist_ok=True)
N=192
y,x=np.mgrid[:N,:N]+.5
blue=[71,146,182]; cream=[255,237,196]; ink=[28,39,59]; coral=[248,95,53]
parts=[(0,0,.32,.53,blue),(0,0,-.38,.46,blue),(0,-.19,-.37,.35,cream),(0,-.5,.26,.128,ink),(0,0,-.06,.405,coral),(0,-.39,-.1,.12,coral)]
for s in [-1,1]:
    parts.extend([(s*.49,0,.59,.255,blue),(s*.49,-.094,.59,.187,cream),(s*.214,-.47,.39,.058,ink),(s*.205,-.522,.411,.015,[255]*3),(s*.4,-.13,-.315,.17,blue),(s*.289,-.22,-.71,.204,blue)])
def frame(a,e):
    z=np.array([np.sin(a)*np.cos(e),-np.cos(a)*np.cos(e),np.sin(e)])
    u=np.array([np.cos(a),np.sin(a),0]);v=np.cross(z,u);o=z*3.7
    d=(x[...,None]/N-.5)*.63*u-(y[...,None]/N-.5)*.63*v-z
    d/=np.linalg.norm(d,axis=-1,keepdims=True)
    depth=np.full((N,N),99.);rgb=np.full((N,N,3),255,dtype=np.uint8)
    for X,Y,Z,r,c in parts:
        q=o-[X,Y,Z];b=d@q;h=b*b-q@q+r*r;t=-b-np.sqrt(h.clip(0));m=(h>0)&(t<depth)
        normal=(q+d[m]*t[m,None])/r
        rgb[m]=np.clip((.54+.46*(normal@[-.45,-.5,.74]).clip(0))[:,None]*c,0,255);depth[m]=t[m]
    return Image.fromarray(rgb),np.vstack([np.stack([u,v,z,o],1),[0,0,0,1]]).tolist()
for split,count in [('train',72),('val',24)]:
    frames=[]
    for i in range(count):
        a=2*np.pi*(i%24+(i//24)*.33)/24 if split=='train' else np.deg2rad(-57+114*i/23)
        im,M=frame(a,[-.22,.22,.65][i//24] if split=='train' else .103)
        name=f'{split}_{i:03d}'; im.save(scene/(name+'.png'));frames.append(dict(file_path='./'+name,transform_matrix=M))
    (scene/f'transforms_{split}.json').write_text(json.dumps(dict(camera_angle_x=2*np.arctan(.315),frames=frames)))
display(Image.open(scene/'train_024.png'))
run('tv-train','nerfacto','--experiment-name','koala','--vis','tensorboard','--max-num-iterations','2000','--steps-per-save','500','--pipeline.model.implementation','torch','--pipeline.model.num-levels','10','--pipeline.model.max-res','512','--pipeline.model.num-proposal-samples-per-ray','64','32','--pipeline.model.num-nerf-samples-per-ray','32','--pipeline.model.camera-optimizer.mode','off','--pipeline.model.background-color','white','--pipeline.datamanager.train-num-rays-per-batch','1024','--pipeline.datamanager.dataloader-num-workers','2','blender-data','--data',str(scene))