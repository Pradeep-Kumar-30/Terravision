"""Single-photo model. Depth offsets are hand estimates in image-sized units."""
from pathlib import Path
import math
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent/'campus'
OUT=ROOT/'render'
PHOTO=ROOT/'photos'/'glass.png'

def geometry():
    # Landmark coordinates (pixel x, pixel y, estimated depth toward camera).
    peak=(223,38,-42)
    left,corner,right=(78,189,-40),(221,130,85),(376,186,-40)
    l,b,r=(127,250,-28),(224,211,61),(332,239,-28)
    q=(224,236,55)
    panels=[
        [peak,corner,left],[peak,right,corner],
        [left,corner,b,l],[corner,right,r,b],
        [l,b,q,(127,255,-28)],[b,r,(330,245,-28),q],
        [(128,254,-29),(174,248,35),(175,290,35),(128,296,-29)],
        [(174,245,35),(278,245,36),(278,291,36),(174,293,35)],
        [(278,245,36),(343,246,-16),(343,288,-16),(278,291,36)],
        [(163,238,42),(223,236,62),(223,255,62),(163,257,42)],
        [(223,236,62),(286,237,56),(286,255,56),(223,255,62)],
        [(286,237,56),(345,242,-11),(345,259,-11),(286,255,56)],
        [(162,248,43),(180,256,43),(180,292,43),(162,293,43)],
        [(276,255,57),(291,255,57),(291,291,57),(276,291,57)],
        [(328,257,10),(341,257,10),(341,288,10),(328,288,10)],
        [(16,296,60),(83,260,-20),(158,254,30),(71,302,60)],
        [(71,284,61),(163,247,44),(163,293,44),(71,302,61)],
        [(162,290,43),(332,288,10),(353,302,80),(84,304,62)],
    ]
    for panel in panels:
        for i in range(1,len(panel)-1):
            pts=np.array([panel[0],panel[i],panel[i+1]],float)
            uv=pts[:,:2]
            xyz=np.c_[uv[:,0]-212,306-uv[:,1],pts[:,2]]
            yield xyz,uv

def render(yaw,w=640,h=480):
    tex=np.asarray(Image.open(PHOTO).convert('RGB'))
    yy,xx=np.mgrid[:h,:w]
    frame=np.empty((h,w,3),np.uint8)
    frame[:]=np.linspace([155,198,231],[247,247,237],h)[:,None,:]
    scale=min(w/440,h/340)
    base=h/2+134*scale
    frame[yy>base-25*scale]=[183,199,159]
    frame[((xx-w*.5)/(184*scale))**2+((yy-base)/(16*scale))**2<=1]=[138,155,125]
    buf=np.full((h,w),-np.inf)
    c,s=math.cos(yaw),math.sin(yaw)
    for xyz,uv in geometry():
        x,y,z=xyz.T
        depth=z*c-x*s
        screen=np.c_[w*.5+(x*c+z*s)*scale,h*.5+(134-y)*scale]
        lo,top=np.maximum(np.floor(screen.min(0)).astype(int),0)
        hi,bot=np.minimum(np.ceil(screen.max(0)).astype(int),(w,h))
        box=np.s_[top:bot,lo:hi]
        mat=np.vstack((screen.T,np.ones(3)))
        if abs(np.linalg.det(mat))<1e-7:continue
        inv=np.linalg.inv(mat)
        weights=inv[:,0,None,None]*(xx[box]+.5)+inv[:,1,None,None]*(yy[box]+.5)+inv[:,2,None,None]
        d=np.einsum('i,ihw->hw',depth,weights)
        mask=(weights.min(0)>=-1e-7)&(d>buf[box])
        u,v=uv.T@weights[:,mask]
        frame[box][mask]=tex[v.astype(int),u.astype(int)]
        buf[box][mask]=d[mask]
    return Image.fromarray(frame)

def main():
    OUT.mkdir(exist_ok=True)
    obj=['mtllib glass.mtl','usemtl glass']
    for i,(xyz,uv) in enumerate(geometry()):
        obj.extend('v %.6f %.6f %.6f'%tuple(p/100) for p in xyz)
        obj.extend('vt %.8f %.8f'%(u/441,1-v/337) for u,v in uv)
        obj.append('f '+' '.join(f'{j}/{j}' for j in (3*i+3,3*i+2,3*i+1)))
    (OUT/'glass.obj').write_text('\n'.join(obj)+'\n')
    (OUT/'glass.mtl').write_text('newmtl glass\nKd 1 1 1\nmap_Kd ../photos/glass.png\n')
    render(.14,1280,960).resize((640,480),Image.Resampling.LANCZOS).save(OUT/'glass.png')
    frames=[render(a,880,660).resize((440,330),Image.Resampling.LANCZOS)
            for a in .31*np.sin(np.arange(48)*np.pi/24)]
    frames[0].save(OUT/'glass.gif',save_all=True,append_images=frames[1:],duration=85,loop=0)
if __name__=='__main__':
    main()
