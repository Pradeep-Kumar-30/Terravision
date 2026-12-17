"""Generate calibrated pictures of a small toy mushroom for the offline demo."""
import json
import numpy as np
from PIL import Image

def pose(angle, elevation):
    right = np.array([np.cos(angle), np.sin(angle), 0])
    back = np.array([np.sin(angle)*np.cos(elevation),
                     -np.cos(angle)*np.cos(elevation), np.sin(elevation)])
    camera = np.eye(4)
    camera[:3] = np.stack([right, np.cross(back, right), back, 3.6*back], axis=1)
    return camera

def photograph(camera, size=160):
    # Each part is an ellipsoid. Only RGB photographs and poses reach the solver.
    parts = [
        ((0,0,-.72),(.76,.68,.15),(54,143,120)),
        ((0,0,-.23),(.39,.36,.57),(255,218,155)),
        ((0,0,.24),(.79,.74,.15),(255,189,106)),
        ((0,0,.36),(.81,.76,.47),(226,62,46)),
        ((0,-.70,.48),(.14,.075,.115),(255,247,213)),
        ((-.44,-.38,.67),(.135,.13,.078),(255,247,213)),
        ((.45,-.37,.67),(.124,.13,.082),(255,247,213)),
        ((0,.48,.68),(.155,.135,.09),(255,247,213)),
        ((0,-.355,-.25),(.057,.027,.034),(117,54,42)),
    ]
    for side in [-1,1]:
        parts.extend([
            ((side*.16,-.332,-.119),(.039,.036,.064),(41,35,49)),
            ((side*.25,-.275,-.22),(.065,.026,.034),(248,127,96)),
            ((side*.725,-.152,.48),(.075,.147,.112),(255,247,213)),
            ((side*.49,-.39,-.55),(.136,.104,.225),(125,190,83)),
        ])
    y,x=np.mgrid[:size,:size]+.5
    rays=np.stack([(x/size-.5)*.62,(.5-y/size)*.62,-np.ones_like(x)],-1)
    rays=rays @ camera[:3,:3].T
    canvas=np.full((*x.shape,3),255,np.uint8)
    nearest=np.full(x.shape,np.inf)
    for center,radii,color in parts:
        p=(camera[:3,3]-center)/radii
        d=rays/radii
        a=(d*d).sum(-1)
        b=d@p
        det=b*b-a*(p@p-1)
        t=(-b-np.sqrt(det.clip(0)))/a
        mask=(det>=0)&(t<nearest)
        nearest[mask]=t[mask]
        normal=(p+d[mask]*t[mask,None])/radii
        normal/=np.linalg.norm(normal,axis=1,keepdims=True)
        light=.59+.41*(normal@[-.4,-.5,.76]).clip(0,1)
        canvas[mask]=(light[:,None]*color).astype(np.uint8)
    return Image.fromarray(canvas)

def generate(folder):
    folder.mkdir(exist_ok=True,parents=True)
    for split,count in [('train',48),('val',18)]:
        frames=[]
        for i in range(count):
            if split=='train':
                angle=2*np.pi*(i%16+.33*(i//16))/16
                elevation=[-.24,.24,.73][i//16]
            else:
                angle=np.deg2rad(-65+130*i/(count-1))
                elevation=.09
            cam=pose(angle,elevation)
            name=f'{split}_{i:03}.png'
            photograph(cam).save(folder/name)
            frames.append(dict(file_path=name,transform_matrix=cam.tolist()))
        meta=dict(camera_angle_x=2*np.arctan(.31),frames=frames)
        (folder/f'transforms_{split}.json').write_text(json.dumps(meta,indent=2))
