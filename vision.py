"""TerraVision: calibrated multi-view reconstruction using explicit voxel parameters."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image

def pictures(folder, split):
    meta=json.loads((folder/f'transforms_{split}.json').read_text())
    fov=float(meta['camera_angle_x'])
    if not 0<fov<np.pi:
        raise ValueError('Expected a horizontal field of view in radians')
    views=[]
    for frame in meta['frames']:
        path=folder/frame['file_path']
        if not path.suffix:
            path=path.with_suffix('.png')
        with Image.open(path) as image:
            rgba=np.asarray(image.convert('RGBA'),dtype=np.float32)/255
        rgb=1+(rgba[:,:,:3]-1)*rgba[:,:,3:]
        matrix=np.asarray(frame['transform_matrix'],np.float32)
        if matrix.shape!=(4,4) or not np.isfinite(matrix).all():
            raise ValueError('Expected a finite 4x4 camera-to-world matrix')
        views.append((matrix,rgb))
    if not views:
        raise ValueError('Empty camera list')
    return fov,views

def carve(views,fov,n):
    # Reject voxel centres outside any observed silhouette. The cube spans [-1,1].
    ids=np.arange(n**3,dtype=np.int32)
    xyz=(np.stack(np.unravel_index(ids,(n,n,n)),1).astype('f')+.5)*(2/n)-1
    for cam,rgb in views:
        h,w=rgb.shape[:2]
        local=(xyz-cam[:3,3])@cam[:3,:3]
        scale=w/(2*np.tan(fov/2)*np.maximum(-local[:,2],1e-6))
        u=np.floor(w/2+local[:,0]*scale).astype(int)
        v=np.floor(h/2-local[:,1]*scale).astype(int)
        inside=(local[:,2]<0)&(u>=0)&(v>=0)&(u<w)&(v<h)
        mask=rgb.min(-1)<.96
        expanded=np.lib.stride_tricks.sliding_window_view(np.pad(mask,1), (3,3)).any((-1,-2))
        keep=inside & expanded[v.clip(0,h-1),u.clip(0,w-1)]
        xyz,ids=xyz[keep],ids[keep]
    if not len(ids):
        raise ValueError('Empty silhouette intersection. Check poses, background and object scale.')
    index=np.zeros(n**3,np.int32)
    index[ids]=np.arange(1,len(ids)+1)
    return index.reshape(n,n,n),xyz

def paths(cam,fov,shape,pixels,grid):
    # Uniform sampling through the bounding sphere. Zero denotes empty space.
    h,w=shape
    n=len(grid)
    v,u=np.divmod(pixels,w)
    factor=2*np.tan(fov/2)/w
    rays=np.stack([(u+.5-w/2)*factor,(h/2-v-.5)*factor,-np.ones(len(u))],1).astype('f')
    rays=rays@cam[:3,:3].T
    rays/=np.linalg.norm(rays,axis=1,keepdims=True)
    origin=cam[:3,3]
    mid=-(rays@origin)
    t=mid[:,None]+np.arange(-n,n,dtype='f')*(1.8/n)
    cells=[]
    for k in range(3):
        cells.append(np.floor((1+origin[k]+rays[:,k,None]*t)*(n/2)).astype(np.int32))
    x,y,z=cells
    ok=(t>0)&(x>=0)&(x<n)&(y>=0)&(y<n)&(z>=0)&(z<n)
    ids=grid[x.clip(0,n-1),y.clip(0,n-1),z.clip(0,n-1)]
    ok &= ids!=0
    # Retain the first 24 occupied samples on each ray for bounded memory.
    row,col=np.nonzero(ok)
    rank=np.arange(len(row))-np.repeat(np.cumsum(ok.sum(1))-ok.sum(1),ok.sum(1))
    keep=rank<24
    packed=np.zeros((len(pixels),24),np.int32)
    packed[row[keep],rank[keep]]=ids[row[keep],col[keep]]
    return packed

def composite(table,ids,target=None):
    samples=table[ids]
    rgb,alpha=samples[:,:,:3],samples[:,:,3:]
    trans=np.ones_like(alpha)
    trans[:,1:]=np.cumprod(1-alpha[:,:-1],axis=1)
    weight=trans*alpha
    contribution=weight*(rgb-1)
    image=1+contribution.sum(1)
    if target is None:
        return image
    # Differentiate half squared error through front-to-back compositing.
    err=(image-target)[:,None,:]
    behind=contribution[:,::-1].cumsum(1)[:,::-1]-contribution
    grad_rgb=weight*err
    grad_alpha=(err*(trans*(rgb-1)-behind/(1-alpha))).sum(2,keepdims=True)
    return image,np.concatenate([grad_rgb,grad_alpha],2)

def fit(folder,n,steps):
    fov,views=pictures(folder,'train')
    grid,xyz=carve(views,fov,n)
    print(len(xyz),'occupied voxels',flush=True)
    rng=np.random.default_rng(42)
    bundles=[]
    for cam,rgb in views:
        mask=rgb.min(-1)<.96
        if not mask.any():
            raise ValueError('Training image has no foreground')
        pix=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(np.pad(mask,2),(5,5)).any((-1,-2)))
        pix=rng.choice(pix,min(6800,len(pix)),replace=False)
        ids=paths(cam,fov,rgb.shape[:2],pix,grid)
        bundles.append((ids,rgb.reshape(-1,3)[pix]))
    rays=np.concatenate([b[0] for b in bundles])
    colors=np.concatenate([b[1] for b in bundles])
    table=np.full((len(xyz)+1,4),.48,'f')
    table[0]=0
    # Initialize visible colours with observations weighted by sample depth.
    mass=np.zeros(len(table))
    sums=np.zeros((len(table),3))
    for j in range(8):
        key=rays[:,j]
        weight=.7**j
        mass+=weight*np.bincount(key,minlength=len(table))
        for channel in range(3):
            sums[:,channel]+=weight*np.bincount(key,colors[:,channel],minlength=len(table))
    seen=mass>0
    table[seen,:3]=sums[seen]/mass[seen,None]
    table[seen,3]=.1+.55*(1-table[seen,:3].min(1))
    table[0]=0
    for step in range(steps):
        batch=rng.integers(len(rays),size=1024)
        ids=rays[batch]
        pred,grad=composite(table,ids,colors[batch])
        rate=.38/(1+3*step/steps)
        active=ids!=0
        np.add.at(table,ids[active],-rate*grad[active])
        np.clip(table,0,.98,out=table)
        if step%250==0:
            print(step,'batch MSE',float(((pred-colors[batch])**2).mean()),flush=True)
    return grid,table,xyz

def render(cam,fov,shape,grid,table):
    pixels=np.arange(np.prod(shape))
    chunks=[composite(table,paths(cam,fov,shape,pixels[i:i+2048],grid))
            for i in range(0,len(pixels),2048)]
    return np.concatenate(chunks).reshape(*shape,3).clip(0,1)

def evaluate(folder,out):
    with np.load(out/'model.npz') as model:
        grid,table=model['grid'],model['table']
    fov,views=pictures(folder,'val')
    scores=[]; frames=[]
    for i,(cam,truth) in enumerate(views):
        pred=render(cam,fov,truth.shape[:2],grid,table)
        mse=float(np.mean((pred-truth)**2))
        scores.append(float(-10*np.log10(max(mse,1e-12))))
        frame=Image.fromarray(np.rint(pred*255).astype('uint8'))
        frames.append(frame)
        if i in (0,len(views)//2,len(views)-1):
            frame.save(out/f'view_{i}.png')
            Image.fromarray(np.rint(truth*255).astype('uint8')).save(out/f'reference_{i}.png')
    frames[0].save(out/'preview.gif',save_all=True,append_images=frames[1:]+frames[-2:0:-1],duration=100,loop=0)
    metrics=dict(views=len(scores),mean_psnr_db=float(np.mean(scores)),per_view_db=scores)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print('Mean validation PSNR',round(metrics['mean_psnr_db'],2),'dB')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['demo','train','render','campus'])
    parser.add_argument('--scene',type=Path)
    parser.add_argument('--out',type=Path,default=Path('tv-result'))
    parser.add_argument('--size',type=int,default=80)
    parser.add_argument('--steps',type=int,default=1200)
    args=parser.parse_args()
    if args.action=='campus':
        from campus_render import main as render_campus
        render_campus()
        return
    if not 16<=args.size<=160 or args.steps<1:
        parser.error('Use size 16..160 and positive steps')
    folder=args.scene
    if args.action=='demo':
        if folder:
            parser.error('Demo generates its own scene. Use train for existing images.')
        from scene import generate
        folder=args.out/'sample'
        generate(folder)
    if not folder:
        parser.error('--scene required')
    args.out.mkdir(parents=True,exist_ok=True)
    if args.action!='render':
        grid,table,xyz=fit(folder,args.size,args.steps)
        np.savez_compressed(args.out/'model.npz',grid=grid,table=table)
        surface=(grid>0)&~np.lib.stride_tricks.sliding_window_view(np.pad(grid>0,1),(3,3,3)).all((3,4,5))
        idx=grid[surface]
        header=f'ply\nformat ascii 1.0\nelement vertex {len(idx)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header'
        np.savetxt(args.out/'surface.ply',np.c_[xyz[idx-1],table[idx,:3]*255],fmt='%.5f %.5f %.5f %d %d %d',header=header,comments='')
    if args.action!='train':
        evaluate(folder,args.out)

if __name__=='__main__':
    main()
