"""Photo-textured facade studies. Run python campus_render.py from TerraVision."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image
import math

ROOT=Path(__file__).resolve().parent/'campus'
OUT=ROOT/'render'
OUT.mkdir(exist_ok=True)
# Corner coordinates in reference previews, clockwise from upper left.
sizes={'academic-east':(645,430),'academic-west':(654,430),'hostel-entry':(720,405),
       'tower':(344,430),'boys-hostel':(717,430)}
@lru_cache(None)
def photo(name):
    im=Image.open(ROOT/'photos'/(name+'.jpg')).convert('RGB')
    im.thumbnail((2400,1800))
    return im

def project(src,dst):
    """Solve the eight coefficients of the plane-to-plane projective map."""
    rows=[]
    for (x,y),(u,v) in zip(src,dst):
        rows.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]])
    return np.linalg.solve(rows,np.ravel(dst))

def surface(a,b,height,source,quad,base=0):
    x,z=a; X,Z=b
    corners=np.array([[x,height,z],[X,height,Z],[X,base,Z],[x,base,z]])
    img=photo(source)
    uv=np.reshape(quad,(4,2))*np.array(img.size)/sizes[source]
    w,h=max(16,round(math.dist(a,b)*245)),max(16,round((height-base)*245))
    tex=img.transform((w,h),Image.Transform.PERSPECTIVE,project([(0,0),(w,0),(w,h),(0,h)],uv),Image.Resampling.BICUBIC)
    if source=='academic-east':
        tex=tex.point(lambda x:min(255,x*1.32))
    return corners,tex

def models():
    # x is lateral, y is height, z increases toward the front camera.
    # Rear elevations and roof geometry are unknown. Leave them open.
    west,east='academic-west','academic-east'
    academic=[
      surface((-2.35,-1.1),(-2.35,-.44),1.17,west,[139,57,205,32,206,235,138,232]),
      surface((-2.35,-.44),(-2.35,0),1,west,[251,83,326,63,326,237,251,237]),
      surface((-2.35,0),(-.77,0),1,west,[328,63,438,117,438,232,328,237]),
      surface((-.77,0),(.77,0),1,east,[199,207,279,183,277,342,215,344]),
      surface((.77,0),(2.35,0),1,east,[294,177,556,98,589,337,299,343]),
      surface((2.35,0),(2.35,-1.1),1,east,[558,99,590,126,626,330,590,337]),
      surface((-.80,.035),(-.54,.035),1.29,east,[164,162,195,153,192,228,161,233],.79),
      surface((-.80,.035),(-.54,.035),.79,east,[250,229,279,226,280,342,248,343]),
      surface((.54,.035),(.80,.035),1.29,east,[251,133,291,118,298,342,251,342]),
      surface((-.47,.19),(.47,.19),.80,east,[137,238,211,225,211,342,135,345]),
    ]
    entry='hostel-entry'
    gate=[
      surface((-1.55,-.8),(-.81,.3),1.65,entry,[127,185,233,23,188,350,112,344]),
      surface((-.81,.3),(-.32,0),1.65,entry,[235,22,321,61,305,352,189,350]),
      surface((-.32,0),(.32,0),1.65,entry,[321,43,419,38,455,353,300,353]),
      surface((.32,0),(.81,.3),1.65,entry,[420,52,505,9,569,357,456,351]),
      surface((.81,.3),(1.55,-.8),1.65,entry,[511,12,624,155,679,343,580,354]),
      surface((-.83,.46),(.83,.46),.95,entry,[216,181,531,176,568,389,191,393]),
    ]
    tower=[
      surface((-.96,-.55),(-.5,.26),2.05,'tower',[68,155,87,113,63,291,42,286]),
      surface((-.5,.26),(.03,0),2.05,'tower',[89,111,151,136,151,288,64,290]),
      surface((.03,0),(.73,.33),2.05,'tower',[155,138,213,95,235,288,154,289]),
      surface((.73,.33),(.99,-.38),2.05,'tower',[216,96,237,108,257,287,237,287]),
    ]
    hostel=[]
    for l,r,h,z,x1,x2,t1,t2,bot in [
       (-2.1,-1.63,1.57,.2,27,95,116,156,357),
       (-1.63,-.85,1.33,0,97,222,157,158,361),
       (-.85,.85,1.09,-.17,223,500,201,199,360),
       (.85,1.63,1.33,0,501,626,164,164,364),
       (1.63,2.1,1.57,.2,626,694,131,131,366)]:
        hostel.append(surface((l,z),(r,z),h,'boys-hostel',[x1,t1,x2,t2,x2,bot,x1,bot]))
    for i in range(4):
        left,right=hostel[i][0],hostel[i+1][0]
        x,z1,z2=left[1,0],left[1,2],right[0,2]
        wall=np.array([[x,max(left[1,1],right[0,1]),z1],[x,max(left[1,1],right[0,1]),z2],[x,0,z2],[x,0,z1]])
        hostel.append((wall,Image.new('RGB',(16,16),(145,134,120))))
    hostel.append(surface((-.69,.35),(.69,.35),.56,'boys-hostel',[252,278,469,280,469,361,252,361]))
    return {'academic':academic,'entrance':gate,'tower':tower,'residence':hostel}

def export(name,faces):
    lines=['mtllib '+name+'.mtl','vt 0 1','vt 1 1','vt 1 0','vt 0 0']
    materials=[]
    for i,(verts,tex) in enumerate(faces):
        label=f'{name}_{i}'
        tex.save(OUT/(label+'.jpg'),quality=94)
        materials.extend(['newmtl '+label,'Kd 1 1 1','map_Kd '+label+'.jpg'])
        lines.extend('v %f %f %f'%tuple(v) for v in verts)
        lines.extend(['usemtl '+label,'f '+' '.join(f'{4*i+j}/{j}' for j in [4,3,2,1])])
    (OUT/(name+'.obj')).write_text('\n'.join(lines)+'\n')
    (OUT/(name+'.mtl')).write_text('\n'.join(materials)+'\n')

def draw(faces,yaw,W,H):
    # Analytic plane intersections with a depth buffer for every camera pixel.
    vertices=np.vstack([v for v,_ in faces])
    width=np.ptp(vertices[:,0]);height=vertices[:,1].max()
    d=max(width*1.55,height*1.83*W/H)
    f=1.22*W
    eye=np.array([d*math.sin(yaw),height*.56,d*math.cos(yaw)])
    right=np.array([math.cos(yaw),0,-math.sin(yaw)])
    back=np.cross(right,[0,1,0])
    yy,xx=np.mgrid[:H,:W]
    depth=np.full((H,W),np.inf)
    rgb=np.zeros((H,W,3),np.uint8)
    rgb[:]=np.linspace([195,218,232],[249,248,237],H)[:,None,:]
    ground=yy>=H*.5
    rgb[ground]=np.array([203,209,193])
    dist=eye[1]*f/np.maximum(yy-H*.5,1)
    gx=eye[0]+dist*((xx-W*.5)/f*right[0]-back[0])
    gz=eye[2]+dist*((xx-W*.5)/f*right[2]-back[2])
    rgb[ground&((np.abs(gx)<width*.56)&(np.abs(gz)<1.35))]=[180,189,175]
    rgb[ground&(gz>.56)&(gz<1.22)]=[213,209,198]
    for pts,tex in faces:
        delta=pts-eye
        forward=-delta@back
        screen=np.stack([W*.5+f*(delta@right)/forward,H*.5-f*delta[:,1]/forward],1)
        l,t=np.maximum(np.floor(screen.min(0)).astype(int),0)
        r,b=np.minimum(np.ceil(screen.max(0)).astype(int),(W,H))
        if r<=l or b<=t:continue
        box=np.s_[t:b,l:r]
        x,y=xx[box]+.5,yy[box]+.5
        normal=np.cross(pts[1]-pts[0],pts[3]-pts[0])
        if (eye-pts[0])@normal>=0:continue
        denom=(x-W*.5)/f*(right@normal)-back@normal
        z=((pts[0]-eye)@normal)/np.where(abs(denom)>1e-9,denom,1e-9)
        a,b1,c,e,g,h,j,k=project(screen,[(0,0),(1,0),(1,1),(0,1)])
        u=(a*x+b1*y+c)/(j*x+k*y+1)
        v=(e*x+g*y+h)/(j*x+k*y+1)
        hit=(u>=0)&(u<1)&(v>=0)&(v<1)&(z>0)&(z<depth[box])
        rgb[box][hit]=np.asarray(tex)[(v[hit]*tex.height).astype(int),(u[hit]*tex.width).astype(int)]
        depth[box][hit]=z[hit]
    return Image.fromarray(rgb)

def main():
    objects=models()
    for name,faces in objects.items():
        export(name,faces)
        draw(faces,-.36,1440,810).resize((960,540),Image.Resampling.LANCZOS).save(OUT/(name+'.png'))
    from glass_render import main as render_glass
    render_glass()
    print('Exported five textured meshes',flush=True)
    for name,faces in objects.items():
        frames=[draw(faces,angle,640,360) for angle in np.linspace(-.52,.52,21)]
        frames[0].save(OUT/(name+'.gif'),save_all=True,append_images=frames[1:]+frames[-2:0:-1],duration=95,loop=0)
        print(name,flush=True)

if __name__=='__main__':
    main()
