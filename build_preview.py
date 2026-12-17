"""Build a synchronized README reel from TerraVision's five campus models."""
from pathlib import Path
from math import sin, cos, pi
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from campus_render import models, draw
import glass_render

OUT=Path(__file__).resolve().parent/'media'
OUT.mkdir(exist_ok=True)
N=36
FPS=15
W,H=1000,320
SCENES=['academic','glass','entrance','residence','tower']
LABELS=['Academic block','Glass building','Hostel entrance','Boys’ hostel','Tower']
ORANGE='#ff822e'
MINT='#4cf1c1'

def font(n,bold=False):
    for name in (['segoeuib.ttf','DejaVuSans-Bold.ttf'] if bold else ['segoeui.ttf','DejaVuSans.ttf']):
        try:return ImageFont.truetype(name,n)
        except OSError:pass
    return ImageFont.load_default(size=n)

def camera(name,faces,t):
    # Match the perspective orbit and orthographic sweep used by the renderers.
    angle=(.30 if name=='glass' else .51)*sin((t-.5)*pi)
    if name=='glass':
        back=np.array([-sin(angle),0.,cos(angle)])
        return angle,np.array([0.,1.34,0.])+back*4.4,back
    v=np.vstack([a for a,_ in faces])
    h=v[:,1].max()
    radius=max(np.ptp(v[:,0])*1.55,h*1.83*552/320)
    back=np.array([sin(angle),0.,cos(angle)])
    return angle,np.array([0.,h*.56,0.])+radius*back,back

def diagram(name,faces,t):
    # Oblique overview of the same textured polygons with the live camera pose.
    canvas=Image.new('RGB',(444,H),'#12202a')
    pen=ImageDraw.Draw(canvas)
    _,eye,back=camera(name,faces,t)
    radius=np.linalg.norm(eye[[0,2]])
    az=.23+.18*(t-.5)
    side=np.array([cos(az),0,-sin(az)])
    up=np.array([-sin(az)*.49,.872,-cos(az)*.49])
    scale=(222 if name=='glass' else 266)/radius
    horizon=180 if name=='glass' else 146
    def project(p):
        p=np.asarray(p)
        return (round(248+scale*(p@side)),round(horizon-scale*(p@up)))
    def line(a,b,c,width=1):
        pen.line([project(a),project(b)],fill=c,width=width)
    for s in np.arange(-2,2.1,.1)*radius:
        line((s,0,-radius),(s,0,2*radius),'#21333d')
        line((-2*radius,0,s),(2*radius,0,s),'#21333d')
    if name=='glass':
        src=Image.open(glass_render.PHOTO).convert('RGB')
        parts=[(v/100,uv,src) for v,uv in glass_render.geometry()]
    else:
        parts=[(p,np.array([[0,0],[im.width,0],[im.width,im.height],[0,im.height]]),im) for p,im in faces]
    for verts,uv,im in sorted(parts,key=lambda a:a[0][:,2].mean()):
        screen=[project(p) for p in verts]
        dest=np.c_[screen,np.ones(len(screen))]
        if np.linalg.matrix_rank(dest)<3:continue
        mat=np.linalg.lstsq(dest,uv,rcond=None)[0].T.flatten()
        mask=Image.new('L',canvas.size)
        ImageDraw.Draw(mask).polygon(screen,fill=255)
        canvas.paste(im.transform(canvas.size,Image.Transform.AFFINE,mat,Image.Resampling.BILINEAR),mask=mask)
    points=[camera(name,faces,x)[1] for x in np.linspace(0,1,65)]
    pen.line([project(p) for p in points],fill='#442e24',width=6)
    pen.line([project(p) for p in points],fill=ORANGE,width=3)
    for p in points[::16]:
        x,y=project(p)
        pen.ellipse((x-4,y-4,x+4,y+4),fill=ORANGE,outline='#ffe1ad')
    horizontal=np.cross([0,1,0],back)
    corners=[eye+radius*(-.21*back+.12*i*horizontal+np.array([0,.07*j,0])) for i,j in ((1,1),(1,-1),(-1,-1),(-1,1))]
    for p in corners:line(eye,p,MINT,2)
    pen.line([project(p) for p in corners+[corners[0]]],MINT,2)
    x,y=project(eye)
    pen.ellipse((x-4,y-4,x+4,y+4),fill='white',outline=MINT)
    pen.rectangle((0,0,444,34),fill='#0a161e')
    pen.text((14,7),'Camera path',font=font(14,True),fill='#f6f8f9')
    pen.text((426,16),('ORTHOGRAPHIC' if name=='glass' else 'PERSPECTIVE'),anchor='rm',font=font(11,True),fill='#a6bdcc')
    pen.rectangle((0,287,444,320),fill='#0a161e')
    pen.line((15,303,427,303),'#3d515d',3)
    tip=15+int(t*412)
    pen.line((15,303,tip,303),ORANGE,3)
    pen.ellipse((tip-4,299,tip+4,307),fill='#fff1cf')
    return canvas

def compose(i,t,objects):
    name=SCENES[i]
    faces=objects.get(name)
    a,_,_=camera(name,faces,t)
    if name=='glass':
        left=glass_render.render(a,552,320)
    else:
        left=draw(faces,a,552,320)
    frame=Image.new('RGB',(W,H),'white')
    frame.paste(left)
    frame.paste(diagram(name,faces,t),(556,0))
    p=ImageDraw.Draw(frame)
    p.rounded_rectangle((12,12,226,45),7,fill='#102029')
    p.text((23,18),f'0{i+1} / 05',font=font(14,True),fill='#ffce70')
    p.text((86,18),LABELS[i],font=font(14,True),fill='white')
    return frame

if __name__=='__main__':
    objects=models()
    mp4=OUT/'campus-tour.mp4'
    with subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(mp4)],stdin=subprocess.PIPE) as enc:
        for i,name in enumerate(SCENES):
            print(name,flush=True)
            for j in range(N):
                frame=compose(i,j/(N-1),objects)
                enc.stdin.write(frame.tobytes())
        enc.stdin.close()
        if enc.wait():raise RuntimeError('Video encoding failed')
    subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(mp4),'-filter_complex',
        'fps=12,scale=800:256:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle',
        '-loop','0',str(OUT/'campus-tour.gif')],check=True)
