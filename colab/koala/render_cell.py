#@title Render unseen camera angles and measure PSNR
from IPython.display import Image as Preview, display
from google.colab import files
import shutil
out=Path('/content/TV_Koala');out.mkdir(exist_ok=True)
script=out/'render.py'
script.write_text('''from pathlib import Path
import os
os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'  # Only for our own fresh training checkpoint
import torch, numpy as np, json
from PIL import Image
from terravision.utils.eval_utils import eval_setup
out=Path(__file__).parent
config=max(Path('outputs/koala/nerfacto').glob('*/config.yml'),key=lambda p:p.stat().st_mtime)
_,pipeline,ckpt,step=eval_setup(config,eval_num_rays_per_chunk=8192,test_mode='val')
cams=pipeline.datamanager.eval_dataset.cameras.to('cuda')
imgs=[]; scores=[]
with torch.no_grad():
    for i in range(24):
        rgb=pipeline.model.get_outputs_for_camera(cams[i:i+1])['rgb'].clamp(0,1).cpu().numpy()
        ref=Image.open(f'/content/koala/val_{i:03d}.png')
        scores.append(float(-10*np.log10(np.mean((rgb-np.asarray(ref)/255.)**2))))
        im=Image.fromarray(np.rint(255*rgb).astype('uint8'));imgs.append(im)
        if i in [1,11,22]:
            ref.save(out/f'reference_{i}.png');im.save(out/f'render_{i}.png')
imgs[0].save(out/'koala.gif',save_all=True,append_images=imgs[1:]+imgs[-2:0:-1],duration=85,loop=0)
metrics=dict(step=int(step),checkpoint=str(ckpt),psnr_db=np.mean(scores),views=len(scores))
print(metrics);(out/'metrics.json').write_text(json.dumps(metrics,indent=2))
''')
run(py,str(script))
display(Preview(filename=str(out/'koala.gif')))
(out/'example.py').write_text(next((c for c in reversed(In) if 'parts=[' in c and 'train_num' not in c and 'script.write_text' not in c), ''))
(out/'render_cell.py').write_text(In[-1])
files.download(shutil.make_archive('/content/TV_Koala','zip',out))