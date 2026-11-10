"""normals_batch.py — Marigold normals (prs-eth/marigold-normals-v1-1, fp16, MPS) over a folder of images -> same-named PNGs of normals (xyz -> rgb).
usage: python3 normals_batch.py <in_dir> <out_dir> [--res 768] [--steps 4]   (black-outside island crops keep black: normals there are ignored)"""
import argparse,glob,os,time,cv2,numpy as np,torch
from diffusers import MarigoldNormalsPipeline
from PIL import Image
ap=argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("--res",type=int,default=768); ap.add_argument("--steps",type=int,default=4); a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)
pipe=MarigoldNormalsPipeline.from_pretrained("prs-eth/marigold-normals-v1-1",variant="fp16",torch_dtype=torch.float16).to("mps"); pipe.set_progress_bar_config(disable=True)
files=sorted(f for f in glob.glob(os.path.join(a.inp,"*")) if f.lower().endswith((".jpg",".png"))); t0=time.time()
for i,f in enumerate(files):
    o=os.path.join(a.out,os.path.splitext(os.path.basename(f))[0]+".png")
    if os.path.exists(o): continue
    img=cv2.imread(f); out=pipe(Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)),num_inference_steps=a.steps,ensemble_size=1,processing_resolution=a.res)
    n=out.prediction[0]; n=np.asarray(n) if not hasattr(n,"cpu") else n.cpu().numpy()
    if n.ndim==3 and n.shape[0]==3: n=n.transpose(1,2,0)
    vis=((n+1)/2*255).clip(0,255).astype(np.uint8); vis=cv2.resize(vis,(img.shape[1],img.shape[0])); vis=cv2.cvtColor(vis,cv2.COLOR_RGB2BGR)
    black=(img.max(2)==0); vis[black]=0        # keep the island black-out so the training unit is unchanged
    cv2.imwrite(o,vis)
    if (i+1)%20==0: print(i+1,"/",len(files),round(time.time()-t0),"s",flush=True)
print("DONE",len(files),round(time.time()-t0),"s")
