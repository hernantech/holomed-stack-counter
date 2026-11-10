"""chain_count_oracle.py — test chain_count on PERFECT landmarks: per-tool landmarks derived from the lightbox instance masks (known tool count),
flattened (tool identity dropped), optionally with a fraction of tips / rings removed to simulate occlusion. Logic test, not a model test."""
import json,glob,os,sys,random,numpy as np,cv2
sys.path.insert(0,os.path.dirname(__file__))
from derive_landmarks_from_masks import decode, landmarks_all
from chain_count import count_island
root=sys.argv[1]; drop_tip=float(sys.argv[2]) if len(sys.argv)>2 else 0.0; drop_ring=float(sys.argv[3]) if len(sys.argv)>3 else 0.0
random.seed(0); errs=[]; flags=0; rows=[]
for rp in sorted(glob.glob(os.path.join(root,"records","*.json")))[::4]:
    name=os.path.basename(rp)[:-5]; rec=json.load(open(rp)); img=cv2.imread(os.path.join(root,"images",name)); H,W=img.shape[:2]
    masks=decode(rec,H,W); per_tool=landmarks_all(masks); truth=len(masks)
    # group tools into islands by mask connectivity (touching masks = one island), mirror of SAM 3 behaviour
    union=np.zeros((H,W),np.uint8)
    for m in masks: union|=m
    n_isl,lab=cv2.connectedComponents(cv2.dilate(union,np.ones((9,9),np.uint8)))
    isl_of=[int(np.bincount(lab[m>0]).argmax()) for m in masks]
    total=0.0; cnt=0; fl=False
    for k in range(1,n_isl):
        lm=[]
        for ti,boxes in enumerate(per_tool):
            if isl_of[ti]!=k: continue
            for c,b in boxes:
                if c==5 and random.random()<drop_tip: continue
                if c==0 and random.random()<drop_ring: continue
                lm.append((c,b,0.9))
        r=count_island(lm); cnt+=r["count"]; total+=r["mass"]; fl|=r["flag"]
    errs.append(cnt-truth); flags+=fl; rows.append((name,truth,cnt,round(total,1),fl))
e=np.array(errs); print(f"frames {len(e)} drop_tip {drop_tip} drop_ring {drop_ring}: exact {np.mean(e==0):.0%} ±1 {np.mean(np.abs(e)<=1):.0%} MAE {np.abs(e).mean():.2f} bias {e.mean():+.2f} flagged {flags}/{len(e)}")
for r in rows[:8]: print("  ",r)
