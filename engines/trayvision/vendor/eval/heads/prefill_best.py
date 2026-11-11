# Audit pre-fill: best detector per landmark + proven rules, on tips-down crops. Usage: prefill_best.py <queue root> [--drafts] [--cpu] [--mid-audit]. Never touches done crops or the crop after the last done.
# H141 (2026-10-31): a queue with ANY done crop is mid-audit and is refused unless --mid-audit is passed.
# hinge = e11 @0.40 + H113 R1 (not in top 30 % of the crop); ring_hole = H45 head @0.23; tip = H116 all-tips CoLSR s42 (bench pick) @0.27 (F1 pick on all of H96; R 0.91 / P 0.90), IoU>0.5 de-dup, + H115 cone rescue on the head's own boxes (>=0.05, ±15° south of a hinge with no tip); ratchet = YOLO @0.25; rings kept as already pre-filled.
import os,sys,json,subprocess,glob,cv2,math
from ultralytics import YOLO
HEADS=os.path.dirname(os.path.abspath(__file__)); L=os.path.join(HEADS,sys.argv[1]); APY="/Applications/HolomedStackCounter.app/Contents/Resources/python/bin/python3"
D=f"{HEADS}/results/h45_colsr_single_2026-10-29/deltas"
HP='narrow hinge junction where two shanks converge with dark seams, sometimes with a small etched square code'
C=[l.strip() for l in open(f"{L}/classes.txt") if l.strip()]; H,T,RH,RA=C.index('hinge'),C.index('tip'),C.index('ring_hole'),(C.index('boxlock') if 'boxlock' in C else C.index('ratchet'))
st=json.load(open(f"{L}/status.json")); imgs=sorted(glob.glob(f"{L}/images/*.jpg"))
if '--mid-audit' not in sys.argv and any(v=='done' for v in st.values()): sys.exit(f"refused: {L} has done crops, so it is mid-audit (pass --mid-audit only if Sean asked)")
YD='cpu' if '--cpu' in sys.argv else 'mps'
todo=[f for f in imgs if st.get(os.path.basename(f)[:-4]) in ('draft','draft-propagated')] if '--drafts' in sys.argv else [f for i,f in enumerate(imgs) if i>=((max([j for j,g in enumerate(imgs) if st.get(os.path.basename(g)[:-4])=='done'],default=-2))+2)]; print('todo',len(todo))
env=dict(os.environ,PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="4")
def srv(delta,thr,prompt):
    p=subprocess.Popen([APY,f"{HEADS}/hinge_server.py","--delta",delta,"--thr",str(thr),"--device","cpu","--prompt",prompt],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,env=env)
    l=p.stdout.readline()
    while l and not l.startswith("{"): l=p.stdout.readline()
    return p
def ask(p,f): p.stdin.write(f+"\n"); p.stdin.flush(); return json.loads(p.stdout.readline()).get("boxes",[])
def iou(a,b):
    i=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1])); return i/max(1e-6,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i)
def nms(B):
    k=[]
    for b in sorted(B,key=lambda b:-b[4]):
        if not any(iou(b,o)>0.5 for o in k): k.append(b)
    return k
Z=f"{HEADS}/results/h96_feature_bakeoff_2026-10-30/zeroshot_empty_delta.pth"; RM=C.index("ring_metal"); pm=srv(Z,0.25,"circular scissor handle"); ph=srv(f"{D}/hinge_delta_e11.pth",0.40,HP); pr=srv(f"{D}/ring_hole_delta_e11.pth",0.23,"finger hole"); m=YOLO(f"{HEADS}/results/lm_v4c/best.pt")
THR_TIP=0.27; pt=srv(f"{HEADS}/results/h116_tip_type_colsr_2026-10-30/deltas/h116_tip_combined_s42_delta_e11.pth",0.05,"pointed jaw tip at the end of a surgical clamp")
fmt=lambda c,b,w,h:f"{c} {(b[0]+b[2])/2/w:.6f} {(b[1]+b[3])/2/h:.6f} {(b[2]-b[0])/w:.6f} {(b[3]-b[1])/h:.6f}"
for f in todo:
    s=os.path.basename(f)[:-4]; w,h=cv2.imread(f).shape[1::-1]
    keep=[l.strip() for l in open(f"{L}/labels/{s}.txt") if l.strip() and int(l.split()[0]) not in (H,T,RH,RA,RM)]
    hg=[b for b in ask(ph,f) if (b[1]+b[3])/2>0.30*h]
    r=m.predict(f,conf=0.05,imgsz=1280,device=YD,verbose=False)[0]; yb=[(int(b.cls),float(b.conf),b.xyxy[0].tolist()) for b in r.boxes]
    tb=nms(ask(pt,f)); tips=[b[:4] for b in tb if b[4]>=THR_TIP]; low=[(5,b[4],b[:4]) for b in tb if b[4]<THR_TIP]
    c=lambda b:((b[0]+b[2])/2,(b[1]+b[3])/2); res=0
    def south(hb,t,ang=15,L_=0.6*h):
        hx,hy=c(hb); tx,ty=c(t); dy=ty-hy; dx=tx-hx
        return 0<dy<L_ and abs(math.degrees(math.atan2(dx,dy)))<ang
    free=[b for b in hg if not any(south(b,t) for t in tips)]
    for x in low:
        m_=[b for b in free if south(b,x[2])]
        if m_: free.remove(min(m_,key=lambda b:abs(c(x[2])[1]-c(b)[1]))); tips.append(x[2]); res+=1
    lines=keep+[fmt(RM,b,w,h) for b in ask(pm,f) if (b[2]-b[0])*(b[3]-b[1])<0.25*w*h]+[fmt(H,b,w,h) for b in hg]+[fmt(T,b,w,h) for b in tips]+[fmt(RA,x[2],w,h) for x in yb if x[0]==4 and x[1]>=0.25]+[fmt(RH,b,w,h) for b in ask(pr,f)]
    open(f"{L}/labels/{s}.txt","w").write("\n".join(lines)+"\n"); print(s[:24],'hinge',len(hg),'tip',len(tips),'rescued',res,flush=True)
for p in (ph,pr,pm,pt): p.stdin.close(); p.wait(timeout=30)
