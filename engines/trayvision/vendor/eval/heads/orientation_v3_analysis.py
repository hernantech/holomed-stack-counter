"""orientation_v3_analysis.py — scores orientation_v3 islands_raw.csv against truth / placement / misses; writes islands.csv + frames.csv. python3 orientation_v3_analysis.py"""
import os,sys,numpy as np,pandas as pd
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H)
from orientation_equations import sense
from sklearn.metrics import roc_auc_score
R=H+"/results/"; T=pd.read_csv(R+"orientation_v3/islands_raw.csv",dtype={"snap":str}); I2=pd.read_csv(R+"orientation_v2/islands.csv",dtype={"snap":str})
F=pd.read_csv(R+"orientation_v2/frames.csv",dtype={"snap":str}); E=pd.read_csv(R+"orientation_v2/equation_per_frame.csv",dtype={"snap":str})
I=I2.merge(T.drop(columns=["day","state"]),on=["snap","area"]); print("joined",len(I),"/",len(T))
F=F.merge(E[["snap","est","st","flag"]],on="snap"); F["miss"]=(F.est-F.truth).abs()>1
I=I.merge(F[["snap","n_isl","miss"]],on="snap"); I["plc"]=I.placement
pd.set_option("display.width",250)
print("\n== 1 DIRECTION PEAKS (islands, by frame placement)")
print(I.groupby(["day","plc"])[["dir_pk10","dir_pk20","dir_pk30","dir_sep","ori_spread"]].agg(["mean"]).round(2).assign(n=I.groupby(["day","plc"]).size()))
print(pd.crosstab([I.day,I.plc],I.dir_pk20))
fr=I.groupby("snap").agg(pk10=("dir_pk10","max"),pk20=("dir_pk20","max"),pk30=("dir_pk30","max"),sep=("dir_sep","max"),spr=("ori_spread","max"),enc=("n_enclosed","max"),
  chk=("ori_spread",lambda s: 0)).reset_index()
chk=I.assign(c=(I.n_enclosed>=3)|((I.ori_spread>=20)&(I.coherence<0.75))).groupby("snap").c.any().rename("check")
F2=F.merge(fr,on="snap",how="left").merge(chk,on="snap",how="left").fillna({"check":False})
def cf(name,m):
    for d in (1024,1027):
        x=F2[F2.day==d]; f=m(x); print(f"  {name:28s} {d}: flagged {f.sum():3d}  catch {(f&x.miss).sum()}/{x.miss.sum()}  FA {(f&~x.miss).sum()}")
for nm,m in [("spread>=20",lambda x:x.spr>=20),("spread>=15",lambda x:x.spr>=15),("pk10>=2",lambda x:x.pk10>=2),("pk20>=2",lambda x:x.pk20>=2),("pk30>=2",lambda x:x.pk30>=2),
             ("sep>=20",lambda x:x.sep>=20),("CHECK (v2)",lambda x:x.check),("CHECK or pk20>=2",lambda x:x.check|(x.pk20>=2))]: cf(nm,m)
for d in (1024,1027):
    x=F2[F2.day==d].dropna(subset=["pk20"]); print(f"  AUC miss {d}: pk10 {roc_auc_score(x.miss,x.pk10):.2f} pk20 {roc_auc_score(x.miss,x.pk20):.2f} sep {roc_auc_score(x.miss,x.sep):.2f} spread {roc_auc_score(x.miss,x.spr):.2f} n_enclosed {roc_auc_score(x.miss,x.enc):.2f}")
x=F2[F2.placement.isin(["fanned","tumbled"])]; y=F2[F2.placement.isin(["compact","spread","rings clipped"])]
print(f"  fanned+tumbled frames flagged pk20>=2: {(x.pk20>=2).sum()}/{len(x)}  spread>=20: {(x.spr>=20).sum()}/{len(x)} | compact/spread/clipped flagged pk20: {(y.pk20>=2).sum()}/{len(y)} spread: {(y.spr>=20).sum()}/{len(y)}")
print("\n== 2 WINDING (single-island frames)")
S=I[I.n_isl==1].copy()
for c in ["wind_r15","wind_r25","def_p","def_m","def_net","rings"]:
    S[c+"/t"]=S[c]/S.truth_total
print(S.groupby(["day","plc"])[["truth_total","rings","wind_r15","wind_r25","def_p","def_m","def_net"]].mean().round(2).assign(n=S.groupby(["day","plc"]).size()))
for d in ("1024","1027",None):
    x=S if d is None else S[S.day.astype(str)==d]
    print(f"  spearman {d or 'all'}: " + "  ".join(f"{c}: truth {x[c].corr(x.truth_total,method='spearman'):.2f} rings {x[c].corr(x.rings,method='spearman'):.2f}" for c in ["wind_r15","wind_r25","def_p","def_net"]) + f"  | CoLSR rings vs truth {x.rings.corr(x.truth_total,method='spearman'):.2f}")
print(I[(I.day==1027)&I.state.isin([22,54,55])][["state","area","rings","heads","wind_r15","wind_r25","def_p","def_m","def_net","truth_total"]])
print("\n== 3 DRAPE WEAVE")
print("  weave dirs:",I.weave_deg.value_counts().head(6).to_dict(), " weave_n:",I.weave_n.value_counts().to_dict(), " drape coh median",I.weave_coh.median())
I["gold"]=pd.cut(I.gold_frac,[-1,0.05,0.15,1],labels=["<5%","5-15%",">15%"])
print(I.groupby(["day","gold"],observed=True)[["tex_col_iou","tex_frac","col_frac","tex_in_mask"]].median().round(3).assign(n=I.groupby(["day","gold"],observed=True).size()))
for a,b in [("tex_lane_frac","col_lane_frac"),("tex_lane_frac","lane_frac"),("tex_enclosed","col_enclosed"),("tex_enclosed","n_enclosed"),("col_enclosed","n_enclosed")]:
    print(f"  spearman {a} vs {b}: {I[a].corr(I[b],method='spearman'):.2f}")
fr3=I.groupby("snap")[["tex_enclosed","col_enclosed","n_enclosed","tex_lane_frac","lane_frac"]].max().reset_index(); G=F.merge(fr3,on="snap")
for d in (1024,1027):
    x=G[G.day==d]; print(f"  AUC miss {d}: "+" ".join(f"{c} {roc_auc_score(x.miss,x[c]):.2f}" for c in ["tex_enclosed","col_enclosed","n_enclosed","tex_lane_frac","lane_frac"]))
print("\n== 4 FLOW PATHS")
def sc(e,t):
    d=np.round(np.asarray(e,float))-np.asarray(t,float); return f"{np.mean(d==0):4.0%} / {np.mean(abs(d)<=1):4.0%} / {np.mean(abs(d)<=2):4.0%} / {np.mean(abs(d)):.2f}"
fl=[c for c in I.columns if c.startswith("flow_g")]
sums=I.groupby("snap")[fl+["peaks_p","st_peaks"]].sum().reset_index(); G=F.merge(sums,on="snap",how="left").fillna(0)
for d in (1024,1027):
    x=G[G.day==d]; print(f"  {d} raw frame sum (exact/±1/±2/MAE): peaks_p {sc(x.peaks_p,x.truth)} | st_peaks {sc(x.st_peaks,x.truth)} | " + " | ".join(f"{c[5:]} {sc(x[c],x.truth)}" for c in fl))
best="flow_g5_m1"
for c in fl:
    pass
x=G[G.day==1024]; best=min(fl,key=lambda c: np.mean(np.abs(np.round(x[c])-x.truth)))
print("  picked on 10-24 by MAE:",best)
print("  per placement (all frames, raw sum ±1):"); 
for (d,p),x in G.groupby(["day","placement"]): print(f"    {d} {p:14s} n={len(x):2d}  peaks_p {np.mean(abs(x.peaks_p-x.truth)<=1):4.0%}  {best} {np.mean(abs(x[best]-x.truth)<=1):4.0%}  readout {np.mean(abs(x.reading-x.truth)<=1):4.0%}  rule {np.mean(abs(x.est-x.truth)<=1):4.0%}")
for c in [best]:
    J=I.copy(); J["peaks_p"]=J[c]; J["e2"]=[sense(r)[1] for _,r in J.iterrows()]; J["e1"]=[sense(r)[1] for _,r in I.iterrows()]
    g=J.groupby("snap")[["e1","e2"]].sum().reset_index(); o=F.merge(g,on="snap",how="left").fillna(0)
    for d in (1024,1027): y=o[o.day==d]; print(f"  orientation rule {d}: peaks_p {sc(y.e1,y.truth)} | {c} in place of peaks_p {sc(y.e2,y.truth)}")
    S1=J[J.n_isl==1]; 
    print("  single-island |flow-truth|<=1 vs |peaks_p-truth|<=1 by placement:"); print(S1.assign(f=abs(S1[c]-S1.truth_total)<=1,p=abs(I.loc[S1.index,'peaks_p']-S1.truth_total)<=1).groupby(["day","plc"])[["f","p"]].mean().round(2).assign(n=S1.groupby(["day","plc"]).size()))
I.to_csv(R+"orientation_v3/islands.csv",index=False); F2.to_csv(R+"orientation_v3/frames.csv",index=False)
