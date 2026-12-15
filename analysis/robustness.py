"""Stress test of the FROZEN final config on val records with synthetic perturbations of the images (GT unchanged)."""
import sys,os,json,numpy as np,tifffile,cv2,pandas as pd; sys.path.insert(0,'src')
from multiprocessing import Pool
import segment as S
cfg=json.load(open('configs/final.json')); sp=json.load(open('configs/split.json'))
def pert(name,f,rng):
    f=f.astype(np.float32)
    if name=='none': return f
    if name=='gain x2 + offset +300': return f*2+300
    if name=='gain x0.5': return f*0.5
    if name=='extra noise +50% sigma': 
        s=S.noise_sigma(f); return f+rng.normal(0,0.5*s,f.shape).astype(np.float32)
    if name=='extra noise +100% sigma':
        s=S.noise_sigma(f); return f+rng.normal(0,1.0*s,f.shape).astype(np.float32)
    if name=='extra blur sigma=1px': return cv2.GaussianBlur(f,(0,0),1.0)
    if name=='linear bg gradient': 
        yy,xx=np.mgrid[0:512,0:512]; return f+ (xx/511.0-0.5)*0.4*np.median(f)
    if name=='flip+transpose': return f.T[::-1].copy()
PN=['none','gain x2 + offset +300','gain x0.5','extra noise +50% sigma','extra noise +100% sigma','extra blur sigma=1px','linear bg gradient','flip+transpose']
def w(rid):
    st=tifffile.imread(f'data/rec/{rid}/stack.tif'); gt=tifffile.imread(f'data/rec/{rid}/mask.tif'); rng=np.random.default_rng(0); out=[]
    for pn in PN:
        for i in range(0,30,3):
            g=gt[i]; 
            if pn=='flip+transpose': g=g.T[::-1]
            m=S.segment_frame(pert(pn,st[i],rng),cfg)[0]; tp,fp,fn=S.confusion(m,g); out.append(dict(pert=pn,id=rid,**S.scores(tp,fp,fn)))
    return out
if __name__=='__main__':
    with Pool(8) as p: rows=sum(p.map(w,sp['val']),[])
    d=pd.DataFrame(rows).groupby('pert',sort=False)[['dice','iou','precision','recall']].mean().round(4); print(d.to_string()); d.to_csv('analysis/robustness.csv')
