"""Tune the adaptive-threshold variant (3 parameters) on TRAIN records only. Writes configs/<name>.json"""
import sys, os, json, itertools, numpy as np, pandas as pd, tifffile
from multiprocessing import Pool
sys.path.insert(0,os.path.dirname(__file__))
import segment as S
from variants import VARIANTS
R='data/rec'; VN=sys.argv[1] if len(sys.argv)>1 else 'v4_oriented_adaptive'; STEP=5
BASE=dict(q=75,qg=75,tmin_g=8,min_len=10,radius=2,sig_g=1.5)
TM=[3,4,6,8] if VARIANTS[VN]['method']=='sato' else [8,10,12,14]
GRID=[dict(BASE,tmin=a,alpha=b,beta=c,tmin_g=g) for a,b,c,g in itertools.product(TM,[0.3,0.4,0.5],[0.0,0.3,0.4,0.5],[2,3,5])]
def work(rid):
    v=VARIANTS[VN]; st=tifffile.imread(f'{R}/{rid}/stack.tif'); gt=tifffile.imread(f'{R}/{rid}/mask.tif'); idx=list(range(2,30,STEP))
    res=np.zeros((len(GRID),len(idx),3),np.int64)
    for j,i in enumerate(idx):
        z=S.zmap(st[i],v['method'],v['zmap']); gz=S.zmap(st[i],'gauss',dict(sig=1.5,sigma_bg=v['zmap']['sigma_bg'])); g=gt[i].astype(bool)
        for k,p in enumerate(GRID): res[k,j]=S.confusion(S.adaptive_mask(z,gz,p),g)
    return res
if __name__=='__main__':
    split=json.load(open('configs/split.json'))
    with Pool(8) as p: C=np.stack(p.map(work,split['train']))
    tp,fp,fn=C[...,0],C[...,1],C[...,2]; dice=(2*tp/np.maximum(2*tp+fp+fn,1)); score=dice.mean((0,2)); k=int(score.argmax())
    pd.DataFrame([dict(**p,dice=float(s)) for p,s in zip(GRID,score)]).sort_values('dice',ascending=False).to_csv(f'analysis/tune_{VN}.csv',index=False)
    print(pd.DataFrame([dict(tmin=p['tmin'],alpha=p['alpha'],beta=p['beta'],dice=round(float(s),4)) for p,s in zip(GRID,score)]).sort_values('dice',ascending=False).head(8).to_string())
    cfg=dict(name=VN,method=VARIANTS[VN]['method'],zmap=VARIANTS[VN]['zmap'],post='adaptive',bin=GRID[k],train_dice_per_frame=float(score[k]),tuned_on='train records only, frames 2,7,12,17,22,27')
    json.dump(cfg,open(f'configs/{VN}.json','w'),indent=1); print('BEST',GRID[k],score[k])
