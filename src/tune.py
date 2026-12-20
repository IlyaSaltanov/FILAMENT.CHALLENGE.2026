"""Tune binarisation parameters of a variant on TRAIN records only (val is never touched here)."""
import sys, os, json, argparse, itertools, numpy as np, pandas as pd, tifffile
from multiprocessing import Pool
sys.path.insert(0,os.path.dirname(__file__))
import segment as S
from variants import VARIANTS
R='data/rec'
T_HIGH=[12,15,20,25,30,40,50,60]; T_LOW=[8,10,12,15,20,25,30,40]
MODES=[('region',{'dilate':0}),('region',{'dilate':1}),('centreline',{'radius':2})]
def grid():
    g=[]
    global T_HIGH,T_LOW
    if os.environ.get('GRID')=='sato': T_HIGH=[3,4,5,6,8,10,14,20]; T_LOW=[1.5,2,3,4,5,6,8,10]
    for post,extra in MODES:
        for hi,lo in itertools.product(T_HIGH,T_LOW):
            if lo<=hi: g.append((post,dict(t_high=hi,t_low=lo,**extra)))
    return g
def work(args):
    rid,vname,step=args
    v=VARIANTS[vname]; st=tifffile.imread(f'{R}/{rid}/stack.tif'); gt=tifffile.imread(f'{R}/{rid}/mask.tif')
    idx=list(range(2,30,step)); G=grid(); res=np.zeros((len(G),len(idx),3),np.int64)
    for j,i in enumerate(idx):
        z=S.zmap(st[i],v['method'],v.get('zmap')); g=gt[i].astype(bool)
        for k,(post,b) in enumerate(G):
            m=(S.centreline_mask if post=='centreline' else S.binarise)(z,b); res[k,j]=S.confusion(m,g)
    return rid,res
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--variants',nargs='+',required=True); ap.add_argument('--step',type=int,default=5); ap.add_argument('--split',default='configs/split.json')
    a=ap.parse_args(); split=json.load(open(a.split))
    for vn in a.variants:
        with Pool(8) as p: out=p.map(work,[(r,vn,a.step) for r in split['train']])
        G=grid(); C=np.stack([o[1] for o in out])           # rec x grid x frame x 3
        tp,fp,fn=C[...,0],C[...,1],C[...,2]; dice=2*tp/np.maximum(2*tp+fp+fn,1)   # rec x grid x frame
        np.save(f'analysis/tune_{vn}_rec_dice.npy',dice)
        score=dice.mean((0,2)); k=int(score.argmax()); post,b=G[k]
        rows=[dict(post=po,**bb,dice=float(s)) for (po,bb),s in zip(G,score)]
        pd.DataFrame(rows).to_csv(f'analysis/tune_{vn}.csv',index=False)
        cfg=dict(name=vn,method=VARIANTS[vn]['method'],zmap=VARIANTS[vn].get('zmap',{}),post=post,bin=b,train_dice_per_frame=float(score[k]),tuned_on='train records only (frames %s)'%list(range(2,30,a.step)))
        json.dump(cfg,open(f'configs/{vn}.json','w'),indent=1)
        top=sorted(rows,key=lambda r:-r['dice'])[:3]
        print(vn,'best',post,b,'train dice %.4f'%score[k]); print('  top3',[(r['post'],r['t_high'],r['t_low'],r.get('dilate',r.get('radius')),round(r['dice'],4)) for r in top],flush=True)
