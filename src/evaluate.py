"""Evaluate a config on synthetic records: Dice/IoU/Precision/Recall, per-frame mean, per-record mean, pooled.
Usage (from anywhere; default paths are relative to the repository root):
  python src/evaluate.py --split val
  python src/evaluate.py --config configs/final.json --split val --data /path/to/rec --out analysis/eval_x.csv
"""
import sys, os, json, argparse, numpy as np, pandas as pd, tifffile
from multiprocessing import Pool
sys.path.insert(0,os.path.dirname(__file__))
import segment as S
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),'..'))
def work(a):
    rid,cfgp,data,step,pred=a; cfg=json.load(open(cfgp)) if pred is None else None
    st=tifffile.imread(f'{data}/{rid}/stack.tif'); gt=tifffile.imread(f'{data}/{rid}/mask.tif'); rows=[]
    pm=tifffile.imread(f'{pred}/{rid}/mask.tif') if pred else None
    for i in range(0,len(st),step):
        m=S.segment_frame(st[i],cfg)[0] if pred is None else pm[i]; tp,fp,fn=S.confusion(m,gt[i]); rows.append(dict(id=rid,frame=i,tp=tp,fp=fp,fn=fn,**S.scores(tp,fp,fn)))
    return rows
def summarize(df):
    pf=df[['dice','iou','precision','recall']].mean()
    pr=df.groupby('id')[['dice','iou','precision','recall']].mean().mean()
    tp,fp,fn=df.tp.sum(),df.fp.sum(),df.fn.sum(); pool=S.scores(tp,fp,fn)
    return pd.DataFrame({'per_frame_mean':pf,'per_record_mean':pr,'pooled':pd.Series(pool)}).T
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--config',default=os.path.join(ROOT,'configs','final.json')); ap.add_argument('--pred_dir',default=None,help='score saved predictions (<pred_dir>/<id>/mask.tif) instead of running the algorithm'); ap.add_argument('--split',default='val'); ap.add_argument('--split_file',default=os.path.join(ROOT,'configs','split.json'))
    ap.add_argument('--data',default=os.path.join(ROOT,'data','rec')); ap.add_argument('--step',type=int,default=1); ap.add_argument('--out',default=None); ap.add_argument('--workers',type=int,default=8)
    a=ap.parse_args(); sp=json.load(open(a.split_file))
    ids=sp['train']+sp['val'] if a.split=='all' else sp[a.split]
    with Pool(a.workers) as p: rows=sum(p.map(work,[(r,a.config,a.data,a.step,a.pred_dir) for r in ids]),[])
    df=pd.DataFrame(rows); print(f'{a.config} split={a.split} records={len(ids)} frames={len(df)}'); print(summarize(df).round(4).to_string())
    if a.out: df.to_csv(a.out,index=False)
