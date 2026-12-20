import sys,os,json,numpy as np,tifffile; sys.path.insert(0,'src')
from multiprocessing import Pool
import segment as S
split=json.load(open('configs/split.json'))
def w(a):
    rid,i=a; st=tifffile.imread(f'data/rec/{rid}/stack.tif',key=i) if False else tifffile.imread(f'data/rec/{rid}/stack.tif')[i]
    gt=tifffile.imread(f'data/rec/{rid}/mask.tif')[i]
    f=st.astype(np.float32); z=S.zmap(st,'oriented',dict(sig_l=(5.0,))); za=S.zmap(st,'oriented',dict(sig_l=(5.0,),aniso=True)); gz=S.zmap(st,'gauss',dict(sig=1.5))
    return z.astype(np.float16),za.astype(np.float16),gz.astype(np.float16),gt
if __name__=='__main__':
    jobs=[(r,i) for r in split['train'] for i in range(2,30,5)]
    with Pool(8) as p: out=p.map(w,jobs)
    for n,k in zip(['z','za','gz','gt'],range(4)): np.save(f'cache/{n}.npy',np.stack([o[k] for o in out]))
    json.dump(jobs,open('cache/jobs.json','w')); print(len(jobs))
