import sys,os,json,numpy as np,tifffile; sys.path.insert(0,'src')
from multiprocessing import Pool
import segment as S
jobs=json.load(open('cache/jobs.json'))
V={'z_l2':dict(sig_l=(2.0,)),'z_l3w25':dict(sig_w=2.5,sig_l=(3.0,)),'z_l2w25':dict(sig_w=2.5,sig_l=(2.0,)),'z_l3_4':dict(sig_l=(3.0,4.5))}
def w(a):
    rid,i=a; st=tifffile.imread(f'data/rec/{rid}/stack.tif')[i]
    return [S.zmap(st,'oriented',p).astype(np.float16) for p in V.values()]
if __name__=='__main__':
    with Pool(8) as p: out=p.map(w,jobs,chunksize=4)
    for k,n in enumerate(V): np.save(f'cache/{n}.npy',np.stack([o[k] for o in out]))
