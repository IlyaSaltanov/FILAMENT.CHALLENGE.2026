import sys,os,json,itertools,numpy as np,cv2; sys.path.insert(0,'src')
from multiprocessing import Pool
from skimage import morphology, filters
from scipy import ndimage as ndi
import segment as S
Z=np.load('cache/z.npy',mmap_mode='r'); ZA=np.load('cache/za.npy',mmap_mode='r'); GZ=np.load('cache/gz.npy',mmap_mode='r'); GT=np.load('cache/gt.npy',mmap_mode='r')
K=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
def cl(m,min_len=10):
    sk=morphology.skeletonize(m); lab,n=ndi.label(sk,np.ones((3,3)))
    if n:
        sz=ndi.sum(sk,lab,np.arange(1,n+1)); sk=np.concatenate([[False],sz>=min_len])[lab]
    return sk
def run(sc,p,i):
    z=np.asarray(Z[i],np.float32); za=np.asarray(ZA[i],np.float32); gz=np.asarray(GZ[i],np.float32); g=GT[i].astype(bool)
    base=za if sc.startswith('A') else z
    if 'adapt' in sc:
        tmin=p['tmin']; v=base[base>tmin]; A=np.percentile(v,p['q']) if v.size>50 else tmin/p['alpha']
        T=max(tmin,p['alpha']*A)
    else: T=p['T']
    m=base>T if 'hyst' not in sc else filters.apply_hysteresis_threshold(base,p['lo']*T,T)
    sk=cl(m); pred=cv2.dilate(sk.astype(np.uint8),K).astype(bool)
    if 'gz' in sc: pred&=gz>p['tg']
    tp,fp,fn=S.confusion(pred,g); return tp,fp,fn
def job(a):
    sc,p=a; out=[run(sc,p,i) for i in range(len(GT))]; return sc,p,np.array(out)
def go(cases):
    with Pool(8) as pl: res=pl.map(job,cases,chunksize=1)
    rows=[]
    for sc,p,o in res:
        tp,fp,fn=o[:,0],o[:,1],o[:,2]; d=2*tp/np.maximum(2*tp+fp+fn,1); pr=tp/np.maximum(tp+fp,1); rc=tp/np.maximum(tp+fn,1)
        rows.append((d.mean(),pr.mean(),rc.mean(),sc,p))
    return sorted(rows,key=lambda r:-r[0])
def show(rows,n=5):
    for r in rows[:n]: print('  dice %.4f P %.3f R %.3f'%r[:3],r[3],r[4])
if __name__=='__main__':
    which=sys.argv[1]
    if which=='a':
        print('plain z'); show(go([('Z',dict(T=t)) for t in [10,12,15,18,22]]))
        print('plain aniso'); show(go([('A',dict(T=t)) for t in [8,10,12,15,18,22]]))
        print('hyst aniso'); show(go([('A_hyst',dict(T=t,lo=l)) for t in [12,15,20] for l in [0.4,0.6,0.8]]))
    if which=='b':
        print('adaptive z'); show(go([('Z_adapt',dict(tmin=tm,q=q,alpha=al)) for tm in [8,12] for q in [50,75] for al in [0.2,0.3,0.4,0.5]]),6)
        print('adaptive aniso'); show(go([('A_adapt',dict(tmin=tm,q=q,alpha=al)) for tm in [8,12] for q in [50,75] for al in [0.2,0.3,0.4,0.5]]),6)
    if which=='c':
        print('z + gz'); show(go([('Z_gz',dict(T=t,tg=tg)) for t in [12,15,18] for tg in [1,2,3,4,6]]),6)
        print('aniso + gz'); show(go([('A_gz',dict(T=t,tg=tg)) for t in [10,12,15] for tg in [1,2,3,4,6]]),6)
    if which=='d':
        print('adaptive z ext'); show(go([('Z_adapt',dict(tmin=tm,q=q,alpha=al)) for tm in [8,12,16] for q in [60,75,90] for al in [0.5,0.6,0.7,0.8,1.0]]),8)
