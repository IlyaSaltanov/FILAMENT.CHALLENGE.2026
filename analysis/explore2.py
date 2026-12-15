import sys; sys.path.insert(0,'analysis'); sys.path.insert(0,'src')
from explore import *
def run2(sc,p,i):
    z=np.asarray(Z[i],np.float32); gz=np.asarray(GZ[i],np.float32); g=GT[i].astype(bool)
    v=z[z>p['tmin']]; A=np.percentile(v,p['q']) if v.size>50 else p['tmin']/p['alpha']; T=max(p['tmin'],p['alpha']*A)
    sk=cl(z>T,p.get('min_len',10)); pred=cv2.dilate(sk.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*p.get('r',2)+1,)*2)).astype(bool)
    if 'beta' in p:
        vg=gz[gz>p['tmin_g']]; Ag=np.percentile(vg,p['qg']) if vg.size>50 else 0
        pred&=gz>p['beta']*Ag
    if sc=='decomp':
        from scipy.ndimage import distance_transform_edt as edt
        dg=edt(~g); dp=edt(~pred)
        fp=pred&~g; fn=g&~pred
        return np.array([ (pred&g).sum(), (fp&(dg<=3)).sum(), (fp&(dg>3)).sum(), (fn&(dp<=3)).sum(), (fn&(dp>3)).sum() ])
    tp,fp,fn=S.confusion(pred,g); return tp,fp,fn
import explore
def job2(a):
    sc,p=a; return sc,p,np.array([run2(sc,p,i) for i in range(len(GT))])
def go2(cases):
    with Pool(8) as pl: res=pl.map(job2,cases,chunksize=1)
    rows=[]
    for sc,p,o in res:
        tp,fp,fn=o[:,0],o[:,1],o[:,2]; d=2*tp/np.maximum(2*tp+fp+fn,1); rows.append((d.mean(),(tp/np.maximum(tp+fp,1)).mean(),(tp/np.maximum(tp+fn,1)).mean(),sc,p))
    return sorted(rows,key=lambda r:-r[0])
if __name__=='__main__':
    base=dict(tmin=12,q=75,alpha=0.5)
    w=sys.argv[1]
    if w=='decomp':
        sc,p,o=job2(('decomp',base)); t=o.sum(0); print('TP %d | FP near GT(<=3px) %d | FP far %d | FN near pred %d | FN far %d'%tuple(t)); print('fractions of GT px: ',(t/(t[0]+t[3]+t[4])).round(3))
    if w=='gz':
        show(go2([('x',dict(base,beta=b,tmin_g=tg,qg=q)) for b in [0.1,0.2,0.3,0.4] for tg in [6] for q in [75]]),8)
    if w=='r':
        show(go2([('x',dict(base,r=r,min_len=ml)) for r in [1,2,3] for ml in [6,10,14,20]]),8)
    if w=='gz2':
        show(go2([('x',dict(base,beta=b,tmin_g=tg,qg=q)) for b in [0.4,0.5,0.6,0.7] for tg in [4,8] for q in [60,75,90]]),10)
    if w=='maps2':
        for name in ['z_l2','z_l3','z_l3w25','z_l2w25','z_l3_4']:
            globals()['Z']=np.load(f'cache/{name}.npy',mmap_mode='r')
            r=go2([('x',dict(base,tmin=tm,alpha=al,beta=0.4,tmin_g=8,qg=75)) for tm in [10,12] for al in [0.3,0.4,0.5]]); print(name); show(r,2)
