import sys,json,numpy as np,tifffile,pandas as pd; sys.path.insert(0,'src')
from scipy import ndimage as ndi
import segment as S
cfg=json.load(open('configs/final.json')); b=cfg['bin']
def info(st,fr=range(0,30,3)):
    rows=[]
    for i in fr:
        f=st[i]; z=S.zmap(f,'oriented',cfg['zmap']); T=S.amplitude_threshold(z,b['tmin'],b['q'],b['alpha']); m=S.segment_frame(f,cfg)[0]
        lab,n=ndi.label(m,np.ones((3,3))); ar=ndi.sum(m,lab,range(1,n+1)) if n else np.array([0])
        rows.append(dict(T=T,A75=T/b['alpha'] if T>b['tmin'] else np.nan,n_comp=n,fg=m.mean(),median_area=np.median(ar),noise_white=S.noise_sigma(f.astype(np.float32)),n_cand_above_tmin=ndi.label(z>b['tmin'])[1]))
    return pd.DataFrame(rows).mean().round(3)
real=tifffile.imread('data/real/motility_assay_sequence_01.tif')
out={'real':info(real)}
ix=pd.read_csv('data/synth/index.csv').set_index('id')
for rid in ['S0014','S0051','S0059','S0065','S0003','S0018']: out[f'{rid} (snr{ix.loc[rid,"cell_snr"]},den{ix.loc[rid,"cell_density"]},{ix.loc[rid,"camera_regime"]})']=info(tifffile.imread(f'data/rec/{rid}/stack.tif'))
print(pd.DataFrame(out).to_string())
gt=tifffile.imread('data/rec/S0014/mask.tif'); 
lab,n=ndi.label(gt[12]); print('GT comps frame 12 S0014',n,'median area',np.median(ndi.sum(gt[12],lab,range(1,n+1))))
