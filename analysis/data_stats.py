"""Exploratory per-record statistics of the synthetic set and the real sequence."""
import sys, glob, os, numpy as np, pandas as pd, tifffile
from scipy import ndimage as ndi
from multiprocessing import Pool
R='data/rec'
def stats(stack, mask=None):
    st=stack.astype(np.float32)
    out={}
    f=st[:5]
    bg=np.stack([ndi.gaussian_filter(x,20) for x in f])
    out['median']=float(np.median(st))
    out['bg_nonunif']=float(np.mean([ (b.std()/b.mean()) for b in bg]))   # large-scale bg variation / mean
    # noise: MAD of (frame - median3x3) restricted to low-signal pixels
    hp=f-np.stack([ndi.uniform_filter(x,5) for x in f])
    out['noise_mad']=float(1.4826*np.median(np.abs(hp-np.median(hp)))/np.sqrt(1+1/25))
    out['temporal_mean_drift']=float(st.mean((1,2))[-1]/st.mean((1,2))[0])
    if mask is not None:
        m=mask.astype(bool)
        sm=np.stack([ndi.gaussian_filter(x,1.5) for x in st[:5]])
        bgl=np.stack([ndi.median_filter(x[::2,::2],size=15) for x in st[:5]])
        bgl=np.stack([np.kron(b,np.ones((2,2)))for b in bgl])
        d=(sm-bgl)[m[:5]]
        out['fg_frac']=float(m.mean()); out['fg_contrast_med']=float(np.median(d))
        out['fg_per_frame_min']=float(m.mean((1,2)).min()); out['fg_per_frame_max']=float(m.mean((1,2)).max())
        out['contrast_over_noise']=out['fg_contrast_med']/out['noise_mad']
    return out
def one(rid):
    s=tifffile.imread(f'{R}/{rid}/stack.tif'); m=tifffile.imread(f'{R}/{rid}/mask.tif')
    d=stats(s,m); d['id']=rid; return d
if __name__=='__main__':
    ids=sorted(os.listdir(R))
    with Pool(8) as p: rows=p.map(one,ids)
    df=pd.DataFrame(rows).set_index('id'); ix=pd.read_csv('data/synth/index.csv').set_index('id')
    df=ix.join(df,rsuffix='_m'); df.to_csv('analysis/record_stats.csv')
    print(df.groupby('camera_regime')[['median','noise_mad','bg_nonunif','fg_frac','fg_contrast_med','contrast_over_noise','snr']].mean().round(4))
    print(df.groupby('cell_snr')[['fg_frac','fg_contrast_med','noise_mad','contrast_over_noise']].mean().round(4))
    print(df.groupby('cell_density')[['fg_frac','n_tracks']].mean().round(4))
    print(df[['fg_frac']].describe().round(4))
    r=tifffile.imread('data/real/motility_assay_sequence_01.tif'); print('REAL',stats(r))
