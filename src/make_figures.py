"""Overview + example overlays. python src/make_figures.py"""
import sys,os,json,numpy as np,tifffile,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from skimage import segmentation
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import segment as S
cfg=json.load(open('configs/final.json')); sp=json.load(open('configs/split.json')); ix=pd.read_csv('data/synth/index.csv').set_index('id')
os.makedirs('figures',exist_ok=True); os.makedirs('examples',exist_ok=True)
def stretch(f): lo,hi=np.percentile(f,[1,99.8]); return np.clip((f-lo)/(hi-lo),0,1)
def overlay(f,m,colour=(1,0.1,0.1)):
    rgb=np.stack([stretch(f)]*3,-1); b=segmentation.find_boundaries(m,mode='inner'); rgb[b]=colour; return rgb
val=ix.loc[sp['val']]
pick=[]
for snr in (6,12,20):
    for den in (20,60):
        c=val[(val.cell_snr==snr)&(val.cell_density==den)]
        if len(c): pick.append(c.index[0])
fr=12; sl=(slice(0,320),slice(0,320))
fig,ax=plt.subplots(len(pick),3,figsize=(13,4.3*len(pick)))
for r,rid in enumerate(pick):
    st=tifffile.imread(f'data/rec/{rid}/stack.tif'); gt=tifffile.imread(f'data/rec/{rid}/mask.tif')[fr].astype(bool); f=st[fr].astype(np.float32)
    m=S.segment_frame(f,cfg)[0]; tp,fp,fn=S.confusion(m,gt); sc=S.scores(tp,fp,fn)
    ax[r,0].imshow(stretch(f)[sl],cmap='gray'); ax[r,0].set_title(f'{rid} raw (SNR cell {ix.loc[rid,"cell_snr"]}, density {ix.loc[rid,"cell_density"]}, {ix.loc[rid,"camera_regime"]})',fontsize=9)
    ax[r,1].imshow(gt[sl],cmap='gray'); ax[r,1].set_title('ground truth mask',fontsize=9)
    ov=np.zeros(f.shape+(3,)); ov[gt&m]=[1,1,1]; ov[m&~gt]=[1,0.15,0.15]; ov[gt&~m]=[0.2,0.5,1]
    ax[r,2].imshow(ov[sl]); ax[r,2].set_title('prediction: white=TP red=FP blue=FN  Dice %.3f P %.3f R %.3f'%(sc['dice'],sc['precision'],sc['recall']),fontsize=9)
    for a in ax[r]: a.axis('off')
    fig2,a2=plt.subplots(1,2,figsize=(14,7)); a2[0].imshow(stretch(f),cmap='gray'); a2[1].imshow(overlay(f,m)); a2[0].set_title(f'{rid} frame {fr} raw'); a2[1].set_title('prediction contour (val) Dice %.3f'%sc['dice'])
    for a in a2: a.axis('off')
    fig2.tight_layout(); fig2.savefig(f'examples/val_{rid}_frame{fr}.png',dpi=70); plt.close(fig2)
fig.suptitle('Track A, final method, validation records (crop 320x320 of frame %d)'%fr,y=1.0); fig.tight_layout(); fig.savefig('figures/overview.png',dpi=60); plt.close(fig)
# real data
real=tifffile.imread('data/real/motility_assay_sequence_01.tif'); pm=tifffile.imread('outputs_real/motility_assay_sequence_01/mask.tif')
for i in (0,10,25):
    fig,a=plt.subplots(1,2,figsize=(14,7)); a[0].imshow(stretch(real[i].astype(np.float32)),cmap='gray'); a[1].imshow(overlay(real[i].astype(np.float32),pm[i].astype(bool),(1,0.1,0.1)))
    a[0].set_title(f'real sequence frame {i} (raw)'); a[1].set_title('prediction contour'); [x.axis('off') for x in a]; fig.tight_layout(); fig.savefig(f'examples/real_frame{i:02d}.png',dpi=70); plt.close(fig)
print(pick)
