"""Record-level train/val split (seeded, stratified by generation parameters).
Whole records (30 frames each) go to either train or val -> no frame leakage.
Stratification: each (density x SNR) grid cell contributes N_VAL records to val; among many seeded
random draws we pick the one whose camera-regime and speed-regime proportions are closest to the global ones."""
import json, argparse, numpy as np, pandas as pd
ap=argparse.ArgumentParser(); ap.add_argument('--index',default='data/synth/index.csv'); ap.add_argument('--out',default='configs/split.json')
ap.add_argument('--seed',type=int,default=2026); ap.add_argument('--n_val_per_cell',type=int,default=2); a=ap.parse_args()
ix=pd.read_csv(a.index); rng=np.random.default_rng(a.seed)
cells={k:g.id.tolist() for k,g in ix.groupby(['cell_density','cell_snr'])}
glob_cam=ix.camera_regime.astype(str).value_counts(normalize=True); glob_spd=ix.speed_regime.value_counts(normalize=True)
best=None
for _ in range(5000):
    val=[i for ids in cells.values() for i in rng.choice(ids,a.n_val_per_cell,replace=False)]
    s=ix[ix.id.isin(val)]
    cam=s.camera_regime.astype(str).value_counts(normalize=True).reindex(glob_cam.index).fillna(0)
    spd=s.speed_regime.value_counts(normalize=True).reindex(glob_spd.index).fillna(0)
    cost=np.abs(cam-glob_cam).sum()+np.abs(spd-glob_spd).sum()
    if best is None or cost<best[0]: best=(cost,sorted(val))
val=best[1]; train=sorted(set(ix.id)-set(val))
json.dump({'seed':a.seed,'n_val_per_cell':a.n_val_per_cell,'strata':'cell_density x cell_snr (+ balanced camera_regime/speed_regime)','train':train,'val':val},open(a.out,'w'),indent=1)
for n,ids in (('train',train),('val',val)):
    s=ix[ix.id.isin(ids)]; print(n,len(ids),dict(s.camera_regime.value_counts()),dict(s.speed_regime.value_counts()),dict(s.cell_snr.value_counts()),dict(s.cell_density.value_counts()))
