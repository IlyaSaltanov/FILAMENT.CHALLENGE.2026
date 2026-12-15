import subprocess,json,io,pandas as pd,numpy as np
V=[('v1_gauss','V1 Gaussian + fixed threshold'),('v2_sato','V2 Sato ridge (multi-scale) + fixed hysteresis'),('v3_oriented','V3 oriented line filter (sl=5) + fixed threshold'),('v3c_oriented_l3','V3c oriented line filter (sl=3) + fixed threshold'),
   ('v5_sato_adaptive','V5 Sato + adaptive threshold + trim'),('v4a_no_trim','V4a oriented (sl=3) + adaptive threshold, no tip trim'),('v4_white_noise','V4w oriented + adaptive + trim, white-noise sigma'),('final','V4 FINAL: oriented (sl=3) + adaptive + trim, response-MAD noise')]
rows=[]
import sys; sys.path.insert(0,'src'); import evaluate as E
from multiprocessing import Pool
for c,name in V:
    r={'variant':name}
    for s in ('train','val'):
        subprocess.run(['.venv/bin/python','src/evaluate.py','--config',f'configs/{c}.json','--split',s,'--out',f'analysis/tbl_{c}_{s}.csv'],capture_output=True)
        d=pd.read_csv(f'analysis/tbl_{c}_{s}.csv'); pr=d.groupby('id')[['dice','iou','precision','recall']].mean()
        r.update({f'{s}_dice':d.dice.mean(),f'{s}_iou':d.iou.mean(),f'{s}_prec':d.precision.mean(),f'{s}_rec':d.recall.mean()})
        if s=='val': r['val_dice_rec_std']=pr.dice.std(); r['val_dice_pooled']=2*d.tp.sum()/(2*d.tp.sum()+d.fp.sum()+d.fn.sum())
    rows.append(r)
t=pd.DataFrame(rows).round(4); t.to_csv('analysis/variants_table.csv',index=False); print(t.to_string())
