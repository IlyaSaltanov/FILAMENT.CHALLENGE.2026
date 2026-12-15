"""Track A (segmentation) inference.
  python src/predict.py --input <dir|file> --output <dir> [--config configs/final.json] [--workers 8] [--png]
Input : a .tif/.tiff stack (T,H,W), a directory of stacks, a directory of sequence sub-directories (each with stack.tif or
        single-frame tifs, e.g. the Zenodo layout S0001/stack.tif), or a directory of single-frame tifs (= one sequence).
Output: <output>/<sequence>/mask.tif  - uint8 (T,H,W), 1 = filament pixel, 0 = background (same format as the ground-truth mask.tif)
        (+ <output>/<sequence>/png/frame_XXX.png with --png).
Frames are processed independently, the algorithm has no learned weights and no per-dataset tuning: every threshold is
relative to the noise level / filament amplitude estimated from the frame itself."""
import os, sys, json, argparse, time, numpy as np, tifffile
from multiprocessing import Pool
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import segment as S
from io_utils import find_inputs, load_sequence
HERE=os.path.dirname(os.path.abspath(__file__)); _CFG=None
def _init(cfg): 
    global _CFG; _CFG=cfg
def _one(frame): return S.segment_frame(frame,_CFG)[0].astype(np.uint8)
def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input',required=True); ap.add_argument('--output',required=True)
    ap.add_argument('--config',default=os.path.join(HERE,'..','configs','final.json')); ap.add_argument('--workers',type=int,default=min(8,os.cpu_count() or 1))
    ap.add_argument('--png',action='store_true',help='also write per-frame 0/255 PNG masks'); a=ap.parse_args()
    cfg=json.load(open(a.config)); seqs=find_inputs(a.input)
    if not seqs: sys.exit(f'no tif input found in {a.input}')
    os.makedirs(a.output,exist_ok=True)
    with Pool(a.workers,initializer=_init,initargs=(cfg,)) as pool:
        for name,paths in seqs.items():
            t=time.time(); st=load_sequence(paths)
            m=np.stack(pool.map(_one,list(st),chunksize=2)).astype(np.uint8)
            d=os.path.join(a.output,name); os.makedirs(d,exist_ok=True); tifffile.imwrite(os.path.join(d,'mask.tif'),m,compression='zlib')
            if a.png:
                import cv2; os.makedirs(os.path.join(d,'png'),exist_ok=True)
                for i,f in enumerate(m): cv2.imwrite(os.path.join(d,'png',f'frame_{i:03d}.png'),f*255)
            print(f'{name}: {st.shape} {st.dtype} -> {d}/mask.tif  fg={m.mean():.4f}  {time.time()-t:.1f}s',flush=True)
if __name__=='__main__': main()
