import os, glob, numpy as np, tifffile
def load_stack(path):
    a=tifffile.imread(path)
    if a.ndim==2: a=a[None]
    return a
def find_inputs(inp):
    """Return {name: list of tif paths}. Supported layouts: a single .tif/.tiff stack; a directory of stacks (*.tif[f]) ;
    sub-directories each holding stack.tif (the Zenodo layout, Sxxxx/stack.tif); a directory of single-frame tifs (one sequence)."""
    if os.path.isfile(inp): return {os.path.splitext(os.path.basename(inp))[0]:[inp]}
    out={}
    for d in sorted(glob.glob(os.path.join(inp,'*'))):
        if os.path.isdir(d):
            st=os.path.join(d,'stack.tif')
            fr=sorted(glob.glob(os.path.join(d,'*.tif'))+glob.glob(os.path.join(d,'*.tiff')))
            fr=[f for f in fr if os.path.basename(f) not in ('mask.tif','centerline.tif')]
            if os.path.exists(st): out[os.path.basename(d)]=[st]
            elif fr: out[os.path.basename(d)]=fr
    fl=[f for f in sorted(glob.glob(os.path.join(inp,'*.tif'))+glob.glob(os.path.join(inp,'*.tiff'))) if os.path.basename(f) not in ('mask.tif','centerline.tif')]
    if not out and fl:
        big=[f for f in fl if tifffile.TiffFile(f).series[0].ndim>=3]
        if big: out={os.path.splitext(os.path.basename(f))[0]:[f] for f in big}
        else: out={os.path.basename(os.path.normpath(inp)):fl}
    return out
def load_sequence(paths):
    return np.concatenate([load_stack(p) for p in paths],0)
