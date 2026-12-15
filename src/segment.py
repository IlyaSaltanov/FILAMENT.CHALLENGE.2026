"""Classical filament segmentation. Pure numpy/scipy/scikit-image/OpenCV, no training of weights.
Every threshold is expressed in units of the *estimated noise sigma of the frame*, so the method adapts
automatically to gain/background/SNR changes (needed for unseen control data)."""
import numpy as np, cv2
from scipy import ndimage as ndi
from skimage import morphology, filters, measure

# ---------------------------------------------------------------- basic building blocks
def noise_sigma(f):
    """Robust white-noise sigma from horizontal+vertical pixel differences (insensitive to smooth filaments)."""
    d=np.concatenate([(f[:,1:]-f[:,:-1]).ravel(),(f[1:]-f[:-1]).ravel()])
    return float(1.4826*np.median(np.abs(d-np.median(d)))/np.sqrt(2)+1e-6)

def background(f, sigma_bg=20.0, n_iter=2, k=3.0, sm=1.5):
    """Smooth background by normalised convolution; bright (filament/debris) pixels are masked out iteratively."""
    s=noise_sigma(f); w=np.ones_like(f); fs=cv2.GaussianBlur(f,(0,0),sm)
    s_fs=s/(2*np.sqrt(np.pi)*sm)            # noise std of the smoothed frame
    for _ in range(n_iter+1):
        num=cv2.GaussianBlur(f*w,(0,0),sigma_bg); den=cv2.GaussianBlur(w,(0,0),sigma_bg)
        bg=num/np.maximum(den,1e-3)
        w=(fs<bg+k*s_fs).astype(np.float32)
        w=cv2.erode(w,np.ones((5,5),np.uint8))   # keep a margin around bright objects
    return bg

def line_kernel(theta, sig_w, sig_l, half=None):
    """Zero-mean, unit-L2 oriented line detector: -d2/dv2 Gaussian across (sig_w), Gaussian along (sig_l)."""
    half=half or int(np.ceil(3*max(sig_l,sig_w)))
    y,x=np.mgrid[-half:half+1,-half:half+1].astype(np.float32)
    u= x*np.cos(theta)+y*np.sin(theta); v=-x*np.sin(theta)+y*np.cos(theta)
    k=(1-v**2/sig_w**2)*np.exp(-v**2/(2*sig_w**2))*np.exp(-u**2/(2*sig_l**2))
    k-=k.mean(); k/=np.sqrt((k**2).sum()); return k.astype(np.float32)

_KC={}
def oriented_response(f, sig_w=2.0, sig_l=5.0, n_orient=16, aniso=False):
    key=(sig_w,sig_l,n_orient)
    if key not in _KC: _KC[key]=[line_kernel(np.pi*i/n_orient,sig_w,sig_l) for i in range(n_orient)]
    r=np.stack([cv2.filter2D(f,cv2.CV_32F,k,borderType=cv2.BORDER_REFLECT) for k in _KC[key]])
    mx=r.max(0)
    if not aniso: return mx
    # orientation selectivity: subtract the response of the orthogonal detector -> round blobs (debris) cancel, lines stay
    am=r.argmax(0); orth=np.take_along_axis(r,((am+n_orient//2)%n_orient)[None],0)[0]
    return mx-np.maximum(orth,0)

def gauss_response(f, sig=1.5):
    k=cv2.GaussianBlur(f,(0,0),sig); return k*(2*np.sqrt(np.pi)*sig)   # unit-L2 gaussian => noise std == sigma

def _norm(r, s_white, p):
    """Normalise a filter response to noise units. 'resp' (default): robust scale (1.4826*MAD) of the response map itself -
    filaments cover only a few % of pixels, so the MAD is the noise level *of the filter output*; this stays correct when the
    noise is spatially correlated (e.g. extra blur / interpolation), where a white-noise estimate from pixel differences fails.
    'white': pixel-difference estimate (assumes white noise)."""
    if p.get('noise','resp')=='white': return (r/s_white).astype(np.float32)
    sr=1.4826*np.median(np.abs(r-np.median(r)))+1e-6
    return (r/sr).astype(np.float32)

# ---------------------------------------------------------------- "responses" in noise-sigma units (z-maps)
def zmap(frame, method='oriented', p=None):
    p=p or {}
    f=frame.astype(np.float32)
    bg=background(f, p.get('sigma_bg',20.0))
    s=noise_sigma(f); g=f-bg
    if method=='gauss':
        r=gauss_response(g,p.get('sig',1.5)); return _norm(r,s,p)
    elif method=='sato':
        from skimage.filters import sato
        sg=p.get('sigmas',(1.5,2.0,3.0))
        r=sato(g,sigmas=sg,black_ridges=False)
        # sato is not noise-normalised: normalise by its response MAD on this frame
        s=1.0; r=r/(1.4826*np.median(np.abs(r-np.median(r)))+1e-9); return r.astype(np.float32)
    elif method=='oriented':
        rs=[oriented_response(g,p.get('sig_w',2.0),sl,p.get('n_orient',16),p.get('aniso',False)) for sl in p.get('sig_l',(5.0,))]
        r=np.max(rs,0)
    else: raise ValueError(method)
    return _norm(r,s,p)

# ---------------------------------------------------------------- binarisation
def binarise(z, p):
    hi,lo=p['t_high'],p['t_low']
    m=filters.apply_hysteresis_threshold(z,lo,hi)
    if p.get('dilate',0)>0: m=cv2.dilate(m.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*p['dilate']+1,)*2)).astype(bool)
    if p.get('min_area',0)>0: m=morphology.remove_small_objects(m,p['min_area'])
    return m

def centreline_mask(z, p):
    """ridge-based: hysteresis on z, skeletonise, drop short skeleton pieces, dilate to GT width (radius 2)."""
    m=filters.apply_hysteresis_threshold(z,p['t_low'],p['t_high'])
    sk=morphology.skeletonize(m)
    lab,n=ndi.label(sk,np.ones((3,3)))
    if n:
        sz=ndi.sum(sk,lab,np.arange(1,n+1)); keep=np.concatenate([[False],sz>=p.get('min_len',10)]); sk=keep[lab]
    r=p.get('radius',2)
    return cv2.dilate(sk.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2)).astype(bool)

def amplitude_threshold(z, tmin, q, alpha):
    """Frame-adaptive threshold: T = max(tmin, alpha * q-th percentile of the z-values above tmin).
    tmin is a noise floor (z is in units of the estimated noise sigma); the second term scales the cut with the
    amplitude of the filaments actually present in this frame (so it adapts to SNR / gain / photobleaching)."""
    v=z[z>tmin]
    A=np.percentile(v,q) if v.size>50 else tmin/max(alpha,1e-6)
    return max(tmin,alpha*A)

def adaptive_mask(z, gz, p):
    """z: oriented line response, gz: isotropic gaussian response (both in noise-sigma units).
    1) adaptive threshold on z  2) skeleton, drop pieces shorter than min_len px  3) dilate to GT line width
    4) trim tips/halo: keep only pixels whose smoothed intensity gz exceeds beta * (amplitude of this frame)."""
    T=amplitude_threshold(z,p['tmin'],p['q'],p['alpha'])
    sk=morphology.skeletonize(z>T)
    lab,n=ndi.label(sk,np.ones((3,3)))
    if n:
        sz=ndi.sum(sk,lab,np.arange(1,n+1)); sk=np.concatenate([[False],sz>=p.get('min_len',10)])[lab]
    r=p.get('radius',2)
    m=cv2.dilate(sk.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2)).astype(bool)
    if p.get('beta',0)>0:
        v=gz[gz>p['tmin_g']]; Ag=np.percentile(v,p['qg']) if v.size>50 else 0.0
        m&=gz>p['beta']*Ag
    return m

def segment_frame(frame, cfg):
    z=zmap(frame,cfg['method'],cfg.get('zmap'))
    if cfg.get('post')=='adaptive':
        gz=zmap(frame,'gauss',dict(sig=cfg['bin'].get('sig_g',1.5),sigma_bg=cfg.get('zmap',{}).get('sigma_bg',20.0)))
        return adaptive_mask(z,gz,cfg['bin']), z
    return (centreline_mask if cfg.get('post','region')=='centreline' else binarise)(z,cfg['bin']), z

def segment_stack(stack, cfg):
    return np.stack([segment_frame(f,cfg)[0] for f in stack]).astype(np.uint8)

# ---------------------------------------------------------------- metrics
def confusion(pred,gt):
    p=pred.astype(bool); g=gt.astype(bool)
    return int((p&g).sum()),int((p&~g).sum()),int((~p&g).sum())
def scores(tp,fp,fn,eps=1e-9):
    return dict(dice=2*tp/(2*tp+fp+fn+eps), iou=tp/(tp+fp+fn+eps), precision=tp/(tp+fp+eps), recall=tp/(tp+fn+eps))
