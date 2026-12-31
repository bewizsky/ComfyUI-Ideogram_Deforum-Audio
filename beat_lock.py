"""Bounded, non-accumulating beat-locked camera motion for actual Deforum frames."""
import numpy as np
import cv2

def accents(features,fps,min_gap=.25):
    """Select actual transient accents, preferring a strong bass onset; no predicted future beats."""
    onset=np.asarray(features['onset'],dtype=float)
    bass=np.asarray(features['bass'],dtype=float)
    delta=np.maximum(0,np.diff(bass,prepend=bass[0]))
    if np.max(delta)>1e-6: delta=np.clip(delta/max(np.percentile(delta,95),.12),0,1)
    score=np.clip(.78*onset+.22*delta,0,1)
    peaks=np.zeros(len(score),dtype=float);last=-10000
    for i,s in enumerate(score):
        if s>=.30 and s>=score[max(0,i-1)] and s>=score[min(len(score)-1,i+1)] and i-last>=max(1,round(min_gap*fps)):
            peaks[i]=s;last=i
    return peaks

def camera_motion(features,fps,intensity=1.,decay=.16,min_gap=.25):
    """Absolute poses, not per-frame increments. Every accent jumps then returns to neutral."""
    p=accents(features,fps,min_gap);n=len(p)
    if not 0<=intensity<=2:raise ValueError("intensity outside range")
    m=np.asarray(features['mid'],dtype=float);energy=np.asarray(features['energy'],dtype=float)
    pulse=np.zeros(n);direction=np.zeros(n)
    last=-100000;strength=0.;sign=-1.
    for i,hit in enumerate(p):
        if hit>0: last=i;strength=.60+.40*hit;sign*=-1
        age=(i-last)/fps
        # Sharp attack on the measured onset: spring back, extinguished after 5 time constants.
        v=strength*np.exp(-age/max(decay,.025)) if age<5*decay else 0.
        pulse[i]=v;direction[i]=sign*v
    t=np.arange(n)/fps
    # Small musical upper-band sway retains energy in quieter syllables. Silence is still.
    sway=.004*m*np.sin(2*np.pi*t*.55)
    zoom=1+intensity*(.065*pulse+.007*energy)
    x=intensity*(.028*direction+sway)
    y=intensity*(-.020*pulse+.003*m*np.cos(2*np.pi*t*.55))
    angle=intensity*(1.25*direction+.15*m*np.sin(2*np.pi*t*.55))
    return dict(pulse=pulse,x=x,y=y,zoom=zoom,angle=angle,accents=p)

def warp_frame(image,poses,i,glow=.08):
    """A rigid affine transformation of an independently rendered frame, no cumulative warp."""
    h,w=image.shape[:2]
    z,ang=poses['zoom'][i],poses['angle'][i];dx=poses['x'][i]*w;dy=poses['y'][i]*h
    m=cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),float(ang),float(z))
    m[:,2]+=[float(dx),float(dy)]
    src=np.ascontiguousarray(image)
    out=cv2.warpAffine(src,m,(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)
    if glow: out=np.uint8(np.clip(out.astype(np.float32)*(1+glow*poses['pulse'][i]),0,255))
    return out
