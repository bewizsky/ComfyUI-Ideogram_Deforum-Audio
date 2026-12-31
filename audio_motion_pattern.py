"""Generate frame-aligned black/white motion-driver images from audio features."""
import numpy as np

MODES=("iris rings","circuit lattice","spiral tunnel","mechanical petals")

def pattern_frames(features,fps,width=384,height=224,mode="iris rings",density=6.,speed=.45,response=1.0):
    """[N,H,W,3] float32. Large, trackable shapes create optical flow, not merely brightness flashes."""
    if mode not in MODES:raise ValueError(f"Unknown pattern: {mode}")
    if not (1<=fps<=120 and 64<=width<=2048 and 64<=height<=2048):raise ValueError("Invalid FPS or image size.")
    if not (1<=density<=16 and 0<=speed<=3 and 0<=response<=2):raise ValueError("Pattern controls out of range.")
    bass=np.asarray(features['bass'],dtype=np.float32);beat=np.asarray(features['beat'],dtype=np.float32);mid=np.asarray(features['mid'],dtype=np.float32)
    n=len(bass)
    if beat.shape!=bass.shape or mid.shape!=bass.shape or n<2:raise ValueError("Audio features must have matching frame count")
    if n*height*width*3*4>1_500_000_000:raise ValueError("Pattern exceeds 1.5 GB. Reduce pattern resolution or frame count.")
    yy,xx=np.mgrid[0:height,0:width].astype(np.float32)
    scale=min(width,height)/2
    x=(xx-(width-1)/2)/scale;y=(yy-(height-1)/2)/scale
    r=np.sqrt(x*x+y*y);a=np.arctan2(y,x)
    # Integration makes ring fronts physically move every frame, with audio energy driving speed.
    phase=np.cumsum((speed+response*(.55*bass+1.25*beat))/fps)*2*np.pi
    rotation=np.cumsum((.12*speed/.45+response*.35*mid)/fps)*2*np.pi
    out=np.empty((n,height,width,3),np.float32)
    for i,(p,rot) in enumerate(zip(phase,rotation)):
        # Zoom breathing and moving distinct landmarks aid dense optical-flow tracking.
        breathing=1+response*.10*beat[i]
        rr=r/breathing; aa=a-rot
        if mode=="iris rings":
            field=np.sin(density*2*np.pi*rr-p)+.48*np.cos(7*aa+.4*p)
        elif mode=="spiral tunnel":
            field=np.sin(density*2*np.pi*rr+3*aa-p)+.4*np.cos(5*aa-rot)
        elif mode=="mechanical petals":
            field=np.cos(8*aa+1.4*np.sin(rr*5-p))+.8*np.sin(density*np.pi*rr-p)
        else:
            # Translating grids with rotating circuit junctions.
            cs=np.cos(rot*.22);sn=np.sin(rot*.22);X=(cs*x-sn*y)/breathing;Y=(sn*x+cs*y)/breathing
            field=np.cos(density*np.pi*X-p)+np.cos(density*np.pi*Y+.6*p)+.3*np.cos(density*2*np.pi*rr-p)
        # Soft but high-contrast transitions: encoded as grayscale RGB IMAGE batch.
        mask=np.clip(.5+field*.65,0,1).astype(np.float32)
        out[i]=mask[:,:,None]
    return out
