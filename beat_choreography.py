"""Editable frame-exact, nonrecursive music choreography for an already-rendered shot."""
import numpy as np
import cv2
try:
    from .beat_lock import accents
except ImportError:
    from beat_lock import accents

MODES=("sequence","punch","sweep","tilt","rotate","pullback","orbit","bounce","locked")
DEFAULT_SEQUENCE="0:punch,6:sweep,12:tilt,18:rotate,24:pullback,30:bounce,36:orbit,42:sweep,48:punch,54:tilt,60:rotate,66:orbit,72:pullback,78:bounce,84:rotate"

def parse_schedule(schedule):
    pieces=[]
    for part in schedule.split(","):
        if not part.strip(): continue
        ts,mode=part.split(":",1);t=float(ts.strip());mode=mode.strip().lower()
        if not np.isfinite(t) or t<0 or mode not in MODES[1:]:raise ValueError(f"Invalid choreography cue: {part}")
        pieces.append((t,mode))
    if not pieces or pieces[0][0]!=0 or any(a[0]>=b[0] for a,b in zip(pieces,pieces[1:])):
        raise ValueError("Cue schedule must start at 0 and have increasing seconds: 0:punch,6:sweep,...")
    return pieces

def choreography(features,fps,mode="sequence",schedule=DEFAULT_SEQUENCE,offset=0.,intensity=1.,
                 decay=.19,min_gap=.22,zoom_amount=.16,pan_amount=.065,roll_degrees=7.,
                 tilt_amount=.055,sway=.28):
    if mode not in MODES:raise ValueError("Unknown mode")
    if fps<=0 or intensity<0:raise ValueError("Invalid fps/intensity")
    onset=np.asarray(features['onset'],float);n=len(onset);t=np.arange(n)/fps+offset
    bass=np.clip(np.asarray(features['bass'],float),0,1);mid=np.clip(np.asarray(features['mid'],float),0,1)
    high=np.clip(np.asarray(features.get('treble',np.zeros(n)),float),0,1)
    energy=np.clip(np.asarray(features['energy'],float),0,1)
    picks=accents(features,fps,min_gap)
    pulse=np.zeros(n);sign=np.zeros(n);beat_index=np.zeros(n,dtype=int);age=np.ones(n)*100.
    last=-10000;j=-1;power=0.
    for i,val in enumerate(picks):
        if val>0:j+=1;last=i;power=.67+.33*val
        dt=(i-last)/fps;age[i]=dt;beat_index[i]=max(j,0)
        if dt<5*decay:
            pulse[i]=power*np.exp(-dt/max(decay,.025));sign[i]=(-1 if j%2 else 1)*pulse[i]
    cues=parse_schedule(schedule) if mode=="sequence" else [(0,mode)]
    labels=np.asarray([cues[max(0,np.searchsorted([q[0] for q in cues],x,side='right')-1)][1] for x in t])
    out={k:np.zeros(n) for k in ('x','y','roll','yaw','pitch','zoom','glow')}
    # Real treble and midrange modulation between bass/transient hits. A silent scene is stationary.
    pulse2=pulse*(.72+.28*bass);swing=sign*(.7+.3*mid);rhythm=np.sin(2*np.pi*t*.63);rhythm2=np.cos(2*np.pi*t*.41)
    for active in MODES[1:]:
        sel=labels==active
        if not np.any(sel):continue
        z,x,y,roll,yaw,pitch=np.zeros((6,n))
        if active=="punch":
            z=1.20*pulse2; y=-.43*pulse; roll=.18*swing; x=.27*swing
        elif active=="sweep":
            x=1.0*swing+.43*sway*mid*rhythm; y=.25*sign; z=.62*pulse; roll=-.28*swing
        elif active=="tilt":
            pitch=1.0*sign+.28*sway*mid*rhythm; yaw=.6*swing; roll=.50*swing; y=-.50*pulse; z=.55*pulse
        elif active=="rotate":
            roll=1.0*swing+.30*sway*high*rhythm; yaw=.26*swing; z=.85*pulse; x=.32*swing
        elif active=="pullback":
            # Hits pull back from an intentionally closer baseline instead of repeatedly punching in.
            z=.10*sway*energy-1.00*pulse; y=.28*pulse; roll=-.26*swing
        elif active=="orbit":
            yaw=.95*swing+.65*sway*mid*rhythm; pitch=.6*sway*energy*rhythm2+.45*pulse
            x=.65*sway*energy*rhythm+.40*swing; y=.37*pulse; roll=.58*sway*mid*rhythm2+.37*swing;z=.82*pulse
        elif active=="bounce":
            y=-(.95*pulse2)+.28*sway*mid*rhythm; x=.57*swing; z=.85*pulse; roll=.37*swing
        for k,val,scale in [('x',x,pan_amount),('y',y,pan_amount),('roll',roll,roll_degrees),('yaw',yaw,tilt_amount),('pitch',pitch,tilt_amount),('zoom',z,zoom_amount)]:
            out[k][sel]=val[sel]*scale*intensity
    # Zoom stays within useful visual limits, no recursive magnification.
    base=1.+np.where(labels=="pullback",.16*float(np.max(energy)>1e-6),0.)
    out['zoom']=np.clip(base+out['zoom'],.94,1.32)
    out['glow']=pulse
    out['pulse']=pulse;out['accents']=picks;out['mode']=labels
    return out

def transform_matrix(width,height,poses,i,overscan=True):
    # Homography: center-normalized perspective tilt plus in-plane roll/zoom and translation.
    # Safety guard fits visible output within original source as far as practical.
    w,h=width,height;cx=(w-1)/2;cy=(h-1)/2
    corners=np.float32([[-1,-1],[1,-1],[1,1],[-1,1]])
    ang=np.deg2rad(float(poses['roll'][i]));c,s=np.cos(ang),np.sin(ang)
    a=np.array([[c,-s],[s,c]])
    p=corners.copy()
    # Rotation is in pixel space (normalize by a single image height instead of distorting aspect).
    p[:,0]*=w/h; p=(p@a.T);p[:,0]/=w/h
    perspective=1.+corners[:,0]*float(poses['yaw'][i])+corners[:,1]*float(poses['pitch'][i])
    p/=perspective[:,None]
    tx=2*float(poses['x'][i]);ty=2*float(poses['y'][i])
    desired=float(poses['zoom'][i])
    src=np.float32([(0,0),(w-1,0),(w-1,h-1),(0,h-1)])
    def mat(z):
        pp=p*z+np.array([tx,ty]);dest=np.float32((pp+1)*np.array([cx,cy]))
        return cv2.getPerspectiveTransform(src,dest)
    if overscan:
        # Avoid mirrored edge artifacts by testing inverse-mapped output corners.
        z=max(1.,desired)
        for _ in range(16):
            m=mat(z);inverse=np.linalg.inv(m);back=cv2.perspectiveTransform(src[None],inverse)[0]
            if np.all(back[:,0]>=-.25) and np.all(back[:,0]<=w-1+.25) and np.all(back[:,1]>=-.25) and np.all(back[:,1]<=h-1+.25):return m
            z+=.02
            if z>1.40:break
        return mat(min(z,1.40))
    return mat(desired)

def render_frame(image,poses,i,glow=.045,overscan=True):
    h,w=image.shape[:2];m=transform_matrix(w,h,poses,i,overscan)
    out=cv2.warpPerspective(np.ascontiguousarray(image),m,(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)
    if glow:out=np.uint8(np.clip(out.astype(np.float32)*(1+glow*poses['glow'][i]),0,255))
    return out
