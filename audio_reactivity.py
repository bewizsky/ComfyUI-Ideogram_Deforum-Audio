"""Eyes4AI audio analysis and schedule modulation. No GPU or extra pip dependencies."""
import numpy as np
import json
import math

def _normalize(x):
    """Robust high percentile; silence stays exactly zero."""
    x=np.maximum(np.nan_to_num(x),0)
    scale=float(np.percentile(x,95))
    if scale < 1e-7: scale=float(x.max(initial=0))
    if scale < 1e-7: return np.zeros_like(x)
    return np.clip(x/scale,0,1)

def _envelope(x, fps, attack, release):
    out=np.zeros_like(x); value=0.
    a=1-math.exp(-1/max(fps*attack,1e-6))
    r=1-math.exp(-1/max(fps*release,1e-6))
    for i,v in enumerate(x):
        value += (a if v>value else r)*(v-value)
        out[i]=value
    return out

def analyze(waveform, sample_rate, frames, fps, offset=0., attack=.015, release=.22):
    """Waveform [channels,samples]; sample-centred analysis, no future frame lookahead beyond FFT window."""
    if not (sample_rate>0 and 1<=fps<=120 and 2<=frames<=100000 and offset>=0):
        raise ValueError("Invalid audio rate, frame count, FPS or offset")
    waveform=np.asarray(waveform,dtype=np.float32)
    if waveform.ndim==1: waveform=waveform[None,:]
    if waveform.ndim!=2 or not waveform.shape[0] or not waveform.shape[1]:
        raise ValueError("Audio must be nonempty [channels,samples]")
    if not np.isfinite(waveform).all(): raise ValueError("Audio contains non-finite samples")
    # Mean spectral power across channels rather than mix to mono: stereo phase cancellation cannot hide beats.
    n=2**int(np.ceil(np.log2(max(256,int(sample_rate*.064)))))
    n=min(n,16384)
    window=np.hanning(n).astype(np.float32)
    freq=np.fft.rfftfreq(n,1/sample_rate)
    masks=[(freq>=20)&(freq<180),(freq>=180)&(freq<2200),(freq>=2200)&(freq<min(12000,sample_rate/2))]
    vals=np.zeros((4,frames)); flux=np.zeros(frames); last=None
    pad=np.pad(waveform,((0,0),(n//2,n//2)))
    for i in range(frames):
        center=round((offset+i/fps)*sample_rate)
        if center>=waveform.shape[1]: continue
        if waveform.shape[-1]>=n:
            start=int(np.clip(center-n//2,0,waveform.shape[-1]-n))
            chunk=waveform[:,start:start+n]
        else:
            chunk=pad[:,center:center+n]
        spec=np.sqrt(np.mean(abs(np.fft.rfft(chunk*window,axis=-1))**2,axis=0))/max(window.sum(),1)
        for j,mask in enumerate(masks):
            vals[j,i]=np.sqrt(np.sum(spec[mask]**2))
        vals[3,i]=np.sqrt(np.mean(chunk**2))
        log=np.log1p(spec*1000)
        if last is not None: flux[i]=np.maximum(log-last,0).mean()
        last=log
    norm=_normalize(flux)
    # Identify transient peaks at least 90ms apart. Local threshold rejects steady notes and small fluctuations.
    onset=np.zeros(frames); last_peak=-100000; refractory=max(1,round(.09*fps))
    for i,v in enumerate(norm):
        neighborhood=norm[max(0,i-round(.4*fps)):i+1]
        threshold=max(.22,float(np.median(neighborhood))*1.55)
        if v>=threshold and v>=norm[max(0,i-1)] and v>=norm[min(frames-1,i+1)] and i-last_peak>=refractory:
            onset[i]=v;last_peak=i
    beat=_envelope(onset,fps,min(attack,.005),release)
    # A band far below the strongest spectral band is often only FFT leakage. Keep it quiet
    # rather than normalizing negligible energy to a full-scale visual effect.
    dominant=float(np.max(vals[:3]))
    floor=dominant*.006
    band_weight=np.clip(np.percentile(vals[:3],95,axis=1)/max(dominant*.06,1e-7),0,1)
    # Sparse transients use their peak when the 95th percentile would suppress all events.
    for j in range(3):
        if band_weight[j]<.01 and np.count_nonzero(vals[j]>floor)<max(1,frames*.05):
            band_weight[j]=np.clip(np.max(vals[j])/max(dominant*.06,1e-7),0,1)
    return {k:_envelope(_normalize(np.maximum(vals[j]-floor,0) if j<3 else vals[j]),fps,attack,release)*(band_weight[j] if j<3 else 1)
            for j,k in enumerate(("bass","mid","treble","energy"))} | {"beat":beat,"onset":onset}

def fit_audio(waveform, rate, frames, fps, offset):
    """Keep sample count aligned to video duration and preserve channels; pad short input with silence."""
    start=round(offset*rate); length=round(frames*rate/fps)
    result=waveform[...,start:start+length]
    if result.shape[-1]<length:
        result=np.pad(result,[(0,0)]*(result.ndim-1)+[(0,length-result.shape[-1])])
    return result

def _schedule(values):
    return ", ".join(f"{i}:({float(v):.12g})" for i,v in enumerate(values))

def apply_audio(flight, curves, features, *, motion=1., evolution=.35, detail=.2, enabled=True, camera_enabled=True):
    """Compose audio modulation with every existing Deforum curve; caller already resolved prompt-travel defaults."""
    n=int(flight["max_frames"])
    if any(len(features[k])!=n for k in ("bass","mid","treble","energy","beat","onset")):
        raise ValueError("Audio control frames/FPS must match the Flight. Connect both outputs from Audio Control.")
    if not enabled:return dict(flight),dict(curves)
    c={k:np.array(v,dtype=float,copy=True) for k,v in curves.items()}
    b,m,h,e,p=(features[k] for k in ("bass","mid","treble","energy","beat"))
    motion=float(np.clip(motion,0,2)); evolution=float(np.clip(evolution,0,1)); detail=float(np.clip(detail,0,1))
    changed=[]
    def mod(k,delta,low,high):
        # Only limit the added movement, preserving intentional baseline values even outside the typical range.
        base=c[k].copy();c[k]=base+np.clip(delta,low-base,high-base) if np.all((base>=low)&(base<=high)) else base+delta
        changed.append(k)
    if camera_enabled and motion:
        phase=np.arange(n)*2*np.pi/(max(float(flight["fps"]),1)*2.4)
        if flight.get("animation_mode","3D")=="2D":
            mod("zoom",motion*(.006*b+.018*p),.85,1.22)
            mod("angle",motion*(.28*m+.45*p)*np.sin(phase),-10,10)
            mod("translation_x",motion*1.6*m*np.sin(phase),-100,100)
            mod("translation_y",-motion*1.5*p,-100,100)
        else:
            mod("translation_z",motion*(1.8*b+5*p),-30,30)
            mod("rotation_3d_z",motion*(.3*m+.55*p)*np.sin(phase),-10,10)
            mod("rotation_3d_y",motion*.22*m*np.cos(phase),-10,10)
            mod("rotation_3d_x",-motion*.18*p,-10,10)
    # The loop repaints on cadence boundaries. A transient is heard first, then the next eligible repaint
    # samples its recent peak rather than silently missing short beats. No future/early lookahead.
    cadence=max(1,int(flight.get("diffusion_cadence",2)))
    paintbeat=np.array([max(p[max(0,i-cadence+1):i+1]) for i in range(n)])
    if evolution:
        mod("strength_schedule",-evolution*(.12*b+.48*paintbeat),.05,.95)
    if detail:
        mod("noise_schedule",detail*(.018*h+.025*paintbeat),0,.20)
        mod("contrast_schedule",detail*.055*e,.65,1.35)
        mod("amount_schedule",detail*.08*h,0,1)
    record=dict(flight)
    for k in changed:record[k]=_schedule(c[k])
    return record,c

def summary(features, rate, frames, fps, offset):
    return json.dumps({"frames":int(frames),"fps":float(fps),"sample_rate":int(rate),
        "offset_seconds":float(offset),"duration_seconds":frames/fps,
        "detected_transients":[round(i/fps,4) for i in np.flatnonzero(features["onset"])],
        "band_peaks":{k:round(float(np.max(features[k])),5) for k in ("bass","mid","treble","energy")}},indent=2)
