"""No model inference: exercise the real upstream camera/flight with a deterministic identity painter."""
import sys
from pathlib import Path
import wave,json,argparse,tempfile
import numpy as np
from PIL import Image,ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audio_reactivity import analyze,apply_audio,summary
from ideogram_deforum import schedules
from ideogram_deforum.flight import fly

parser=argparse.ArgumentParser()
parser.add_argument('--wav',type=Path,help='Optional 16-bit PCM WAV you own or have permission to test')
parser.add_argument('--output',type=Path,default=None)
args=parser.parse_args()
root=args.output or Path(tempfile.mkdtemp(prefix='deforum-audio-test-'))
root.mkdir(parents=True,exist_ok=True)
if args.wav:
 with wave.open(str(args.wav),'rb') as w:
  if w.getsampwidth()!=2: raise ValueError('Use 16-bit PCM WAV')
  rate=w.getframerate(); arr=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').reshape(-1,w.getnchannels()).T/32768.
else:
 rate=16000;t=np.arange(rate*4)/rate; arr=np.zeros((1,len(t)))
 for hit in [.5,1.,1.5,2.,2.5,3.,3.5]:
  mask=(t>=hit)&(t<hit+.18);u=t[mask]-hit
  arr[0,mask]=.65*np.sin(2*np.pi*75*u)*np.exp(-u/.05)
fps=24;n=96
features=analyze(arr,rate,n,fps)
flight=dict(W=384,H=384,max_frames=n,fps=fps,animation_mode="2D",zoom="0:(1.002)",angle="0:(0)",strength_schedule="0:(0.6)",diffusion_cadence=4,steps=6,seed=42,noise_schedule="0:(0)",amount_schedule="0:(0)",color_coherence="None",prompts={0:"test"},margin=[32,32,32,32])
s,curves,_=schedules.plan(flight)
reactive,rc=apply_audio(flight,curves,features,motion=1,evolution=.35,detail=0)
# Fixed diagnostic geometry, not generated art, so movement is directly measurable.
im=Image.new('RGB',(384,384),'#09152a');d=ImageDraw.Draw(im)
for k in range(12,275,18):
 d.ellipse((192-k,192-k,192+k,192+k),outline=(20+k%200,220-k%110,250),width=3)
for x in range(0,384,32):
 d.line((x,0,192,192),fill='#357d96',width=1);d.line((x,384,192,192),fill='#357d96',width=1)
class Identity:
 def __init__(self): self.calls=[]
 def repaint(self,image,prompts,w,h,t,steps,seed,unknown): self.calls.append(t);return image.copy()
 def paint(self,prompts,w,h,steps,seed): raise AssertionError("first input supplied")
p1,p2=Identity(),Identity()
normal=list(fly(p1,flight,first=np.array(im),curves=curves))
moved=list(fly(p2,reactive,first=np.array(im),curves=rc))
assert len(normal)==len(moved)==n
assert [t for t,x in moved]==list(range(n))
assert len(p1.calls)==len(p2.calls)==23
assert max(abs(np.array(p1.calls)-p2.calls))>.005
mad=[float(np.mean(np.abs(a.astype(float)-b.astype(float)))) for (_,a),(_,b) in zip(normal,moved)]
assert max(mad)>1
out=root/'diagnostic';out.mkdir(exist_ok=True)
for i,((_,a),(_,b)) in enumerate(zip(normal,moved)):
 panel=Image.new('RGB',(800,480),'#091222');panel.paste(Image.fromarray(a),(8,44));panel.paste(Image.fromarray(b),(408,44))
 draw=ImageDraw.Draw(panel)
 draw.text((12,13),'BASELINE / audio disabled',fill='white')
 draw.text((412,13),'REACTIVE / same schedule + audio',fill='#6effe9')
 draw.text((12,444),'CPU CAMERA DIAGNOSTIC - NO AI INFERENCE',fill='white')
 draw.rectangle((408,444,790,457),outline='#6effe9')
 draw.rectangle((408,444,408+int(382*features['beat'][i]),457),fill='#6effe9')
 panel.save(out/f'{i:04d}.png')
report=json.loads(summary(features,rate,n,fps,0))
report.update(frames_verified=n,repaint_calls=len(p2.calls),baseline_zoom=float(curves['zoom'][0]),reactive_zoom_peak=float(max(rc['zoom'])),max_frame_difference=max(mad),max_repaint_clock_difference=float(max(abs(np.array(p1.calls)-p2.calls))),test_scope="Actual upstream camera/flight + identity painter, no Ideogram inference")
(root/'diagnostic-report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
