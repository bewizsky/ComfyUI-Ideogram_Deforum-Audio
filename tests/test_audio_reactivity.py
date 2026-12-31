"""CPU integration tests using the exact upstream Deforum schedule parser."""
import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audio_reactivity import analyze,fit_audio,apply_audio,summary
from ideogram_deforum import schedules

class Tests(unittest.TestCase):
 def setUp(self):
  self.rate=16000; self.fps=24; self.frames=96
  self.flight=dict(max_frames=self.frames,fps=self.fps,W=256,H=256,seed=42,animation_mode="3D",
                   translation_z="0:(6)",rotation_3d_z="0:(0.4*cos(t/60))",
                   prompts={0:"a forest",60:"crystals"},strength_schedule="0:(0.62)",diffusion_cadence=4)
  _,self.curves,_=schedules.plan(self.flight)
  t=np.arange(64000)/self.rate
  self.wave=np.zeros_like(t)
  for hit in [.5,1.,1.5,2.,2.5,3.,3.5]:
   mask=(t>=hit)&(t<hit+.18); u=t[mask]-hit
   self.wave[mask]+=.65*np.sin(2*np.pi*75*u)*np.exp(-u/.05)
  self.wave=np.array([self.wave,-self.wave],np.float32)
 def test_silence(self):
  f=analyze(np.zeros((2,64000)),self.rate,self.frames,self.fps)
  self.assertTrue(all(np.max(x)==0 for x in f.values()))
  _,c=apply_audio(self.flight,self.curves,f)
  for k in c:np.testing.assert_allclose(c[k],self.curves[k])
 def test_stereo_kicks(self):
  f=analyze(self.wave,self.rate,self.frames,self.fps)
  self.assertGreater(max(f['bass']),.9)
  self.assertGreaterEqual(np.count_nonzero(f['onset']),6)
  for goal in [12,24,36,48,60,72,84]:
   self.assertGreater(max(f['onset'][goal-2:goal+3]),0)
  self.assertGreater(max(f['bass']),max(f['treble'])-.1)
 def test_band_isolation(self):
  t=np.arange(self.rate*2)/self.rate
  for hz,k in [(75,'bass'),(600,'mid'),(5000,'treble')]:
   f=analyze(np.sin(2*np.pi*hz*t),self.rate,48,self.fps)
   self.assertGreater(max(f[k]),.9)
   for other in ('bass','mid','treble'):
    if other!=k:self.assertLess(max(f[other]),.1)
 def test_aligned_audio(self):
  a=fit_audio(self.wave,self.rate,48,24,.5)
  self.assertEqual(a.shape,(2,32000));np.testing.assert_array_equal(a,self.wave[:,8000:40000])
  self.assertEqual(fit_audio(self.wave[:,:100],self.rate,48,24,0).shape,(2,32000))
 def test_real_schedules_roundtrip(self):
  f=analyze(self.wave,self.rate,self.frames,self.fps)
  rec,c=apply_audio(self.flight,self.curves,f)
  self.assertGreater(max(c["translation_z"]),6.5)
  self.assertLess(min(c["strength_schedule"]),min(self.curves["strength_schedule"]))
  for k in c:
   if k in rec and rec[k]!=self.flight.get(k):np.testing.assert_allclose(schedules.series(rec[k],self.frames,42),c[k],atol=2e-6)
 def test_disabled(self):
  f=analyze(self.wave,self.rate,self.frames,self.fps)
  rec,c=apply_audio(self.flight,self.curves,f,enabled=False);self.assertEqual(rec,self.flight)
  for k in c:np.testing.assert_array_equal(c[k],self.curves[k])
 def test_hybrid_camera_off(self):
  f=analyze(self.wave,self.rate,self.frames,self.fps)
  _,c=apply_audio(self.flight,self.curves,f,camera_enabled=False);np.testing.assert_array_equal(c['translation_z'],self.curves['translation_z'])
  self.assertLess(min(c["strength_schedule"]),min(self.curves["strength_schedule"]))
 def test_2d(self):
  flight=dict(self.flight,animation_mode="2D")
  f=analyze(self.wave,self.rate,self.frames,self.fps)
  _,c=apply_audio(flight,self.curves,f)
  self.assertGreater(max(c['zoom']),1.01)
  np.testing.assert_array_equal(c["translation_z"],self.curves["translation_z"])
 def test_mismatch(self):
  with self.assertRaises(ValueError):apply_audio(self.flight,self.curves,analyze(self.wave,self.rate,48,24))

if __name__=='__main__':unittest.main()
