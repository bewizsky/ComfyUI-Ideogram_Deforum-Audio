import unittest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audio_motion_pattern import pattern_frames,MODES
class TestPattern(unittest.TestCase):
 def setUp(self):
  self.f={k:np.zeros(24,np.float32) for k in ['bass','mid','beat']}
  self.hit={k:v.copy() for k,v in self.f.items()};self.hit['beat'][6:10]=1;self.hit['bass'][6:10]=.8;self.hit['mid'][6:10]=.5
 def test_modes(self):
  for mode in MODES:
   a=pattern_frames(self.hit,24,128,96,mode)
   self.assertEqual(a.shape,(24,96,128,3));self.assertEqual(a.dtype,np.float32);self.assertTrue(np.isfinite(a).all())
   self.assertGreater(np.max(a)-np.min(a),.9)
   np.testing.assert_array_equal(a[:,:,:,0],a[:,:,:,2])
 def test_audio_changes_motion(self):
  for mode in MODES:
   a=pattern_frames(self.f,24,128,96,mode);b=pattern_frames(self.hit,24,128,96,mode)
   np.testing.assert_array_equal(a[:6],b[:6])
   self.assertGreater(np.mean(abs(a[9]-b[9])),.01)
 def test_still_when_no_input_speed(self):
  a=pattern_frames(self.f,24,128,96,speed=0,response=0)
  np.testing.assert_array_equal(a,np.broadcast_to(a[0],a.shape))
 def test_limit(self):
  with self.assertRaises(ValueError):pattern_frames({k:np.zeros(120) for k in self.f},24,2048,2048)
if __name__=='__main__':unittest.main()
