import unittest, numpy as np
from beat_lock import accents,camera_motion,warp_frame
class BeatLocked(unittest.TestCase):
 def test_silence(self):
  f={k:np.zeros(48) for k in ('onset','bass','mid','energy')};p=camera_motion(f,24)
  self.assertTrue(np.all(p['zoom']==1) and np.all(p['x']==0) and np.all(p['y']==0))
  im=np.uint8(np.arange(256).reshape(16,16));im=np.repeat(im[:,:,None],3,2)
  np.testing.assert_array_equal(im,warp_frame(im,p,0))
 def test_accents_return(self):
  f={k:np.zeros(100) for k in ('onset','bass','mid','energy')};f['onset'][10]=1;f['onset'][34]=1;f['onset'][58]=1
  p=camera_motion(f,24);np.testing.assert_array_equal(np.flatnonzero(p['accents']),[10,34,58])
  self.assertGreater(p['zoom'][10],1.05);self.assertGreater(p['zoom'][34],1.05)
  self.assertLess(p['zoom'][22],1.004);self.assertEqual(p['zoom'][90],1.)
  self.assertEqual(np.sign(p['x'][10]),-np.sign(p['x'][34]))
 def test_bounded(self):
  f={k:np.ones(200) for k in ('onset','bass','mid','energy')};p=camera_motion(f,24,1.5)
  self.assertLessEqual(np.max(np.abs(p['x'])),.05)
  self.assertLessEqual(np.max(p['zoom']),1.12)
if __name__=='__main__':unittest.main()
