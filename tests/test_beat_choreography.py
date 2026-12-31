import unittest,numpy as np,cv2
from beat_choreography import choreography,parse_schedule,render_frame,transform_matrix,MODES
class ChoreoTest(unittest.TestCase):
 def features(self,n=144):
  f={k:np.zeros(n) for k in ('onset','bass','mid','treble','energy')}
  for k in f:f[k][::12]=1
  return f
 def test_editable_modes(self):
  f=self.features()
  for mode in MODES[1:]:
   p=choreography(f,24,mode)
   self.assertEqual(set(p['mode']),{mode})
   for k in ['roll','yaw','pitch','zoom','x','y']:self.assertTrue(np.isfinite(p[k]).all())
  p=choreography(f,24,'sequence','0:punch,2:rotate,4:tilt',offset=1)
  self.assertEqual(p['mode'][0],'punch')
  self.assertEqual(p['mode'][24],'rotate')
  self.assertEqual(p['mode'][72],'tilt')
 def test_roll_tilt_pan_and_pullback(self):
  f=self.features()
  p=choreography(f,24,'rotate');self.assertGreater(np.max(np.abs(p['roll'])),3)
  p=choreography(f,24,'tilt');self.assertGreater(np.max(np.abs(p['pitch'])),.025)
  p=choreography(f,24,'sweep');self.assertGreater(np.max(np.abs(p['x'])),.025)
  p=choreography(f,24,'pullback');self.assertGreater(p['zoom'][10]-p['zoom'][0],.09)
 def test_silence(self):
  f={k:np.zeros(48) for k in ('onset','bass','mid','treble','energy')}
  p=choreography(f,24,'orbit')
  self.assertTrue(np.all(p['zoom']==1) and np.all(p['x']==0) and np.all(p['roll']==0))
  a=np.uint8(np.arange(256).reshape(16,16));a=np.repeat(a[:,:,None],3,2)
  np.testing.assert_array_equal(render_frame(a,p,0),a)
 def test_guard_and_bounds(self):
  f=self.features();p=choreography(f,24,'orbit',intensity=1.2)
  w,h=576,320
  src=np.float32([[(0,0),(w-1,0),(w-1,h-1),(0,h-1)]])
  for i in range(len(p['zoom'])):
   m=transform_matrix(w,h,p,i,True);b=cv2.perspectiveTransform(src,np.linalg.inv(m))[0]
   self.assertGreaterEqual(b.min(),-.26)
   self.assertLessEqual(b[:,0].max(),w-.74);self.assertLessEqual(b[:,1].max(),h-.74)
 def test_schedule_validation(self):
  for x in ['1:sweep','0:bad','0:tilt,0:rotate','0:punch,-1:bounce']:
   with self.assertRaises(ValueError):parse_schedule(x)
if __name__=='__main__':unittest.main()
