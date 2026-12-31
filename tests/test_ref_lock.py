import unittest,numpy as np
from ideogram_deforum.flight import fly
class DriftPainter:
 def repaint(self,image,prompts,w,h,t,steps,seed,unknown):return np.minimum(image.astype(float)+18,255).astype(np.uint8)
 def paint(self,*args):raise AssertionError('first image')
class SourceAnchor(unittest.TestCase):
 def test_reference_lock(self):
  f=dict(W=256,H=256,max_frames=12,fps=24,animation_mode='2D',zoom='0:(1)',angle='0:(0)',strength_schedule='0:(.98)',diffusion_cadence=4,steps=8,noise_schedule='0:(0)',amount_schedule='0:(0)',color_coherence='None',optical_flow_cadence='None',prompts={0:'same'},margin=[0,0,0,0])
  im=np.full((256,256,3),70,np.uint8)
  base=list(fly(DriftPainter(),f,first=im))
  f['reference_lock']=.8;locked=list(fly(DriftPainter(),f,first=im))
  self.assertEqual(len(base),12)
  self.assertEqual(len(locked),12)
  self.assertLess(np.mean(np.abs(locked[-1][1].astype(float)-im)),np.mean(np.abs(base[-1][1].astype(float)-im))*.5)
if __name__=='__main__':unittest.main()
