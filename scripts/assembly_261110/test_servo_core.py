"""Executable unit gate against the actual TBC ServoBank, not a duplicated oracle."""
import sys,importlib.util
from pathlib import Path
import numpy as np,torch
from servo_core import *
TBC=Path(__file__).resolve().parents[3]/'Traditional_Balance_Control'
sys.path.insert(0,str(TBC))
from tbc.sim import ServoBank
from tbc.config import ActuationParams
def test_actual_tbc_equation():
 names=['left_hip_pitch_joint','Lfoot_joint','right_knee_pitch_joint','waist_yaw_joint','neck_pitch_joint','left_wrist_yaw_joint']
 bank=ServoBank(names,ActuationParams());rng=np.random.default_rng(22)
 q=rng.uniform(-3,3,(4096,len(names)));cmd=rng.uniform(-3,3,q.shape);qd=rng.uniform(-15,15,q.shape)
 want=bank.torque(cmd,q,qd)
 got=servo_torque(*(torch.from_numpy(x) for x in [cmd,q,qd]),stall_torques(names,dtype=torch.float64)).numpy()
 np.testing.assert_allclose(got,want,rtol=0,atol=3e-15)
 assert np.max(abs(got))<=.6
def test_delay_exact_step_and_reset():
 delay=PhysicsDelay(.010,.001,2,1,dtype=torch.float64)
 zero=torch.zeros((2,1),dtype=torch.float64);one=torch.ones_like(zero)
 for i in range(11):
  got=delay.push(one,initial=zero)
  torch.testing.assert_close(got,zero if i<10 else one,rtol=0,atol=0)
 delay.reset([0]);two=one*2
 out=delay.push(two,initial=zero)
 assert out[0,0]==0 and out[1,0]==1
 for _ in range(10):out=delay.push(two,initial=zero)
 torch.testing.assert_close(out,two,rtol=0,atol=0)
 delay.reset()
 assert not delay.valid.any()
def test_delay_matches_tbc_deque():
 from collections import deque
 for seconds in [0.,.005,.010]:
  steps=round(seconds/.001);old=deque([np.zeros((3,4)) for _ in range(steps+1)],maxlen=steps+1)
  new=PhysicsDelay(seconds,.001,3,4,dtype=torch.float64);rng=np.random.default_rng(56)
  for _ in range(100):
   x=rng.normal(size=(3,4));old.append(x.copy())
   y=new.push(torch.from_numpy(x),initial=torch.zeros((3,4),dtype=torch.float64))
   np.testing.assert_array_equal(y.numpy(),old[0])
def test_bad_delay_rejected():
 import pytest
 for seconds,dt in [(.005,.002),(-.01,.001),(.01,0.)]:
  with pytest.raises(ValueError):PhysicsDelay(seconds,dt,1,1)
