"""Deterministic geometric support-transfer reference; not PPO or a controller change."""
exec(open('scripts/assembly_261110_mass_v2/standing_mujoco.py').read().split('bank=ServoBank')[0])
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
leg=np.array(list(range(12))+[28,29])
bids=[m.body(n).id for n in ['left_foot_terminal','right_foot_terminal']]
p0=d.xpos[bids].copy();R0=d.xmat[bids].reshape(2,3,3).copy()
q0=target.copy();root0=d.qpos[:3].copy()
lower=np.array([m.jnt_range[m.joint(names[i]).id,0] for i in leg])
upper=np.array([m.jnt_range[m.joint(names[i]).id,1] for i in leg])
def solve(support,lift,prev):
 goals=p0.copy();goals[1-support,2]+=lift
 def residual(x):
  d.qpos[:3]=x[:3];d.qpos[qadr]=q0;d.qpos[qadr[leg]]=x[3:]
  mujoco.mj_forward(m,d)
  com=(d.xipos*m.body_mass[:,None]).sum(0)/m.body_mass.sum()
  pos=(d.xpos[bids]-goals).ravel()/.005
  rot=Rotation.from_matrix(R0.swapaxes(-1,-2)@d.xmat[bids].reshape(2,3,3)).as_rotvec().ravel()/.05
  return np.r_[pos,rot,(com[:2]-p0[support,:2])/.005,(x[3:]-q0[leg])*.01]
 result=least_squares(residual,prev,bounds=(np.r_[root0-.15,lower+1e-7],np.r_[root0+.15,upper-1e-7]),max_nfev=1000,xtol=1e-11,ftol=1e-11,gtol=1e-11)
 residual(result.x)
 com=(d.xipos*m.body_mass[:,None]).sum(0)/m.body_mass.sum()
 q=q0.copy();q[leg]=result.x[3:]
 return result.x,q,{'foot_position_error_m':float(np.linalg.norm(d.xpos[bids]-goals,axis=1).max()),'com_support_error_m':float(np.linalg.norm(com[:2]-p0[support,:2])),'optimizer_success':bool(result.success)}
trajectories=[];reports=[]
for support in [0,1]:
 xA,qA,a=solve(support,0.,np.r_[root0,q0[leg]])
 xB,qB,b=solve(support,.015,xA)
 assert max(a['foot_position_error_m'],b['foot_position_error_m'])<1e-4,(a,b)
 sequence=[]
 for tick in range(6000):
  t=tick*.001
  if t<1: q=q0
  elif t<3:
   u=(t-1)/2;u=u*u*(3-2*u);q=q0+(qA-q0)*u
  elif t<4:
   u=t-3;u=u*u*(3-2*u);q=qA+(qB-qA)*u
  else:q=qB
  sequence.append(q)
 trajectories.append(sequence)
 reports.append({'support':['left','right'][support],'transfer':a,'lift_15mm':b,'root_ik_transfer_m':xA[:3].tolist(),'root_ik_lift_m':xB[:3].tolist()})
np.savez_compressed(P/'lift_reference.npz',joint_names=np.array(names),targets=np.array(trajectories),dt=.001)
(P/'lift_reference.json').write_text(json.dumps({'ppo_steps':0,'scope':'Offline IK only. Dynamic test must start nominal, with floating base and motor targets only; IK root is never imposed.','cases':reports},indent=2))
print(reports)
