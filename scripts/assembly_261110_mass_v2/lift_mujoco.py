"""Floating-base 15mm lift load diagnostic with the unchanged TBC ServoBank."""
exec(open('scripts/assembly_261110_mass_v2/standing_mujoco.py').read().split('bank=ServoBank')[0])
from scipy.spatial.transform import Rotation
ref=np.load(P/'lift_reference.npz')
bids=[m.body(n).id for n in ['left_foot_terminal','right_foot_terminal']]
def soles():
 out=[]
 for b in bids:
  z=[]
  for g in range(m.ngeom):
   if m.geom_bodyid[g]!=b:continue
   if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
    mesh=m.geom_dataid[g];v=m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh]+m.mesh_vertnum[mesh]]
    z.extend((v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g])[:,2])
   elif m.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX:
    import itertools
    v=np.array(list(itertools.product([-1,1],repeat=3)))*m.geom_size[g]
    z.extend((v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g])[:,2])
  out.append(min(z))
 return out
reports=[]
for case in range(2):
 mujoco.mj_resetData(m,d);d.qpos[:3]=state['root_pos'];d.qpos[3:7]=state['root_quat_wxyz'];d.qpos[qadr]=target;mujoco.mj_forward(m,d)
 bank=ServoBank(names,ActuationParams());buf=deque([target.copy() for _ in range(11)],maxlen=11)
 roots=[];qs=[];torques=[];heights=[];forces=[]
 for tick,cmd in enumerate(ref['targets'][case]):
  buf.append(cmd.copy());tau=bank.torque(buf[0],d.qpos[qadr],d.qvel[dadr]);d.qfrc_applied[dadr]=tau;mujoco.mj_step(m,d)
  fz=np.zeros(2)
  for i in range(d.ncon):
   c=d.contact[i];g1,g2=int(c.geom1),int(c.geom2)
   if 'ground' not in [m.geom(g1).name,m.geom(g2).name]:continue
   other=g2 if m.geom(g1).name=='ground' else g1;b=int(m.geom_bodyid[other])
   if b in bids:
    f=np.zeros(6);mujoco.mj_contactForce(m,d,i,f);fz[bids.index(b)]+=abs((c.frame.reshape(3,3).T@f[:3])[2])
  roots.append(d.qpos[:7].copy());qs.append(d.qpos[qadr].copy());torques.append(tau.copy());heights.append(soles());forces.append(fz)
 arrays=dict(root_state=np.array(roots),joint_pos=np.array(qs),motor_torque=np.array(torques),sole_min_z=np.array(heights),foot_fz=np.array(forces),joint_names=np.array(names),dt=.001)
 np.savez_compressed(P/('lift_mujoco_'+['left','right'][case]+'.npz'),**arrays)
 tail=arrays['sole_min_z'][-1000:,1-case]
 tilt=Rotation.from_quat(arrays['root_state'][:,[4,5,6,3]]).as_matrix()[:,2,2]
 reports.append({'support':['left','right'][case],'duration_s':6,'swing_sole_tail_mean_m':float(tail.mean()),'swing_sole_tail_min_m':float(tail.min()),'root_final_z_m':float(roots[-1][2]),'root_min_z_m':float(arrays['root_state'][:,2].min()),'max_tilt_deg':float(np.rad2deg(np.arccos(np.clip(tilt,-1,1))).max()),'support_tail_force_N':float(arrays['foot_fz'][-1000:,case].mean()),'swing_tail_force_N':float(arrays['foot_fz'][-1000:,1-case].mean()),'leg_peak_Nm':float(np.abs(arrays['motor_torque'][:,:12]).max()),'joint_torque_metrics':[{'joint':n,'peak_Nm':float(np.abs(arrays['motor_torque'][:,i]).max()),'tail_mean_abs_Nm':float(np.abs(arrays['motor_torque'][-1000:,i]).mean()),'fraction_near_stall_cap':float((np.abs(arrays['motor_torque'][:,i])>=.99*.6).mean())} for i,n in enumerate(names) if i<12 or n in ['Lfoot_joint','Rfoot_joint']]})
(P/'lift_mujoco.json').write_text(json.dumps({'ppo_steps':0,'leg_stall_Nm':.6,'cases':reports},indent=2))
print([{k:v for k,v in r.items() if k!='joint_torque_metrics'} for r in reports])
