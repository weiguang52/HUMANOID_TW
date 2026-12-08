"""Read-only TBC dependency, independent mass-v2 MJCF and load-test preregistration."""
from pathlib import Path
import sys,json,hashlib,xml.etree.ElementTree as ET,numpy as np,mujoco
from scipy.spatial.transform import Rotation
ROOT=Path('/root/gpufree-data/projects/HUMANOID_TW')
TBC=ROOT.parent/'Traditional_Balance_Control'
sys.path.insert(0,str(ROOT/'scripts/assembly_261110'))
from build_asset import inert,fmt
P=ROOT/'validation_artifacts/assembly_261110_mass_v2_closedloop'
P.mkdir(exist_ok=True)
src=TBC/'results/reference/silicone_sole_74x33_20261205/models/S74x33/robot.xml'
tree=ET.parse(src);r=tree.getroot();compiler=r.find('compiler')
meshroot=(src.parent/compiler.get('meshdir','.')).resolve()
for e in r.findall('./asset/mesh'):e.set('file',str((meshroot/e.get('file')).resolve()))
compiler.set('meshdir','.')
links={e.get('name'):e for e in ET.parse(ROOT/'assets/assembly_261110_mass_v2/robot.urdf').getroot().findall('link')}
changed=[]
for b in r.findall('.//body'):
 n=b.get('name')
 if n not in links:continue
 mass,c,I=inert(links[n],np.eye(4))
 e=b.find('inertial')
 assert e is not None
 e.attrib.clear();e.set('mass',fmt(mass));e.set('pos',fmt(c))
 e.set('fullinertia',fmt([I[0,0],I[1,1],I[2,2],I[0,1],I[0,2],I[1,2]]))
 changed.append(n)
assert len(changed)==31
dst=P/'robot.xml';ET.indent(r);tree.write(dst,encoding='utf-8',xml_declaration=True)
m=mujoco.MjModel.from_xml_path(str(dst));d=mujoco.MjData(m)
ref=np.load(ROOT/'validation_artifacts/assembly_261110_mass_v2/random100_cpu_fk.npz')
names=ref['joint_names'].tolist();linknames=ref['link_names'].tolist()
adr=np.array([m.jnt_qposadr[m.joint(n).id] for n in names]);positions=[];rotations=[]
for qs,pin in zip(ref['joint_pos'],ref['pin']):
 d.qpos[:]=0;d.qpos[3]=1;d.qpos[adr]=qs;mujoco.mj_forward(m,d)
 for n,T in zip(linknames,pin):
  b=m.body(n).id;positions.append(np.linalg.norm(d.xpos[b]-T[:3,3]));rotations.append(Rotation.from_matrix(T[:3,:3].T@d.xmat[b].reshape(3,3)).magnitude())
assert max(positions)<1e-5 and max(rotations)<1e-4,(max(positions),max(rotations))
assert abs(m.body_mass.sum()-1.0942063020317092)<1e-6
original=mujoco.MjModel.from_xml_path(str(src))
unchanged=[]
for field in ['geom_size','geom_pos','geom_quat','geom_type','geom_contype','geom_conaffinity','geom_friction','jnt_range','jnt_axis','jnt_pos','dof_armature','dof_damping','dof_frictionloss','site_pos','site_quat','actuator_trnid']:
 assert np.array_equal(getattr(m,field),getattr(original,field)),field
 unchanged.append(field)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
import subprocess
core={str(p.relative_to(TBC)):sha(p) for p in sorted((TBC/'tbc').glob('*.py'))}
nominal=TBC/'results/reference/upper_standing_20261204/knee_tolerance_standing/derived_reference.npz'
report=dict(source_model=str(src),source_model_sha256=sha(src),new_model_sha256=sha(dst),total_mass_kg=float(m.body_mass.sum()),changed_fields='31 link inertials only; mesh references made absolute without changing payloads',geometry_and_physics_arrays_unchanged=unchanged,random100_fk_position_m=max(positions),random100_fk_angle_rad=max(rotations),tbc_commit=subprocess.check_output(['git','-C',str(TBC),'rev-parse','HEAD'],text=True).strip(),tbc_core_sha256=core,tbc_tracked_status_before=subprocess.check_output(['git','-C',str(TBC),'status','--porcelain','--untracked-files=no'],text=True),nominal_source=str(nominal),nominal_sha256=sha(nominal),seeds=[0,42,123],ppo_steps=0,conditions=[dict(id='A',duration_s=2,speed_m_s=0,steps=100),dict(id='B',duration_s=20,speed_m_s=.05,steps=100)],controller='Unmodified NominalWalkingController; nominal first frame, step_min_lateral=.042, default balance gains; upper references disabled/zero, optional upper FFs off',torque_stall_Nm=.6,torque_saturation_threshold_fraction=.999,conditional_controls=[.8,1.0],conditional_control_rule='Only if baseline falls with clear prefall torque clipping evidence; correlation is not a proven unique cause. Never promote cap automatically.',source_comment='https://github.com/weiguang52/HUMANOID_TW/issues/23#issuecomment-7520200293')
assert not report['tbc_tracked_status_before']
(P/'preflight.json').write_text(json.dumps(report,indent=2)+'\n')
print('TBC_MASS_PREFLIGHT',report['total_mass_kg'],max(positions),max(rotations))
