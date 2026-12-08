"""Independent Stage1 configuration. Does not import or mutate old TW task cfg."""
import math
import isaaclab.sim as sim
from isaaclab.assets import ArticulationCfg,AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup,ObservationTermCfg as Obs,RewardTermCfg as Rew,TerminationTermCfg as Done,EventTermCfg as Event,SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Noise
from isaaclab.envs import mdp
from isaaclab_tasks.manager_based.locomotion.velocity.mdp.rewards import feet_slide
from . import runtime as rt,rewards as rw
NOM=rt.CONTRACT['nominal'];FEET=rt.FEET
@configclass
class SceneCfg(InteractiveSceneCfg):
 terrain=TerrainImporterCfg(prim_path='/World/ground',terrain_type='plane',collision_group=-1,physics_material=sim.RigidBodyMaterialCfg(static_friction=1.,dynamic_friction=1.,friction_combine_mode='multiply',restitution=0.))
 robot=ArticulationCfg(prim_path='{ENV_REGEX_NS}/Robot',spawn=sim.UsdFileCfg(usd_path=str(rt.ROOT/'assets/assembly_261110_mass_v2/usd/robot.usd'),activate_contact_sensors=True,articulation_props=sim.ArticulationRootPropertiesCfg(fix_root_link=False,enabled_self_collisions=False)),init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,NOM['root_pos'][2]),rot=tuple(NOM['root_quat_wxyz']),joint_pos=dict(zip(rt.NAMES,NOM['joint_pos'])),joint_vel={'.*':0.}),actuators={'servo':rt.TrainingServoCfg(joint_names_expr=['.*'])})
 contact_forces=ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Robot/.*',history_length=3,track_air_time=True,update_period=.001)
 light=AssetBaseCfg(prim_path='/World/light',spawn=sim.DomeLightCfg(intensity=750.))
@configclass
class Commands:
 base_velocity=rt.AssemblyCommandCfg(asset_name='robot',resampling_time_range=(8.,10.),rel_standing_envs=.3,rel_heading_envs=.8,heading_command=True,heading_control_stiffness=1.,debug_vis=False,ranges=rt.AssemblyCommandCfg.Ranges(lin_vel_x=(-.1,.25),lin_vel_y=(-.08,.08),ang_vel_z=(-.5,.5),heading=(-math.pi,math.pi)))
@configclass
class Actions:
 joint_positions=rt.BoundedPositionActionCfg(asset_name='robot',joint_names=rt.NAMES,preserve_order=True,scale=rt.SCALES,use_default_offset=True)
@configclass
class Observations:
 @configclass
 class Policy(ObsGroup):
  gyro=Obs(func=rt.sensed_gyro,scale=.2,noise=Noise(n_min=-.01,n_max=.01))
  gravity=Obs(func=rt.sensed_gravity,noise=Noise(n_min=-.01,n_max=.01))
  commands=Obs(func=mdp.generated_commands,params={'command_name':'base_velocity'})
  joint_pos=Obs(func=rt.sensed_q,noise=Noise(n_min=-.003,n_max=.003))
  joint_vel=Obs(func=rt.sensed_qd,scale=.05,noise=Noise(n_min=-.05,n_max=.05))
  applied_action=Obs(func=rt.applied_action)
  phase=Obs(func=rt.phase)
  def __post_init__(self):self.enable_corruption=True;self.concatenate_terms=True
 @configclass
 class Critic(ObsGroup):
  velocity=Obs(func=rt.true_velocity)
  gyro=Obs(func=rt.true_gyro,scale=.2)
  gravity=Obs(func=rt.true_gravity)
  commands=Obs(func=mdp.generated_commands,params={'command_name':'base_velocity'})
  joint_pos=Obs(func=rt.true_q)
  joint_vel=Obs(func=rt.true_qd,scale=.05)
  applied_action=Obs(func=rt.applied_action)
  phase=Obs(func=rt.phase)
 policy:Policy=Policy()
 critic:Critic=Critic()
@configclass
class Rewards:
 linear=Rew(func=rw.track_linear,weight=3.)
 yaw=Rew(func=rw.track_yaw,weight=2.)
 alive=Rew(func=mdp.is_alive,weight=.5)
 vertical=Rew(func=mdp.lin_vel_z_l2,weight=-2.)
 roll_pitch_velocity=Rew(func=mdp.ang_vel_xy_l2,weight=-.5)
 orientation=Rew(func=mdp.flat_orientation_l2,weight=-2.)
 height=Rew(func=mdp.base_height_l2,weight=-10.,params={'target_height':.272633})
 acceleration=Rew(func=mdp.joint_acc_l2,weight=-2.5e-7)
 action_rate=Rew(func=mdp.action_rate_l2,weight=-.02)
 limits=Rew(func=mdp.joint_pos_limits,weight=-5.)
 effort=Rew(func=rw.effort_fraction,weight=-.05)
 upper_deviation=Rew(func=mdp.joint_deviation_l1,weight=-.2,params={'asset_cfg':SceneEntityCfg('robot',joint_names=rt.NAMES[12:28],preserve_order=True)})
 gait=Rew(func=rw.gait_contact,weight=.5)
 clearance=Rew(func=rw.clearance,weight=.5)
 foot_flat=Rew(func=rw.foot_flat,weight=-.5)
 slip=Rew(func=feet_slide,weight=-.1,params={'asset_cfg':SceneEntityCfg('robot',body_names=FEET,preserve_order=True),'sensor_cfg':SceneEntityCfg('contact_forces',body_names=FEET,preserve_order=True)})
 nonfoot_contact=Rew(func=mdp.undesired_contacts,weight=-1.,params={'threshold':.3,'sensor_cfg':SceneEntityCfg('contact_forces',body_names=['(?!left_foot_terminal$|right_foot_terminal$).*'])})
@configclass
class Terminations:
 time_out=Done(func=mdp.time_out,time_out=True)
 low=Done(func=mdp.root_height_below_minimum,params={'minimum_height':.14})
 tilt=Done(func=mdp.bad_orientation,params={'limit_angle':.8})
 torso_contact=Done(func=mdp.illegal_contact,params={'sensor_cfg':SceneEntityCfg('contact_forces',body_names=['base_link','chest','head']),'threshold':.5})
@configclass
class Events:
 material=Event(func=mdp.randomize_rigid_body_material,mode='startup',params={'asset_cfg':SceneEntityCfg('robot',body_names='.*'),'static_friction_range':(.7,1.1),'dynamic_friction_range':(.6,1.),'restitution_range':(0.,0.),'num_buckets':64,'make_consistent':True})
 mass=Event(func=mdp.randomize_rigid_body_mass,mode='startup',params={'asset_cfg':SceneEntityCfg('robot',body_names=['base_link','head']),'mass_distribution_params':(.95,1.05),'operation':'scale','recompute_inertia':True})
 root=Event(func=rt.reset_root,mode='reset')
 joints=Event(func=mdp.reset_joints_by_scale,mode='reset',params={'position_range':(1.,1.),'velocity_range':(0.,0.)})
 push=Event(func=mdp.push_by_setting_velocity,mode='interval',interval_range_s=(8.,12.),params={'velocity_range':{'x':(-.04,.04),'y':(-.04,.04)}})
@configclass
class AssemblyEnvCfg(ManagerBasedRLEnvCfg):
 scene:SceneCfg=SceneCfg(num_envs=4096,env_spacing=1.2)
 observations:Observations=Observations()
 actions:Actions=Actions()
 commands:Commands=Commands()
 rewards:Rewards=Rewards()
 terminations:Terminations=Terminations()
 events:Events=Events()
 audit_path:str=''
 eval_mode:bool=False
 def __post_init__(self):
  self.decimation=20;self.sim.dt=.001;self.sim.render_interval=20;self.episode_length_s=20.
  self.sim.physics_material=self.scene.terrain.physics_material;self.sim.physx.gpu_max_rigid_patch_count=10*2**15
@configclass
class AssemblyPlayCfg(AssemblyEnvCfg):
 def __post_init__(self):
  super().__post_init__();self.scene.num_envs=16;self.eval_mode=True;self.observations.policy.enable_corruption=False
  self.events.mass=None;self.events.push=None
  self.events.material.params['static_friction_range']=(1.,1.);self.events.material.params['dynamic_friction_range']=(1.,1.)
