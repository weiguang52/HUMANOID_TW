"""Render every active-joint trace without choosing only favorable cases."""
from pathlib import Path
import numpy as np,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[2]/'validation_artifacts/assembly_261110_stage0'
for prefix,label in [('servo_steps30','zero-boundary'),('servo_steps30_interior','interior')]:
 a=np.load(P/(prefix+'_isaac.npz'));b=np.load(P/(prefix+'_mujoco.npz'));names=a['joint_names'].tolist()
 for key,ylabel in [('joint_pos','position [rad]'),('motor_torque','motor torque [Nm]')]:
  fig,axs=plt.subplots(6,5,figsize=(22,20))
  t=np.arange(a[key].shape[1])*.001
  for i,(ax,name) in enumerate(zip(axs.flat,names)):
   ax.plot(t,a[key][i,:,i],label='Isaac',lw=1.4)
   ax.plot(t,b[key][i,:,i],label='MuJoCo',lw=1.2,ls='--')
   if key=='joint_pos':ax.plot(t,a['commands'][i,:,i],label='command',lw=.8,ls=':')
   err=np.max(np.abs(a[key][i,:,i]-b[key][i,:,i]))
   ax.set_title(name+'\nmax difference '+format(err,'.5g'),fontsize=9)
   ax.set_xlabel('time [s]');ax.set_ylabel(ylabel);ax.grid(alpha=.2)
  axs.flat[0].legend(fontsize=8)
  fig.suptitle('All 30 active-joint cases: '+label+' / '+key+'; fixed base, no gravity/contact; 0 PPO')
  fig.tight_layout(rect=(0,0,1,.98));fig.savefig(P/(prefix+'_'+key+'.png'),dpi=110);plt.close(fig)
a=np.load(P/'standing_isaac.npz');b=np.load(P/'standing_mujoco.npz');failed=np.load(P/'standing_isaac_unwritten_initial.npz')
t=np.arange(len(a['foot_fz']))*.001;fig,axs=plt.subplots(2,1,figsize=(11,8))
axs[0].plot(t,a['foot_fz'],label='Isaac explicit initial state')
axs[0].plot(t,b['foot_fz'],label='MuJoCo',ls='--')
axs[0].axhline(json.loads((P/'standing_mujoco.json').read_text())['weight_N'],label='weight',color='black',ls=':')
axs[0].set_ylabel('both foot Fz [N]')
axs[1].plot(t,a['root_state'][:,2],label='Isaac explicit initial state')
axs[1].plot(t,b['root_state'][:,2],label='MuJoCo',ls='--')
axs[1].plot(t,failed['root_state'][:,2],label='original initialization failure (retained)',alpha=.6)
axs[1].set_ylabel('root z [m]');axs[1].set_xlabel('time [s]')
for ax in axs:ax.grid(alpha=.2);ax.legend()
fig.suptitle('Actual 2s floating-base nominal hold, 0 PPO')
fig.tight_layout();fig.savefig(P/'standing_actual_comparison.png',dpi=120)
print('DYNAMIC_PLOTS_WRITTEN',flush=True)
