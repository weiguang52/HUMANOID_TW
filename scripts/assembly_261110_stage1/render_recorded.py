import os
os.environ.setdefault('MUJOCO_GL','egl')
from pathlib import Path
import argparse,json,hashlib,subprocess
import numpy as np,mujoco,imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser();p.add_argument('--evaluation',type=Path,required=True);p.add_argument('--case',default='forward020');a=p.parse_args()
P=Path('/root/gpufree-data/datasets/practice9/assembly261110_stage1_issue23')
asset=P/'video_asset/precolored_visuals.xml';integrity=json.loads((asset.parent/'integrity.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(asset)==integrity['visual_xml_sha256']
r=json.loads((a.evaluation/'result.json').read_text());assert r['status']=='completed'
trial=next(t for t in r['trials'] if t['case']==a.case);idx=trial['env']
archive=np.load(a.evaluation/'trajectory.npz');data={k:archive[k] for k in ['valid','root','body_pos','body_quat']};archive.close();valid=data['valid'][:,idx];count=int(valid.sum());assert count>0
OUT=a.evaluation/'videos';OUT.mkdir(exist_ok=True)
m=mujoco.MjModel.from_xml_path(str(asset));d=mujoco.MjData(m)
mapping=[(m.body(n).mocapid[0],j) for j,n in enumerate(r['body_names'])]
assert len(mapping)==31 and all(i>=0 for i,j in mapping)
offset=np.r_[data['root'][0,idx,:2],0.]
cameras=[]
for azimuth in [0,90]:
 cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE
 cam.lookat[:]=[0,0,.22];cam.distance=.85;cam.azimuth=azimuth;cam.elevation=-8;cameras.append(cam)
renderer=mujoco.Renderer(m,480,480)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
video=OUT/(a.case+'_front_side.mp4')
duration=count*.02;frames=int(np.ceil(duration*30))
writer=imageio.get_writer(str(video),fps=30,codec='libx264',pixelformat='yuv420p',macro_block_size=1)
try:
 for frame in range(frames):
  step=min(int(frame/30/.02),count-1)
  for mocap,j in mapping:
   d.mocap_pos[mocap]=data['body_pos'][step,idx,j]-offset
   d.mocap_quat[mocap]=data['body_quat'][step,idx,j]
  mujoco.mj_forward(m,d)
  canvas=Image.new('RGB',(960,540),'white');draw=ImageDraw.Draw(canvas)
  draw.text((8,2),a.case+' | recorded Isaac physics | t='+format((step+1)*.02,'.2f')+'s | phase='+str(trial['phase']),font=font,fill='black')
  for col,cam in enumerate(cameras):
   cam.lookat[:2]=data['root'][step,idx,:2]-offset[:2];renderer.update_scene(d,cam);renderer.scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE]=False
   canvas.paste(Image.fromarray(renderer.render()),(col*480,30))
  draw.text((8,510),'World +X / +Y views; cameras track root XY | blue:left orange:right yellow:head green:torso',font=font,fill='black')
  draw.text((8,525),'Saved link poses only; no resimulation. First failure: '+str(trial['first_failure_s'])+' | not walking acceptance',font=font,fill='black')
  writer.append_data(np.asarray(canvas))
  if frame in [0,frames//2,frames-1]:canvas.save(OUT/(a.case+'_'+str(frame)+'.jpg'))
finally:writer.close();renderer.close()
probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=codec_name,pix_fmt,width,height,nb_read_frames,r_frame_rate,duration','-of','json',str(video)]))
stream=probe['streams'][0];assert int(stream['nb_read_frames'])==frames and stream['codec_name']=='h264' and stream['pix_fmt']=='yuv420p'
receipt={'video':str(video),'sha256':sha(video),'frames':frames,'duration_s':duration,'trial':trial,'asset_sha256':sha(asset),'trajectory_sha256':sha(a.evaluation/'trajectory.npz'),'encoding':stream,'visual_review':'pending','camera_semantics':'world-axis front+X and side+Y, camera translation tracks root XY; initial forward+X','scope':'exact saved link poses; original visual meshes; no dynamics'}
(OUT/(a.case+'_encoding.json')).write_text(json.dumps(receipt,indent=2)+'\n')
print('VIDEO_ENCODED',str(video),frames,flush=True)
