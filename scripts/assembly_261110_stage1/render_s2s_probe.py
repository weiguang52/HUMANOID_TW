"""Render recorded MuJoCo qpos only; never rerun or modify controller."""
import os
os.environ['MUJOCO_GL']='egl'
from pathlib import Path
import json,xml.etree.ElementTree as ET
import numpy as np,mujoco,imageio.v2 as imageio
from PIL import Image,ImageDraw
from diagnostic_s2s_probe import STATE,EVIDENCE,CASES
tree=ET.parse(EVIDENCE/'robot.xml')
legend={'left':'0.05 0.35 0.95 1','right':'1.0 0.32 0.04 1','trunk':'0.10 0.65 0.35 1','head':'0.95 0.75 0.08 1'}
def visit(body,side='trunk'):
 name=body.get('name','')
 if name.startswith(('L','left')):side='left'
 elif name.startswith(('R','right')):side='right'
 elif name=='head':side='head'
 for geom in body.findall('geom'):
  if geom.get('group')=='1':geom.set('rgba',legend[side])
 for child in body.findall('body'):visit(child,side)
for b in tree.findall('./worldbody/body'):visit(b)
tree.write(EVIDENCE/'robot_colored.xml',encoding='unicode')
m=mujoco.MjModel.from_xml_path(str(EVIDENCE/'robot_colored.xml'));original=mujoco.MjModel.from_xml_path(str(EVIDENCE/'robot.xml'))
for name in ['body_mass','body_inertia','body_ipos','body_iquat','jnt_range','geom_pos','geom_size','geom_contype','geom_conaffinity','dof_armature','dof_damping','dof_frictionloss']:
 assert np.array_equal(getattr(m,name),getattr(original,name)),name
d=mujoco.MjData(m);renderer=mujoco.Renderer(m,height=600,width=800);option=mujoco.MjvOption();option.geomgroup[2:]=0
videos=STATE/'videos';videos.mkdir(exist_ok=True);entries=[];manifest=[]
for case,*_ in CASES:
 data=dict(np.load(STATE/(case+'.npz')));times=data['time'];duration=float(times[-1])
 row=json.loads((EVIDENCE/(case+'.json')).read_text())
 for view,azimuth in [('front',0),('side',90)]:
  path=videos/(case+'_'+view+'.mp4');fps=30;count=max(1,int(np.ceil(duration*fps-1e-7)))
  writer=imageio.get_writer(path,fps=fps,codec='libx264',quality=8,pixelformat='yuv420p',macro_block_size=2)
  for i in range(count):
   t=min(i/fps,duration);idx=min(np.searchsorted(times,t),len(times)-1);d.qpos[:]=data['qpos'][idx];mujoco.mj_forward(m,d)
   cam=mujoco.MjvCamera();cam.lookat[:]=[d.qpos[0],d.qpos[1],.23];cam.distance=1.05;cam.azimuth=azimuth;cam.elevation=-12
   renderer.update_scene(d,camera=cam,scene_option=option);im=Image.fromarray(renderer.render());draw=ImageDraw.Draw(im)
   draw.rectangle([0,0,800,56],fill=(245,245,245));draw.text((8,5),f'DIAGNOSTIC ONLY | {case} | {view} | t={times[idx]:.3f}s',fill='black');draw.text((8,22),'blue:left orange:right green:trunk yellow:head | recorded state replay',fill='black');draw.text((8,39),'translation-following camera, fixed world azimuth; turns are not always frontal',fill='black')
   if not row['survived']:draw.text((8,580),f"FIRST FAILURE {row['first_failure']['time_s']:.3f}s: {row['first_failure']['reasons']}",fill='red')
   writer.append_data(np.array(im))
  writer.close();manifest.append({'case':case,'view':view,'path':str(path),'frames':count,'fps':fps,'recorded_duration_s':duration})
 entries.append(f'<h2>{case}: {duration:.3f}s; '+str(row['first_failure'])+'</h2>'+''.join(f'<div>{v}<video controls width="650" src="{case}_{v}.mp4"></video></div>' for v in ['front','side']))
renderer.close()
(videos/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>MuJoCo diagnostic probe</title><h1>Diagnostic s2s probe — not Gate1B</h1><p>Raw recorded first episodes. Failed clips end at first failure, are not 20s success. Fixed world cameras follow translation. Blue left / orange right / green trunk / yellow head.</p>'+''.join(entries))
(EVIDENCE/'video_manifest.json').write_text(json.dumps(manifest,indent=2));print('VIDEOS_COMPLETE',len(manifest))
