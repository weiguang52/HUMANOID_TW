"""Build separately precolored visual-only model from exact accepted URDF visuals."""
from pathlib import Path
import xml.etree.ElementTree as ET,json,hashlib,struct
from scipy.spatial.transform import Rotation
ROOT=Path('/root/gpufree-data/projects/HUMANOID_TW')
SOURCE=ROOT/'assets/assembly_261110/assembly_261110_30dof_s74x33.urdf'
OUT=Path('/root/gpufree-data/datasets/practice9/assembly261110_stage1_issue23/video_asset')
OUT.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
r=ET.parse(SOURCE).getroot();mj=ET.Element('mujoco',model='assembly261110_recorded_visuals')
ET.SubElement(mj,'compiler',angle='radian')
vis=ET.SubElement(mj,'visual');ET.SubElement(vis,'global',offwidth='960',offheight='540')
asset=ET.SubElement(mj,'asset');ET.SubElement(asset,'texture',type='skybox',builtin='gradient',rgb1='.78 .82 .88',rgb2='.9 .92 .95',width='256',height='256');world=ET.SubElement(mj,'worldbody')
ET.SubElement(world,'light',pos='0 -1 2',dir='0 0 -1',ambient='.6 .6 .6',diffuse='.7 .7 .7')
ET.SubElement(world,'geom',name='floor',type='plane',size='10 10 .01',rgba='.85 .87 .9 1',contype='0',conaffinity='0')
records=[]
for link in r.findall('link'):
 name=link.get('name')
 body=ET.SubElement(world,'body',name=name,mocap='true')
 color='.15 .45 .9 1' if 'left' in name else '.95 .4 .12 1' if 'right' in name else '.95 .78 .12 1' if ('head' in name or 'neck' in name) else '.25 .65 .4 1'
 for j,v in enumerate(link.findall('visual')):
  mesh=v.find('geometry/mesh');assert mesh is not None
  path=(SOURCE.parent/mesh.get('filename')).resolve();raw=path.read_bytes()
  count=struct.unpack('<I',raw[80:84])[0];assert len(raw)==84+50*count
  parts=[]
  if count<=180000:parts=[path]
  else:
   for start in range(0,count,180000):
    n=min(180000,count-start);part=OUT/(name+'_'+str(j)+'_'+str(start)+'.stl')
    part.write_bytes(raw[:80]+struct.pack('<I',n)+raw[84+50*start:84+50*(start+n)])
    parts.append(part)
  o=v.find('origin');xyz=o.get('xyz','0 0 0') if o is not None else '0 0 0'
  rpy=[float(x) for x in (o.get('rpy','0 0 0') if o is not None else '0 0 0').split()]
  q=Rotation.from_euler('xyz',rpy).as_quat();quat=' '.join(map(str,[q[3],*q[:3]]))
  for k,part in enumerate(parts):
   key=name+'_'+str(j)+'_'+str(k)
   ET.SubElement(asset,'mesh',name=key,file=str(part),scale=mesh.get('scale','1 1 1'),maxhullvert='4')
   ET.SubElement(body,'geom',name=key,type='mesh',mesh=key,pos=xyz,quat=quat,rgba=color,contype='0',conaffinity='0',group='1')
  records.append({'link':name,'source':str(path),'sha256':sha(path),'triangles':count,'parts':len(parts)})
p=OUT/'precolored_visuals.xml';ET.ElementTree(mj).write(p)
import mujoco
model=mujoco.MjModel.from_xml_path(str(p))
assert model.nmocap==31
receipt={'source_urdf_sha256':sha(SOURCE),'visual_xml_sha256':sha(p),'mocap_bodies':model.nmocap,'sources':records,'scope':'Original visual meshes, split only by triangle sequence; saved Isaac link poses, no dynamics. Colors stored in separate asset; original model unchanged.'}
(OUT/'integrity.json').write_text(json.dumps(receipt,indent=2)+'\n')
print('VISUAL_ASSET_OK',model.nmocap,model.ngeom)
