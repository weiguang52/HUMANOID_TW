from pathlib import Path
import json,xml.etree.ElementTree as ET,numpy as np,mujoco
ROOT=Path(__file__).resolve().parents[2];A=ROOT/'assets/assembly_261110';P=ROOT/'validation_artifacts/assembly_261110_stage0'
r=ET.parse(A/'assembly_261110_30dof_s74x33.urdf').getroot();mc=ET.SubElement(r,'mujoco');ET.SubElement(mc,'compiler',meshdir=str(A),discardvisual='true',fusestatic='false',balanceinertia='false');m=mujoco.MjModel.from_xml_string(ET.tostring(r,encoding='unicode'));rows=[]
for n in ['left_shoulder_roll_joint','right_shoulder_roll_joint','left_knee_pitch_joint','left_wrist_yaw_joint']:
 j=m.joint(n).id;rows.append({'name':n,'limited':bool(m.jnt_limited[j]),'range':m.jnt_range[j].tolist(),'limit_solref':m.jnt_solref[j].tolist(),'limit_solimp':m.jnt_solimp[j].tolist()})
(P/'servo_limit_solver_diagnosis.json').write_text(json.dumps({'mujoco':rows,'scope':'Original test soft-limit settings; no parameter modification'},indent=2)+'\n');print(rows)
