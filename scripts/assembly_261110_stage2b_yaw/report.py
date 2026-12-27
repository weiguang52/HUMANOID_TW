import json,hashlib,subprocess,os
from pathlib import Path
def read(p):return json.load(open(p))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def row(*a):print('| '+' | '.join(str(round(x,5)) if type(x)==float else str(x) for x in a)+' |')
def table(s):row(*s.split());row(*(['---']*len(s.split())))
ms=read('split.json')['motions']
print("""# Issue 25 Step 2B-4b

Frozen split, v26 seed0, seed42 x4096, 5000 updates. Train only: 35% independent constant command including 15% standing within mixed, v26 XY push, virtual collision termination (signed lateral <34mm, abs forward <76mm and abs lowest corner height difference <15mm), 42mm/-50, yaw sigma 0.25 weight 4. Final only, no push or mixing in evaluation. Forward percent uses full reference; heading aligned at start. Failed runs use observed prefix.

## 入库（距离 mm，速度 rad/s、m/s）""")
print('split SHA256',sha('split.json'))
table('ID 组 秒 峰速 z低 z高 SAT 前向峰值 yaw低 yaw高')
for m in ms:
 d=m['metrics'];assert d['clean'];row(m['id'],m['role'],(m['frames']-1)/50,d['speed'],d['zmin'],d['zmax'],d['overlap'],d['hi'][1],d['lo'][3],d['hi'][3])
tr=list(map(json.loads,open('train/train.jsonl')))
assert len(tr)==5000 and all(all(x['finite_'+k] for k in ['state','action','reward','observation']) for x in tr)
print('\n## 训练（5000 条有限性检查通过）')
table('轮次 平均步数 奖励 噪声 低位 倾斜 躯干接触 到尾 sole_collision%')
for d in read('milestones.json'):row(*[v if k!='sole_collision' else 100*v for k,v in d.items()])
for p in ['model_final.pt','policy.pt']:print('\n',p,sha('train/'+p))
for role in dict.fromkeys(m['role'] for m in ms):
 print(chr(10)+"## "+role+chr(10))
 table('ID 引擎 秒 完播% 抬脚L/Rmm 交替 前进% 航向均/峰° 上身MAErad 手L/Rmm 腿/上饱和% 足撞ms/总ms 最小横距mm')
 for m in ms:
  if m['role']!=role:continue
  k=m['id'];os.chdir(k)
  assert Path('exit').read_text().strip()=='0'
  f=read('final.json')
  for p in ['model_final.pt','policy.pt']:assert sha(p)==sha('../train/'+p)==f[p]
  def pair(x):return '/'.join('%.3f'%i for i in x)
  for e in ['isaac','mujoco']:
   a=f[e];l=read('lifts.json')['isaac' if e=='isaac' else 'states'];h=read('heading.json')[e];mj=e=='mujoco'
   row(k,e,a['seconds'],100*a['completion'],pair(l['peak_mm']),l['alternations'],100*h['forward_fraction'] if h['forward_fraction']!=None else '-',pair([h['aligned_yaw_mean_deg'],h['aligned_yaw_max_deg']]),a['upper_mae'],pair(a['hands_mm']),pair([100*a['lower_stall'],100*a['upper_stall']]),str(f['sole_contact_ticks'])+'/'+str(f['ticks']) if mj else '-',read('audit.json')['min_heading_mm'] if mj else '-')
  os.chdir('..')
print('\n## MuJoCo H264 800x600, server',os.getcwd(),'\n\nOriginal HumanML3D skeletons: original/index.json (20 fps, not synchronized).\n')
table('Path Frames SHA256')
for k in open('ids').read().split():
 f=read(k+'/final.json')
 for v in ['front.mp4','side.mp4']:
  p=k+'/'+v
  assert sha(p)==f[v]
  s=subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries','stream=codec_name,nb_read_frames','-of','csv=p=0',p]).decode().strip()
  assert s=='h264,'+str(round(f['mujoco']['seconds']*50)+1),s
  row(p,s.split(',')[1],f[v])
print('\n## Step 2B-1 vs 2B-2 vs 2B-3 vs 2B-4b (single seed, no isolation of individual changes)\n')
table('Step Group Isaac MuJoCo Both FootContactTicks TotalTicks Std')
for i,b in enumerate([Path('../assembly_261110_stage2b_step1'),Path('../assembly_261110_stage2b_step2'),Path('../assembly_261110_stage2b_step3'),Path('.')],1):
 for group in ['train','test']:
  fs=[read(b/k/'final.json') for k in read('split.json')[group]]
  a,c=([f[e]['completion']>=1 for f in fs] for e in ['isaac','mujoco'])
  row('4b' if i==4 else i,group,sum(a),sum(c),sum(x and y for x,y in zip(a,c)),sum(f['sole_contact_ticks'] for f in fs),sum(f['ticks'] for f in fs),read(b/'milestones.json')[-1]['noise_std'])
print('\n## Turns (mean aligned yaw error, degrees; check completion before comparison)\n')
table('Clip Engine 2B-1 2B-2 2B-3 2B-4b')
for k in ['002707','000879','001646','012196']:
 for e in ['isaac','mujoco']:
  row(k,e,*[read(b/k/'heading.json')[e]['aligned_yaw_mean_deg'] for b in [Path('../assembly_261110_stage2b_step1'),Path('../assembly_261110_stage2b_step2'),Path('../assembly_261110_stage2b_step3'),Path('.')]])
import csv
print('\n## Directional gain (4a definition, |command| > 0.15 rad/s)\n')
print('Compare counts first: early stops only cover the surviving prefix. near_pct uses the historical 45 mm diagnostic band, not the current penalty.\n')
table('Clip Engine N3 N4b Gain3 Gain4b Residual3 Residual4b')
def gains(path):
    return {(v['clip'],v['engine']):v for v in csv.DictReader(open(path)) if v['mask']=='all'}
old=gains('../assembly_261110_stage2b_step4a/turns.csv')
new=gains('turns.csv')
assert old.keys()==new.keys() and len(new)==8
for key in old:
    row(*key,*[z[key][field] for field in ['n','gain','residual'] for z in [old,new]])
