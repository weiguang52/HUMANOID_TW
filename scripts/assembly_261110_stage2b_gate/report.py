import json,hashlib,subprocess,os
from pathlib import Path
def read(p):return json.load(open(p))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def row(*a):print('| '+' | '.join(str(round(x,5)) if type(x)==float else str(x) for x in a)+' |')
def table(s):row(*s.split());row(*(['---']*len(s.split())))
import re,sys
from statistics import mean
V=Path('validation_artifacts').resolve()
def verify(seed):
    os.chdir(V/('assembly_261110_stage2b_step4b' if seed==42 else f'assembly_261110_stage2b_gate_seed{seed}'))
    assert sha('split.json')=='48fd31de19f5a68f7bcb9f4828460be2d66922860739f769bc32bed2ca7c56e8'
    s=read('split.json')
    probe=Path('train/probe.log').read_text()
    assert 'SOLE_OK 4218' in probe and 'NOMINAL_OK' in probe
    log=Path('train/train.log').read_text()
    assert 'TRAIN_OK 4999' in log and log.count('99d0e05389736d755935ca8c8d9be6a3882c365645bd9d2c8ea8bbdddb017de9')>=2
    assert [x['update'] for x in read('milestones.json')]==list(range(500,5001,500))
    results=[seed];errors=[];hits=ticks=0
    for role in ('train','test'):
        complete=0;mae=[]
        for k in s[role]:
            f=read(k+'/final.json')
            pair=list(map(float,re.findall(r'float32\(([^)]+)\)',Path(k+'/errors.log').read_text())))
            assert len(pair)==2 and max(pair)<1e-4
            errors.append(pair)
            complete+=all(f[e]['completion']==1 for e in ('isaac','mujoco'))
            mae.extend(f[e]['upper_mae'] for e in ('isaac','mujoco'))
            hits+=f['sole_contact_ticks'];ticks+=f['ticks']
        results.extend([complete,mean(mae)])
    return results+[hits,ticks,*map(max,zip(*errors)),sha('train/model_final.pt'),sha('train/policy.pt')]

def details(seed):
    ms=read('split.json')['motions']
    print('\n# Seed',seed,'\n')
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

if '--check42' in sys.argv:
    print(verify(42))
    details(42)
    sys.exit()
rows=[verify(s) for s in (42,0,123)]
print('# Stage 2B formal gate | 1d9db522 frozen, seed42 reused\n')
table('Seed Train/8 MAE Test/3 MAE Contacts Ticks MaxObs MaxAction')
for x in rows:row(*x[:7],*(f"{v:.8e}" for v in x[7:9]))
_,a,b,c,d,h,t,*_=zip(*rows)
ok=sum(a)>=22 and sum(c)>=7 and sum(h)/sum(t)<.001 and max(mean(b),mean(d))<.065
print('\nPASS' if ok else '\nFAIL',sum(a),'/24 train,',sum(c),'/9 held out, collisions',sum(h),'/',sum(t),'MAE rad',mean(b),mean(d))
print('\nThresholds: 22/24 and 7/9 dual completions, <0.1% physical ticks, both MAEs <0.065 rad, all initial errors <1e-4. Equal weight per engine and clip including observed prefixes.')
best=min(rows,key=lambda x:(-x[1]-x[3],x[5]!=0,8*x[2]+3*x[4]))
print('\nRepresentative seed',best[0],'by completions, zero contacts, lowest mean MAE. Pending review.\n\nmodel_final.pt',best[-2],'\n\npolicy.pt',best[-1])
for x in rows:
    verify(x[0])
    details(x[0])
