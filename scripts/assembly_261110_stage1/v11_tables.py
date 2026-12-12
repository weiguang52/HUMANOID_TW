from diagnostic_s2s_probe import *
O=ROOT/'validation_artifacts/assembly_261110_v11_physics'
B=STATE.parent/'cpu_v11_physics'
meta,m,d,qa,da,_=make()
names=meta['joint_names']
def fmt(a):return ' '.join('%.5f'%v for v in a)
with (O/'samples.md').open('w') as f:
 for c in ['stand','left005']:
  rows=json.load(open(O/(c+'.json')))['rows']
  selected=list(json.load(open(O/(c+'dq.json'))))[:5]
  ids=[names.index(i) for i in selected]
  print('##',c,'\n\nJoint order:',', '.join(selected),'\n\n~~~\ns engine z(m) roll pitch yaw(deg) | L R (N) | q(rad) | tau(Nm)',file=f)
  r=rows[0]
  print('0 shared',fmt(r['shared_nominal']),'| NA NA |',fmt(np.array(r['q'])[ids]),'| NA',file=f)
  for r in rows[1:]:
   if r['s'] in [.02,.04,.2,.5,.8,1,1.2,1.5,2]:
    for a,b in [('isaac','Isaac'),('mj','mj')]:
     print(r['s'],a,fmt(r[a]),'|',fmt(r[b+'Fz']),'|',fmt(np.array(r[a[0]+'q'])[ids]),'|',fmt(np.array(r[a[0]+'t'])[ids]),file=f)
  print('~~~',file=f)
stats={}
for c in ('stand','forward005','left005','turn_left03'):
 def read(v):return B/v/'1'/c/c
 z=np.load(read('nominal').with_suffix('.npz'))
 assert np.array_equal(z['qpos'],np.load(read('slide').with_suffix('.npz'))['qpos'])
 h=json.load(open(read('hard').with_suffix('.json')))
 stats[c]={k:h[k] for k in ['duration_s','mean_velocity_m_s','mean_yaw_rate_rad_s','xy_mae_m_s','yaw_mae_rad_s']}
 print(c,stats[c])
 for v in ('nominal','hard'):
  q=np.load(read(v).with_suffix('.npz'))['qpos'][:1000,qa]
  for part in ['ankle','hip']:
   ids=[i for i,n in enumerate(names) if part in n]
   p=abs(np.fft.rfft((q[:,ids]-q[:,ids].mean(0))*np.hanning(len(q))[:,None],axis=0))**2
   stats[c][v+part]=float(p[30:].sum()/p[1:].sum())
 print([round(k,6) for k in list(stats[c].values())[-4:]])
(O/'hard_metrics_and_spectra.json').write_text(json.dumps(stats,indent=2))
