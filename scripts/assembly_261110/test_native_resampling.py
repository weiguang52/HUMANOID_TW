"""Compare adapter with compiled pinned C++ headers, including actual four clips."""
from pathlib import Path
import sys,json,hashlib,subprocess,io
import numpy as np
from native_resampling import resample,valid_yaw
def main():
 R=Path(__file__).resolve().parents[2];P=R/'validation_artifacts/assembly_261110_stage0'
 U=R.parent/'tw_retargeting_stage0_14a9a993/IKRetargeting_V3';D=R.parent/'stage0_dependencies'
 records={x['path']:x['sha'] for x in json.loads((U.parent/'upstream.json').read_text())['selected_blobs']}
 headers={}
 for n in ['core.hpp','leg_yaw_interpolation.hpp','leg_yaw_constraints.hpp']:
  p=U/'include'/n;b=p.read_bytes();sha=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
  assert sha==records['IKRetargeting_V3/include/'+n];headers[n]=hashlib.sha256(b).hexdigest()
 aa=[];bb=[];ratios=[];expected=[];clip_stats=[]
 def add(a,b,t):
  aa.append(a);bb.append(b);ratios.append(t);expected.append(resample(np.stack([a,b]),np.array([0.,1.]),np.array([t]))[0])
 for clip in ['000113','000672','000433','000071']:
  q=np.load(P/'retarget_native90'/clip/(clip+'.npy'));st=np.arange(len(q))/90.;tt=np.arange(int(np.floor(st[-1]*50+1e-8))+1)/50.
  idx=np.clip(np.searchsorted(st,tt,side='right')-1,0,len(q)-2);t=(tt-st[idx])/(st[idx+1]-st[idx])
  for i,r in zip(idx,t):add(q[i],q[i+1],r)
  opposite=[]
  for h,k in [(2,4),(8,10)]:
   m=q[:,h]*q[:,k]<0
   opposite.append(float(np.max(np.minimum(np.abs(q[m,h]),np.abs(q[m,k])))) if m.any() else 0.)
  clip_stats.append({'clip':clip,'frames50':len(tt),'maximum_opposite_sign_minor_angle_rad':max(opposite),'raw_sha256':hashlib.sha256((P/'retarget_native90'/clip/(clip+'.npy')).read_bytes()).hexdigest()})
 rng=np.random.default_rng(22)
 for i in range(500):
  a=rng.uniform(-1,1,28);b=rng.uniform(-1,1,28)
  for h,k in [(2,4),(8,10)]:
   sa=rng.choice([-1,1]);sb=rng.choice([-1,1]);a[[h,k]]=sa*np.abs(a[[h,k]]);b[[h,k]]=sb*np.abs(b[[h,k]])
   if i%7==0:a[k]=-sa*.999e-6
  for t in [0.,.25,.5,.75,1.]:add(a,b,t)
 input_text='\n'.join(' '.join(format(v,'.17g') for v in np.r_[t,a,b]) for t,a,b in zip(ratios,aa,bb))+'\n'
 result=subprocess.run([str(D/'resampling_cpp_check')],input=input_text,text=True,capture_output=True,check=True)
 cpp=np.loadtxt(io.StringIO(result.stdout));py=np.array(expected);error=float(np.max(np.abs(cpp[:,1:]-py)))
 assert np.all(cpp[:,0]==1) and error<1e-12
 bad=np.zeros((2,28));bad[:,2]=.1;bad[:,4]=-1.001e-6
 rejected=False
 try:resample(bad,[0.,1.],[0.])
 except ValueError:rejected=True
 assert rejected
 report={'passed':True,'queries':len(py),'adversarial_segments':500,'actual_clips':clip_stats,'cpp_max_abs_error_rad':error,'pinned_angular_domain_tolerance_rad':1e-6,'invalid_above_tolerance_rejected':rejected,'source_headers_sha256':headers,'raw_angles_modified':False,'physics_steps':0,'ppo_steps':0}
 (P/'native_resampling_cpp_audit.json').write_text(json.dumps(report,indent=2)+'\n')
 print('RESAMPLING_CPP_PARITY',report,flush=True)

if __name__=='__main__':main()
