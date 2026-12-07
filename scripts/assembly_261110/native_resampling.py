"""50Hz sampling with pinned cpp14a9a993 leg-yaw numerical domain; no clipping."""
import numpy as np
PAIRS=((2,4),(8,10))
# include/leg_yaw_constraints.hpp kLegYawTolerance, not an acceptance relaxation.
LEG_YAW_TOLERANCE=1e-6
def valid_yaw(values):
 x=np.asarray(values)
 return all(np.all((x[:,h]*x[:,a]>=0)|(np.minimum(np.abs(x[:,h]),np.abs(x[:,a]))<=LEG_YAW_TOLERANCE)) for h,a in PAIRS)
def resample(values,source_t,target_t):
 x=np.asarray(values,dtype=np.float64);st=np.asarray(source_t);tt=np.asarray(target_t)
 if x.ndim!=2 or x.shape[1]!=28 or len(x)<2 or len(st)!=len(x) or not np.isfinite(x).all():raise ValueError('Expected finite T>=2 x28')
 if not np.isfinite(st).all() or not np.isfinite(tt).all() or np.any(np.diff(st)<=0) or np.any(tt<st[0]) or np.any(tt>st[-1]):raise ValueError('Invalid sampling timeline')
 if not valid_yaw(x):raise ValueError('Native output violates pinned cpp leg yaw domain')
 left=np.clip(np.searchsorted(st,tt,side='right')-1,0,len(x)-2)
 ratio=(tt-st[left])/(st[left+1]-st[left])
 a=x[left];b=x[left+1];out=a+ratio[:,None]*(b-a)
 # Exact interpolate_leg_yaw.hpp formula; both yaw axes cross zero together.
 for h,k in PAIRS:
  switch=(a[:,h]+a[:,k])*(b[:,h]+b[:,k])<0
  scale=np.where(ratio<=.5,1.-2.*ratio,2.*ratio-1.)
  endpoint=np.where((ratio<=.5)[:,None],a,b)
  for j in (h,k):out[switch,j]=(scale*endpoint[:,j])[switch]
 if not valid_yaw(out):raise ValueError('Sampled output violates pinned cpp leg yaw domain')
 return out
