"""Explicit native coordinate mapping. Reject bad input; never silently clip."""
import json
from pathlib import Path
import numpy as np
CONTRACT=Path(__file__).resolve().parents[2]/'assets/assembly_261110/contract.json'
def map_native(values,names):
 c=json.loads(CONTRACT.read_text());expected=c['joint_names'][:28]
 if len(names)!=28 or len(set(names))!=28 or set(names)!=set(expected):raise ValueError('Native joint set differs from pinned contract')
 x=np.asarray(values)
 if x.ndim!=2 or x.shape[1]!=28 or len(x)<1 or not np.isfinite(x).all():raise ValueError('Expected finite nonempty [T,28]')
 order=[names.index(n) for n in expected];out=np.zeros((len(x),30),dtype=np.result_type(x.dtype,np.float64));out[:,:28]=x[:,order]
 bounds=np.array([c['limits'][n] for n in c['joint_names']])
 if np.any(out<bounds[:,0]) or np.any(out>bounds[:,1]):raise ValueError('Reference exceeds target joint limits; clipping prohibited')
 return out
