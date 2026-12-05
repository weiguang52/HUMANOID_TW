import json,numpy as np,pytest
from motion_contract import CONTRACT,map_native
c=json.loads(CONTRACT.read_text());names=c['joint_names'][:28]
def test_named_direct_mapping():
 b=np.array([c['limits'][n] for n in names]);x=np.random.default_rng(22).uniform(b[:,0],b[:,1],(32,28))
 order=np.random.default_rng(42).permutation(28);y=map_native(x[:,order],[names[i] for i in order])
 np.testing.assert_array_equal(y[:,:28],x);np.testing.assert_array_equal(y[:,28:],0)
@pytest.mark.parametrize('bad',['missing','duplicate','nan','limit'])
def test_reject_invalid_without_clipping(bad):
 n=names.copy();x=np.array([[sum(c['limits'][s])/2 for s in names]])
 if bad=='missing':n[-1]='unknown'
 if bad=='duplicate':n[-1]=n[0]
 if bad=='nan':x[0,0]=np.nan
 if bad=='limit':x[0,0]=c['limits'][names[0]][1]+1e-8
 with pytest.raises(ValueError):map_native(x,n)
