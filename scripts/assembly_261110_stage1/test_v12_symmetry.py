"""Numerical mirror tests against the accepted Stage0 joint reflection contract."""
from pathlib import Path
import importlib.util,json,torch
from tensordict import TensorDict
ROOT=Path(__file__).resolve().parents[2]
path=ROOT/'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/assembly261110/symmetry_v12.py'
spec=importlib.util.spec_from_file_location('sym',path);sym=importlib.util.module_from_spec(spec);spec.loader.exec_module(sym)
torch.manual_seed(42);errors={}
for dim in [101,104]:
 x=torch.randn(2048,dim);y=sym.mirror_observation(x);z=sym.mirror_observation(y)
 errors['double_obs_'+str(dim)]=float(abs(z-x).max())
 o=dim-101
 assert torch.equal(y[...,o:o+3],x[...,o:o+3]*torch.tensor([-1,1,-1]))
 assert torch.equal(y[...,o+3:o+6],x[...,o+3:o+6]*torch.tensor([1,-1,1]))
 assert torch.equal(y[...,o+6:o+9],x[...,o+6:o+9]*torch.tensor([1,-1,-1]))
 assert torch.equal(y[...,-2:],-x[...,-2:])
 if o:assert torch.equal(y[...,:3],x[...,:3]*torch.tensor([1,-1,1]))
 nominal=x.new_tensor(sym.NOM['joint_pos']);sign=x.new_tensor(sym.SIGN)
 q=x[...,o+9:o+39]+nominal;expected=q[...,sym.PERM]*sign
 errors['absolute_joint_contract_'+str(dim)]=float(abs(y[...,o+9:o+39]+nominal-expected).max())
a=torch.randn(2048,30);b=sym.mirror_joints(a,action=True)
errors['double_action']=float(abs(sym.mirror_joints(b,action=True)-a).max())
nom=a.new_tensor(sym.NOM['joint_pos']);scale=a.new_tensor(sym.SCALE);sign=a.new_tensor(sym.SIGN)
errors['absolute_target_contract']=float(abs((b*scale+nom)-(a*scale+nom)[...,sym.PERM]*sign).max())
assert torch.equal(scale,scale[sym.PERM])
td=TensorDict({'policy':torch.randn(64,101),'critic':torch.randn(64,104)},batch_size=[64])
aug,acts=sym.data_augmentation(None,td,a[:64])
assert aug.batch_size==torch.Size([128]) and acts.shape==(128,30)
assert torch.equal(aug['policy'][:64],td['policy']) and torch.equal(acts[:64],a[:64])
only_obs,none=sym.data_augmentation(None,td,None);assert none is None
none,only_actions=sym.data_augmentation(None,None,a[:64]);assert none is None
assert all(v<1e-6 for v in errors.values()),errors
out=ROOT/'validation_artifacts/assembly_261110_v12_s2s_sym';out.mkdir(exist_ok=True)
report={'passed':True,'errors':errors,'policy_dim':101,'critic_dim':104,'action_dim':30,'samples':2048,'contract':'validation_artifacts/assembly_261110_stage0/mirror_contract.json','nominal_is_not_exactly_symmetric':True,'implementation':'physical absolute-angle mirror, with affine offsets when converting default-relative joints and normalized targets','offset_rad_max':float(abs(sign*nom[sym.PERM]-nom).max()),'limitations':['preserved Stage0 geometry has small mirror residuals','fixed asymmetric default makes clipped normalized action box not exactly invariant; augmented PPO Gaussian actions remain unbounded']}
(out/'mirror_unit_test.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
