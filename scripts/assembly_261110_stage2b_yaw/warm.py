from pathlib import Path
import hashlib
import torch


@torch.no_grad()
def transfer(runner, obs):
    ck=Path("/root/gpufree-data/datasets/practice9/assembly261110_stage1_issue23/v26_vel_sym_sep/0/v26_vel_sym_sep_seed0_v1/model_final.pt")
    digest=hashlib.sha256(ck.read_bytes()).hexdigest()
    assert digest=="99d0e05389736d755935ca8c8d9be6a3882c365645bd9d2c8ea8bbdddb017de9"
    old=torch.load(ck,map_location="cpu",weights_only=False)
    assert not runner.alg.optimizer.state and runner.current_learning_iteration==0
    for role,key,n in (("actor","policy",101),("critic","critic",104)):
        model=getattr(runner.alg,role)
        src=old[role+"_state_dict"]
        dst=model.state_dict()
        assert src.keys()==dst.keys()
        for k,t in dst.items():
            if k=="distribution.std_param":
                assert torch.allclose(t,torch.full_like(t,.2))
                continue
            if k=="mlp.0.weight":
                assert t.shape[1]==n+64
                t.zero_()
                t[:,:n].copy_(src[k])
            else:
                t.copy_(src[k])
            if role=="actor" and k in ("mlp.6.weight","mlp.6.bias"):
                t[12:28].zero_()
            assert torch.isfinite(t).all()
        model.load_state_dict(dst)
        x=obs[key][:32].cpu()
        def forward(z,params):
            for i in (0,2,4,6):
                z=torch.nn.functional.linear(z,params[f"mlp.{i}.weight"].cpu(),params[f"mlp.{i}.bias"].cpu())
                if i!=6:
                    z=torch.nn.functional.elu(z)
            return z
        expected=forward(x[:,:n],src)
        if role=="actor":
            expected[:,12:28]=0
        actual=forward(x,dst)
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-5)
        print("TRANSFER",role,digest,(actual-expected).abs().max().item(),flush=True)
