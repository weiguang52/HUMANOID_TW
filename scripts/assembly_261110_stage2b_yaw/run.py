import argparse
import importlib.metadata
import json
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--mode",choices=["probe","train","play","align"],required=True)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app
import torch
import gymnasium as gym
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper,handle_deprecated_rsl_rl_cfg
from rsl_rl.runners import OnPolicyRunner
from unitree_rl_lab.tasks.locomotion.robots.assembly261110.rsl_rl_cfg import AssemblyRunnerCfg
from mimic import CASE,OUT,TASK,LAST,lengths,clip,HOME,configure,frozen,rt

def main():
    play = args.mode in ("play","align")
    assert bool(clip)==play
    cfg = configure(play)
    assert cfg.episode_length_s > (max(lengths)-1)*.02
    cfg.seed = 42
    cfg.scene.num_envs = {"probe":LAST+1,"train":4096,"play":1,"align":1}[args.mode]
    cfg.sim.device = args.device
    cfg.audit_path = str(OUT/(args.mode+".jsonl"))
    env = gym.make(TASK,cfg=cfg)
    base = env.unwrapped
    base.probe = args.mode=="probe"
    assert ("sole_collision" in base.termination_manager.active_terms)==(not play)
    obs,_ = env.reset()
    agent = AssemblyRunnerCfg()
    agent.device = args.device
    agent.save_interval = 500
    agent.algorithm.symmetry_cfg = None
    agent = handle_deprecated_rsl_rl_cfg(agent,importlib.metadata.version("rsl-rl-lib"))
    robot = base.scene["robot"]
    ids = rt.joint_ids(base)
    if base.probe:
        from sole import sole_collision, overlap
        assert not sole_collision(base).any()
        x=torch.tensor([[.033,.075,.014],[-.05,0.,0.],[.034,0.,0.],[0.,-.076,0.],[0.,0.,.015]])
        assert overlap(*x.T).tolist()==[True,True,False,False,False]
        assert torch.equal(base.start_frame,torch.arange(LAST+1,device=base.device))
        assert torch.equal(base.last_frame,torch.repeat_interleave(base.ends,torch.as_tensor(lengths,device=base.device)))
        assert torch.equal(base.ref["future"][base.ends,-16:],base.ref["q"][base.ends,12:28])
        print("CLIP_ENDS",base.ends.tolist(),flush=True)
        threshold=cfg.rewards.feet_too_near.params["min_dist"]
        assert threshold==0.042
        from mimic import track_yaw_tight
        assert base.reward_manager.get_term_cfg("yaw").func is track_yaw_tight
        err=robot.data.root_ang_vel_b[:,2]-obs["policy"][:,8]
        torch.testing.assert_close(track_yaw_tight(base),torch.exp(-16*err.square()))
        sep = frozen.feet_too_near(base,threshold)
        if CASE=="walk1828":
            print("SEPARATION",int((sep>0).sum()),float(sep.max()),float(sep[0]),flush=True)
        else:
            assert not sep.any(),sep.max()
        expected=robot.data.default_joint_pos[:,ids].clone()
        expected[:,12:28]=base.ref["q"][:,12:28]
        assert torch.allclose(robot.data.joint_pos[:,ids],expected,atol=1e-5)
        assert torch.allclose(obs["policy"][:,6:9],base.ref["cmd"])
        assert torch.allclose(obs["policy"][:,-64:],base.ref["future"])
        weights={k:base.reward_manager.get_term_cfg(k).weight for k in base.reward_manager.active_terms}
        assert "upper_deviation" not in weights and weights["linear"]==5 and weights["yaw"]==4 and weights["clearance"]==5
        assert set(base.termination_manager.active_terms)=={"tilt","low","torso_contact","end","sole_collision"}
        print("WEIGHTS",json.dumps(weights),flush=True)
        assert obs["policy"].shape[1]==165 and obs["critic"].shape[1]==168
        for _ in range(25):
            obs,r,*_ = env.step(torch.zeros((LAST+1,30),device=base.device))
            assert all(torch.isfinite(x).all() for x in (obs["policy"],obs["critic"],r))
        if CASE=="walk1828":
            base.nominal_test = True
            env.reset()
            info=frozen.audit(base)
            assert not sole_collision(base).any()
            print("SOLE_OK",LAST+1,flush=True)
            print("NOMINAL_DISTANCE",info["min_m"],threshold,flush=True)
            assert info["min_m"]>threshold
            penalty = frozen.feet_too_near(base,threshold)
            assert not penalty.any() and not sep.any()
            print("NOMINAL_OK",frozen.audit(base),flush=True)
        base.probe=False
        base.nominal_test=False
        obs,_=env.reset()
        mask=base.mix.clone()
        assert not sole_collision(base).any()
        cmd=base.constant_cmd.clone()
        fraction=mask.float().mean().item()
        standing=(cmd[mask]==0).all(1).float().mean().item()
        assert .30<fraction<.40 and .10<standing<.20
        assert ((cmd>=base.lo)&(cmd<=base.hi)).all()
        assert torch.allclose(obs["policy"][mask,6:9],cmd[mask])
        assert torch.allclose(obs["policy"][~mask,6:9],base.ref["cmd"][base.start_frame[~mask]])
        for _ in range(10):
            obs,r,*_=env.step(torch.zeros((LAST+1,30),device=base.device))
            assert all(torch.isfinite(x).all() for x in (obs["policy"],obs["critic"],r))
            assert torch.allclose(obs["policy"][base.mix,6:9],base.constant_cmd[base.mix])
        print("MIX_OK",fraction,standing,flush=True)
        print("PROBE_OK",LAST+1,obs["policy"].shape,obs["critic"].shape,flush=True)
    else:
        wrapped = RslRlVecEnvWrapper(env,clip_actions=1.)
        runner = OnPolicyRunner(wrapped,agent.to_dict(),log_dir=None if play else str(OUT),device=args.device)
        if args.mode!="play":
            from warm import transfer
            transfer(runner,obs)
        path = HOME/"train"/"model_final.pt"
        if play:
            from playback import evaluate
            if args.mode=="play":
                runner.load(str(path),map_location=args.device)
            evaluate(base,wrapped,runner,align=args.mode=="align")
        else:
            if CASE=="walk1828":
                assert "NOMINAL_OK" in (OUT/"probe.log").read_text()
                assert (OUT/"probe.exit").read_text().strip()=="0"
            assert not path.exists()
            runner.learn(num_learning_iterations=5000 if CASE=="walk1828" else 2000,init_at_random_ep_len=False)
            runner.save(str(path))
            print("TRAIN_OK",runner.current_learning_iteration,flush=True)
    env.close()

try:
    main()
finally:
    app.close(wait_for_replicator=False)
