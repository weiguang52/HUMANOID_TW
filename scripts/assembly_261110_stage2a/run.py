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
from mimic import CASE,OUT,TASK,LAST,configure,frozen,rt

def main():
    play = args.mode in ("play","align")
    cfg = configure(play)
    cfg.seed = 42
    cfg.scene.num_envs = {"probe":LAST+1,"train":4096,"play":1,"align":1}[args.mode]
    cfg.sim.device = args.device
    cfg.audit_path = str(OUT/(args.mode+".jsonl"))
    env = gym.make(TASK,cfg=cfg)
    base = env.unwrapped
    base.probe = args.mode=="probe"
    obs,_ = env.reset()
    agent = AssemblyRunnerCfg()
    agent.device = args.device
    agent.save_interval = 2000
    agent = handle_deprecated_rsl_rl_cfg(agent,importlib.metadata.version("rsl-rl-lib"))
    robot = base.scene["robot"]
    ids = rt.joint_ids(base)
    if base.probe:
        assert torch.equal(base.start_frame,torch.arange(LAST+1,device=base.device))
        sep = frozen.feet_too_near(base,.042)
        if CASE=="walk1828":
            print("SEPARATION",int((sep>0).sum()),float(sep.max()),float(sep[0]),flush=True)
        else:
            assert not sep.any(),sep.max()
        assert torch.allclose(robot.data.joint_pos[:,ids],base.ref["q"],atol=1e-5)
        assert obs["policy"].shape[1]==221 and obs["critic"].shape[1]==224
        for _ in range(25):
            obs,r,*_ = env.step(torch.zeros((LAST+1,30),device=base.device))
            assert all(torch.isfinite(x).all() for x in (obs["policy"],obs["critic"],r))
        if CASE=="walk1828":
            base.nominal_test = True
            env.reset()
            penalty = frozen.feet_too_near(base,.042)
            assert not penalty.any()
            print("NOMINAL_OK",frozen.audit(base),flush=True)
        print("PROBE_OK",LAST+1,obs["policy"].shape,obs["critic"].shape,flush=True)
    else:
        wrapped = RslRlVecEnvWrapper(env,clip_actions=1.)
        runner = OnPolicyRunner(wrapped,agent.to_dict(),log_dir=None if play else str(OUT),device=args.device)
        path = OUT/"model_final.pt"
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
            runner.learn(num_learning_iterations=2500 if CASE=="walk1828" else 2000,init_at_random_ep_len=False)
            runner.save(str(path))
            print("TRAIN_OK",runner.current_learning_iteration,flush=True)
    env.close()

try:
    main()
finally:
    app.close(wait_for_replicator=False)
