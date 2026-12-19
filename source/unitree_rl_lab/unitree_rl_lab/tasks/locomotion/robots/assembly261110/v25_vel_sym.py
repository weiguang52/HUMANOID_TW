"""v20 with training velocity reweighting and mirror data augmentation."""
from . import runtime as rt
from . import v20_phase_gate_yaw235 as baseline

def configure(cfg):
    baseline.configure(cfg)
    expected = cfg.to_dict()
    assert cfg.events.root.func is rt.reset_root
    assert cfg.rewards.orientation.weight == -2.
    if cfg.eval_mode:
        assert cfg.events.push is None
    else:
        push = cfg.events.push
        assert push.interval_range_s == (8., 12.)
        assert push.params['velocity_range'] == {'x': (-.04, .04), 'y': (-.04, .04)}
        for name, old, new in [('linear', 3., 3.5), ('yaw', 2.35, 2.65)]:
            assert expected['rewards'][name]['weight'] == old
            expected['rewards'][name]['weight'] = new
            getattr(cfg.rewards, name).weight = new
    assert cfg.to_dict() == expected

check = baseline.check

AUGMENT = 'unitree_rl_lab.tasks.locomotion.robots.assembly261110.symmetry_v12:data_augmentation'

def configure_agent(agent):
    from isaaclab_rl.rsl_rl import RslRlSymmetryCfg
    assert agent.algorithm.symmetry_cfg is None
    agent.algorithm.symmetry_cfg = RslRlSymmetryCfg(
        use_data_augmentation=True, use_mirror_loss=False, data_augmentation_func=AUGMENT)
