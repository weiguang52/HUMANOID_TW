"""v20 with training-only velocity reweighting and more frequent pushes."""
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
        push.interval_range_s = (2.5, 4.5)
        expected['events']['push']['interval_range_s'] = (2.5, 4.5)
    assert cfg.to_dict() == expected

check = baseline.check
