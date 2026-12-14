"""V19 with a single change to yaw tracking weight."""
from . import v19_phase_gate as baseline

def configure(cfg):
    baseline.configure(cfg)
    before = cfg.to_dict()
    cfg.rewards.yaw.weight = 2.35
    after = cfg.to_dict()
    assert before['rewards']['yaw'].pop('weight') == 2.15
    assert after['rewards']['yaw'].pop('weight') == 2.35
    assert before == after

check = baseline.check
