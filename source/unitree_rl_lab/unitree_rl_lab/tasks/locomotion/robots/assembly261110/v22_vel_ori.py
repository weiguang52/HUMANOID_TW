"""Two-seed velocity and orientation experiment on the frozen v20 task."""
from . import v20_phase_gate_yaw235 as baseline

WEIGHTS = {"linear": (3.0, 3.5), "yaw": (2.35, 2.65), "orientation": (-2.0, -5.0)}

def configure(cfg):
    baseline.configure(cfg)
    expected = cfg.to_dict()
    for name, (old, new) in WEIGHTS.items():
        term = expected["rewards"][name]
        assert term["weight"] == old, name
        term["weight"] = new
        getattr(cfg.rewards, name).weight = new
    assert cfg.to_dict() == expected, "Unexpected change relative to v20"

check = baseline.check
