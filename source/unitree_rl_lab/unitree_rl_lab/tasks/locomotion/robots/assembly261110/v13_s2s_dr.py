"""Issue 23: mild training-only domain randomization on v11."""
from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg
from isaaclab.utils import configclass
from .yaw_weight_v11 import configure as baseline
from .v12_s2s_sym import V12Servo, V12ServoCfg, initialize_reset_velocity_limits


class MildServo(V12Servo):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Reuse the internal gain implementation and its single uniform draw.
        self.kp_scale.sub_(1.).mul_(.8).add_(1.)


@configclass
class MildServoCfg(V12ServoCfg):
    class_type: type = MildServo


def configure(cfg):
    baseline(cfg)
    if cfg.eval_mode:
        return
    cfg.events.v13_reset_velocity_limits = EventTermCfg(
        func=initialize_reset_velocity_limits, mode='startup')
    cfg.events.joints.func = mdp.reset_joints_by_offset
    cfg.events.joints.params = dict(position_range=(-.015, .015), velocity_range=(-.05, .05))
    cfg.events.push.interval_range_s = (4., 7.)
    cfg.events.material.params.update(static_friction_range=(.6, 1.1),
                                      dynamic_friction_range=(.5, 1.))
    cfg.scene.robot.actuators['servo'] = MildServoCfg(joint_names_expr=['.*'])
