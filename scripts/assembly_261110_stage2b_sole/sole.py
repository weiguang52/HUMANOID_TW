from unitree_rl_lab.tasks.locomotion.robots.assembly261110 import v26_vel_sym_sep as frozen

def overlap(lat, fwd, dz):
    # Signed left minus right: crossed feet stay unsafe.
    return (lat < .034) & (fwd.abs() < .076) & (dz.abs() < .015)

def sole_collision(env):
    centers = frozen.centers(env)
    diff = centers[:, 0] - centers[:, 1]
    yaw = frozen.rt.heading_from_quat(env.scene["robot"].data.root_quat_w)
    fwd = yaw.cos()*diff[:, 0] + yaw.sin()*diff[:, 1]
    z = frozen.rw.sole_heights(env)
    return overlap(frozen.lateral(diff, yaw), fwd, z[:, 0]-z[:, 1])
