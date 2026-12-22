def start(meta):
    d.qpos[:7]=meta["root"][:7]
    d.qpos[qa]=meta["default"]
    d.qpos[np.asarray(qa)[upper]]=a["q"][0,upper]
    d.qvel[:]=0
    d.qvel[np.asarray(da)[upper]]=a["v"][0,upper]
    mj.mj_forward(m,d)
    sensor=sense(m,d,qa,da)
    adapter=Adapter(names,meta["default"],meta["limits"],sensor,gate_phase=True)
    adapter.applied=sensor[6:36].copy()
    adapter.command=Delay(10,adapter.applied)
    return sensor,adapter


def observe(adapter,sensor,i):
    return np.r_[adapter.observation(sensor,a["cmd"][i],i),a["future"][i]].astype(np.float32)
