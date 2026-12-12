"""Measure actual two-foot loading, including quiet standing vs stalled gait."""
import numpy as np
import mujoco as mj
import diagnostic_s2s_probe as b

def measure(path):
    _,m,d,qa,da,_=b.make()
    with np.load(path) as data:
        q,tau=data['qpos'],data['tau']
    feet=[m.geom(side+'_sole_box').id for side in ('left','right')]
    floor=m.geom('floor').id
    force=np.zeros((len(q),2))
    f=np.zeros(6)
    for k,u in enumerate(tau):
        d.qfrc_applied[da]=u
        mj.mj_step(m,d)
        assert np.max(np.abs(d.qpos-q[k])) < 1e-8
        for h,c in enumerate(d.contact):
            if floor not in c.geom:continue
            for side,foot in enumerate(feet):
                if foot in c.geom:
                    mj.mj_contactForce(m,d,h,f)
                    force[k,side]+=abs((c.frame.reshape(3,3).T@f[:3])[2])
    both=force.min(1)>1.
    share=force[:,0]/np.maximum(force.sum(1),.01)
    return dict(both_gt1N=float(both.mean()),balanced_fraction=float((both&(share>=.4)&(share<=.6)).mean()))
