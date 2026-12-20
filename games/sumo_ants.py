"""Headless OpenAI sumo-ants-v0 port for the official MuJoCo Python bindings."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from games.deep_rl import ActionSpec, Blocked, SUMO_REV, Transition, TwoPlayer

XML = "world_body_arena.ant_body.ant_body.xml"
XML_SHA = "55b3dfa271467805b4dc55471318f7a03c354377c4aa6ab890018a25ceea6cf3"


class SumoAnts(TwoPlayer):
    features = 137
    actions = ActionSpec("continuous",8,-1.,1.)
    horizon = 500

    def __init__(self):
        try:
            import mujoco as mj
        except (ImportError,OSError) as exc:
            raise Blocked(f"MuJoCo dependency unavailable: {exc}") from exc
        file = Path(sys.prefix)/"share/deep-rl"/XML
        if not file.is_file() or sha256(file.read_bytes()).hexdigest() != XML_SHA:
            raise Blocked(f"Missing or changed upstream Sumo scene: {file}. See DEEP_RL.md")
        if mj.__version__ != "3.3.7":
            raise Blocked("Requires the tested mujoco==3.3.7")
        self.mj = mj
        # MuJoCo 3 accepts the signed decimal form of the same all-bits mask.
        xml = file.read_text().replace('conaffinity="0xffffffff"', 'conaffinity="-1"')
        self.model = m = mj.MjModel.from_xml_string(xml)
        self.data = mj.MjData(m)
        self.arena = m.geom("arena").id
        self.height = 2*m.geom_size[self.arena,1]
        self.torso = [m.body(f"agent{i}/torso").id for i in range(2)]
        self.bodies = [[j for j in range(m.nbody) if m.body(j).name.startswith(f"agent{i}/")]
                       for i in range(2)]
        self.owners = {j:i for i in range(2) for j in range(m.ngeom)
                       if m.geom(j).name.startswith(f"agent{i}/")}
        if ((m.nq,m.nv,m.nu) != (30,28,16) or not np.all(m.actuator_ctrlrange == [-1.,1.])
                or m.geom_conaffinity[self.arena] != -1 or m.opt.timestep != .003):
            raise Blocked("Unexpected Sumo model")
        self.metadata = dict(revision=SUMO_REV,xml=XML_SHA,mujoco=mj.__version__,frame_skip=5,
                             horizon=self.horizon,observations=self.features,actions=vars(self.actions),
                             payoff="terminal_zero_sum",contact_required=False,native_order=["agent0","agent1"])
        self.done = True

    def observations(self):
        d = self.data
        pos,vel = d.qpos.reshape(2,15),d.qvel.reshape(2,14)
        distances = self.radius-np.linalg.norm(pos[:,:2],axis=1)
        obs = []
        for i in range(2):
            row = np.concatenate([pos[i],vel[i],d.cfrc_ext[self.bodies[i]].clip(-1,1).ravel(),
                                  pos[1-i],pos[1-i,:2]-pos[i,:2],d.xmat[self.torso[i]],
                                  [self.radius,distances[i],distances[1-i],self.horizon-self.t]])
            if row.shape != (self.features,) or not np.isfinite(row).all():
                raise RuntimeError("Invalid Sumo observation")
            obs.append(row)
        return self.ordered(obs)

    def reset(self,seed,role=0):
        if role not in (0,1):
            raise ValueError("Invalid Sumo role")
        self.role,self.t,self.done,self.contact = role,0,False,False
        scene,arena = map(np.random.default_rng,np.random.SeedSequence(seed).spawn(2))
        m,d = self.model,self.data
        self.radius = arena.uniform(2.5,4.5)
        m.geom_size[self.arena,0] = self.radius
        self.mj.mj_resetData(m,d)
        d.qpos[:] += scene.uniform(-.1,.1,m.nq)
        d.qvel[:] += scene.normal(0,.1,m.nv)
        gap = .3+2.5/2
        for pos,bounds in zip(d.qpos.reshape(2,15),[(-self.radius+gap,-.3),(.3,self.radius-gap)]):
            pos[0] = arena.uniform(*bounds)
            bound = np.sqrt(self.radius**2-pos[0]**2)-gap
            pos[1] = arena.uniform(-bound,bound)
        self.mj.mj_forward(m,d)
        self.mj.mj_rnePostConstraint(m,d)
        return self.observations()

    def outcome(self):
        pos = self.data.qpos.reshape(2,15)
        fallen = pos[:,2] <= self.height+.3
        outside = np.linalg.norm(pos[:,:2],axis=1) > self.radius
        losing = fallen | outside
        terminal = bool(losing.any())
        timeout = self.t >= self.horizon and not terminal
        score = 0
        if terminal and losing.sum() == 1:
            score = 1 if losing[1] else -1
        return self.ordered((score,-score)),terminal,timeout

    def step(self,actions):
        self.validate(actions)
        m,d = self.model,self.data
        d.ctrl[:] = np.concatenate(self.ordered(actions))
        self.mj.mj_step(m,d,nstep=5)
        self.mj.mj_rnePostConstraint(m,d)
        self.t += 1
        for c in d.contact:
            if c.dist < 0 and {self.owners.get(c.geom1),self.owners.get(c.geom2)} == {0,1}:
                self.contact = True
        rewards,terminated,truncated = self.outcome()
        self.done = terminated or truncated
        return Transition(self.observations(),rewards,terminated,truncated)
