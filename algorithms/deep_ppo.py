"""CPU PPO for simultaneous play. Fixed preprocessing, no mutable opponent state."""
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Normal

from experiments.baseline_pfsp import priorities


def seed(root, *key):
    return int(np.random.SeedSequence([root, *key]).generate_state(1)[0])


def policy_hash(weights):
    h = sha256()
    for key, value in sorted(weights.items()):
        x = np.ascontiguousarray(value)
        h.update(str((key,x.shape,x.dtype.str)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


class ActorCritic(nn.Module):
    def __init__(self, features, spec, width, init):
        super().__init__()
        torch.manual_seed(init)
        self.spec = spec
        scale = torch.ones(features)
        if spec.kind == "continuous":
            scale[-1] = 1/500  # Sumo remaining episode steps
        self.register_buffer("scale", scale)
        self.body = nn.Sequential(nn.Linear(features,width), nn.Tanh(), nn.Linear(width,width), nn.Tanh())
        self.actor = nn.Linear(width,spec.size)
        self.critic = nn.Linear(width,1)
        if spec.kind == "continuous":
            self.log_std = nn.Parameter(torch.full((spec.size,),-.5))

    def frozen(self):
        return {k:v.detach().numpy().copy() for k,v in self.state_dict().items() if not k.startswith("critic.")}

    def forward(self, obs, action=None):
        h = self.body(obs*self.scale)
        logits, v = self.actor(h), self.critic(h).squeeze(-1)
        if self.spec.kind == "binary":
            dist = Bernoulli(logits=logits)
            if action is None:
                action = dist.sample()
            lp, entropy = dist.log_prob(action), dist.entropy()
        else:
            dist = Normal(logits, self.log_std.exp())
            scale = (self.spec.upper-self.spec.lower)/2
            center = self.spec.lower+scale
            if action is None:
                action = center+scale*dist.sample().tanh().clamp(-1+1e-6,1-1e-6)
            def density(x):
                z = ((x-center)/scale).clamp(-1+1e-6,1-1e-6)
                return dist.log_prob(torch.atanh(z))-torch.log(scale*(1-z.square()))
            lp = density(action)
            entropy = -density(center+scale*dist.rsample().tanh())
        return action, lp.sum(-1), entropy.sum(-1), v


def affine(policy, layer, h):
    # Avoid Accelerate GEMV's spurious floating-point flags on 64x64 layers.
    value = np.einsum("ij,j->i", policy[layer+".weight"], h, optimize=False) + policy[layer+".bias"]
    if not np.isfinite(value).all():
        raise ValueError(f"Nonfinite frozen policy activation in {layer}")
    return value


def act(policy, observation, rng, deterministic=False):
    if not np.isfinite(observation).all():
        raise ValueError("Nonfinite policy observation")
    if "gait" in policy:
        # Fixed feedback controller, using only the acting ant's joint state and relative x.
        target, gain, damping, drive = policy["gait"]
        joints = observation[7:15].reshape(4,2)
        velocity = observation[21:29].reshape(4,2)
        hip = drive*np.sign(observation[122])*np.array([1,-1,-1,1])
        ankle = target*np.array([1,-1,-1,1])
        torque = gain*(np.stack([hip,ankle],axis=1)-joints)-damping*velocity
        return torque[[3,0,1,2]].ravel().clip(-1,1)
    if "tracker" in policy:
        target, trigger, jump = policy["tracker"]
        x, _, _, _, bx, by, vx = observation[:7]
        offset = x-max(.25,bx+target*vx)
        return np.array([offset>trigger, offset < -trigger, abs(offset)<jump and by<1.3], dtype=np.int8)
    h = observation.astype(np.float32)*policy["scale"]
    for layer in ("body.0","body.2"):
        h = np.tanh(affine(policy,layer,h))
    logits = affine(policy,"actor",h)
    if "log_std" in policy:
        noise = 0 if deterministic else np.exp(policy["log_std"])*rng.normal(size=len(logits))
        if not np.isfinite(noise).all():
            raise ValueError("Nonfinite policy noise")
        return np.tanh(logits+noise).clip(-1+1e-6,1-1e-6)
    return ((logits>=0) if deterministic else (rng.random(len(logits)) < 1/(1+np.exp(-logits)))).astype(np.int8)


def play(env, a, b, game_seed, role, deterministic):
    obs = env.reset(game_seed,role)
    rng = [np.random.default_rng(seed(game_seed,i)) for i in (role,1-role)]
    score, length = 0.,0
    while True:
        actions = (act(a,obs[0],rng[0],deterministic),act(b,obs[1],rng[1],deterministic))
        step = env.step(actions)
        score += step.rewards[0]
        length += 1
        if sum(step.rewards) != 0:
            raise ValueError("Zero-sum contract failed")
        if step.done:
            return dict(seed=game_seed,role=role,steps=length,payoff=score,terminated=step.terminated,
                        truncated=step.truncated,win=int(score>0),draw=int(score==0),loss=int(score<0))
        obs = step.observations


def advantages(rewards, values, bootstrap, ends, gamma, lam):
    # TD bootstrap values are zero for natural terminals. Stop GAE at every reset.
    result = np.empty(len(rewards),dtype=np.float32)
    tail = 0.
    for i in reversed(range(len(rewards))):
        td = rewards[i]+gamma*bootstrap[i]-values[i]
        tail = td+gamma*lam*(1-ends[i])*tail
        result[i] = tail
    return result


def update(model, opt, batch, cfg, rng):
    obs,actions,old,values,rewards,bootstrap,ends = map(np.asarray,zip(*batch))
    adv = torch.tensor(advantages(rewards,values,bootstrap,ends,cfg["gamma"],cfg["gae_lambda"]))
    returns = adv+torch.tensor(values,dtype=torch.float32)
    adv = (adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
    obs,actions,old = [torch.tensor(x,dtype=torch.float32) for x in (obs,actions,old)]
    losses = []
    for _ in range(cfg["epochs"]):
        order = rng.permutation(len(batch))
        for start in range(0,len(order),cfg["minibatch"]):
            idx = order[start:start+cfg["minibatch"]]
            _,lp,entropy,v = model(obs[idx],actions[idx])
            ratio = (lp-old[idx]).exp()
            clipped = ratio.clamp(1-cfg["clip"],1+cfg["clip"])
            loss = (-torch.minimum(adv[idx]*ratio,adv[idx]*clipped).mean()
                    +cfg["value_coef"]*(v-returns[idx]).square().mean()-cfg["entropy"]*entropy.mean())
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite PPO loss")
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),cfg["grad_norm"],error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
    return float(np.mean(losses))


def draw(q, rng):
    return int(rng.choice(len(q),p=q))


def learn(env, opponents, q, cfg, init, budget, adaptive=False, self_play=False, *, checkpoints=(), on_checkpoint=None):
    started = perf_counter()
    ppo = cfg["ppo"]
    if checkpoints and (on_checkpoint is None or any(
            not 0 < step <= budget or step % ppo["rollout"] for step in checkpoints)):
        raise ValueError("Checkpoints require a callback and complete PPO rollouts")
    model = ActorCritic(env.features,env.actions,ppo["width"],init)
    opt = torch.optim.Adam(model.parameters(),lr=ppo["lr"])
    initial = policy_hash(model.frozen())
    match,shuffle = [np.random.default_rng(seed(init,j)) for j in (11,12)]
    torch.manual_seed(seed(init,13))
    obs,episode,total = None,0,0
    curve,episodes,refreshes = [],[],[]
    extra,est_seconds = 0,0.
    q = np.array(q,dtype=float)
    for rollout,start in enumerate(range(0,budget,ppo["rollout"])):
        if adaptive and rollout and rollout % cfg["pfsp"]["refresh_rollouts"] == 0:
            before = perf_counter()
            pf = cfg["pfsp"]
            table = model.frozen()
            # Estimation uses its own simulator instance. Never disturb an unfinished episode.
            from games.deep_rl import make
            estimator = make(cfg["game"])
            estimates = [[play(estimator,table,rho,seed(init,91,rollout,j),role,cfg["deterministic"])
                          for j in range(pf["per_role"]) for role in range(2)] for rho in opponents]
            wins = [float(np.mean([e["win"] for e in group])) for group in estimates]
            raw,q = priorities(wins,"hard",pf["alpha"])
            cost = sum(e["steps"] for group in estimates for e in group)
            elapsed = perf_counter()-before
            extra += cost
            est_seconds += elapsed
            refreshes.append(dict(rollout=rollout,snapshot=policy_hash(table),estimates=estimates,
                                  wins=wins,priorities=raw.tolist(),q=q.tolist(),steps=cost,seconds=elapsed))
        batch = []
        for _ in range(min(ppo["rollout"],budget-start)):
            if obs is None:
                role = episode%2
                game_seed = seed(init,21,episode)
                obs = env.reset(game_seed,role)
                idx = draw(q,match)
                enemy = model.frozen() if self_play else opponents[idx]
                enemy_rng = np.random.default_rng(seed(init,22,episode))
                episodes.append(dict(opponent=idx,hash=policy_hash(enemy),role=role,seed=game_seed,
                                     first_step=total,steps=0,native_return=0.,complete=False))
                episode += 1
            with torch.no_grad():
                action,lp,_,v = model(torch.tensor(obs[0],dtype=torch.float32))
            opposing = act(enemy,obs[1],enemy_rng,cfg["deterministic"])
            step = env.step((action.numpy(),opposing))
            with torch.no_grad():
                nxt = torch.tensor(step.observations[0],dtype=torch.float32)
                # Timeouts define the finite payoff horizon. Only a rollout cut continues.
                bootstrap = 0. if step.done else model.critic(model.body(nxt*model.scale)).item()
            if sum(step.rewards) != 0:
                raise ValueError("Zero-sum training contract failed")
            reward = float(step.rewards[0])
            batch.append((obs[0],action.numpy(),lp.item(),v.item(),reward,bootstrap,int(step.done)))
            total += 1
            episodes[-1]["native_return"] += reward
            episodes[-1]["steps"] += 1
            episodes[-1].update(complete=step.done,truncated=step.truncated)
            obs = None if step.done else step.observations
        loss = update(model,opt,batch,ppo,shuffle)
        curve.append(dict(steps=total,loss=loss,native_reward=sum(r[4] for r in batch),
                          discounted_reward=sum(ppo["gamma"]**i*r[4] for i,r in enumerate(batch)),
                          q=q.tolist(),episodes_started=episode))
        if not all(torch.isfinite(x).all() for x in model.parameters()):
            raise ValueError("Nonfinite parameters after PPO update")
        if total in checkpoints:
            completed = [e for e in episodes if e["complete"]]
            on_checkpoint(total, model.frozen(), len(completed),
                          sum(e["native_return"] for e in completed))
    elapsed = perf_counter()-started
    return model.frozen(),dict(init=init,initial_hash=initial,curve=curve,episodes=episodes,
                               refreshes=refreshes,learner_steps=total,match_steps=extra,total_steps=total+extra,
                               match_seconds=est_seconds,learner_seconds=elapsed-est_seconds,seconds=elapsed)
