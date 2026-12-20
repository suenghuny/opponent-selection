"""Matched Leduc PPO controls and exact training-only PFSP priorities."""
from time import perf_counter

import numpy as np
import torch

from algorithms.ppo import ActorCritic, PPOConfig, Step, update
from experiments.baseline_fixed import selections
from experiments.payoff_freeze import array_hash
from games.leduc import leduc
from games.spiel import SpielGame
from population.leduc_ood import require


def priorities(wins, function, alpha):
    w = np.asarray(wins, dtype=float)
    require(w.ndim == 1 and w.size > 0 and np.isfinite(w).all() and w.min() >= -1e-12
            and w.max() <= 1+1e-12 and alpha > 0, "Invalid win probabilities or exponent")
    w = np.clip(w, 0., 1.)
    if function == "hard":
        raw = (1-w)**alpha
    elif function == "variance":
        raw = w*(1-w)
    else:
        raise ValueError("Unknown PFSP variant")
    return raw, raw/raw.sum() if raw.sum() else np.full(len(w),1/len(w))


def snapshot(game, model):
    features = torch.tensor([s.information_state_tensor() for s in game.states], dtype=torch.float32)
    with torch.no_grad():
        dist,_ = model(features, torch.from_numpy(game.mask))
        policy = dist.probs.double().numpy()
    policy /= policy.sum(axis=1, keepdims=True)
    game.validate(policy)
    return policy


def episode(adapter, model, table, index, seat, chance, moves, enemy):
    state = adapter.game.new_initial_state()
    steps, cost = [], 0
    while not state.is_terminal():
        if state.is_chance_node():
            actions, p = zip(*state.chance_outcomes())
            action = int(chance.choice(actions,p=p))
        elif state.current_player() == seat:
            decision = adapter.decision(state,seat)
            action, log_prob, value = model.sample(decision,moves)
            steps.append(Step(decision,action,log_prob,value))
        else:
            row = index[state.information_state_string()]
            action = int(enemy.choice(3,p=table[row]))
        state.apply_action(action)
        cost += 1
    return (steps, adapter.terminal_payoffs(state)[seat]), cost


def learn(row, pool, settings, seed, pool_id, coeff, reaches, path):
    start = perf_counter()
    game, adapter = leduc(), SpielGame("leduc_poker")
    index = {key:i for i,key in enumerate(game.keys)}
    cfg = PPOConfig(**settings["ppo"])
    torch.manual_seed(seed)
    model = ActorCritic(adapter.feature_count, adapter.action_count, cfg.widths)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    streams = np.random.SeedSequence([settings["rollout_seed"],pool_id,seed]).spawn(4)
    chance,moves,enemy,shuffle = map(np.random.default_rng,streams)
    match = np.random.default_rng([settings["matchmaking_seed"],pool_id,seed])
    table = snapshot(game, model)
    initial = array_hash(table)
    q = np.array(row["weights"])
    curve, refreshes = [], []
    cost, estimate_seconds = 0, 0.
    for t in range(settings["rollouts"]):
        if row["method"].startswith("PFSP-") and t and t % settings["refresh_rollouts"] == 0:
            before = perf_counter()
            # Strict wins. The exact tree integration has zero sampled transitions.
            wins = game.outcomes(game.realization(table), reaches)[:,:,0].mean(axis=1)
            raw,q = priorities(wins,settings["function"],settings["alpha"])
            elapsed = perf_counter()-before
            estimate_seconds += elapsed
            refreshes.append(dict(rollout=t,snapshot=array_hash(table),wins=wins.tolist(),
                                  priorities=raw.tolist(),weights=q.tolist(),seconds=elapsed))
        trajectories, ids = [], []
        for i in range(settings["episodes_per_rollout"]):
            opponent = int(match.choice(len(pool),p=q))
            trajectory, transitions = episode(adapter,model,pool[opponent],index,i%2,chance,moves,enemy)
            trajectories.append(trajectory)
            ids.append(opponent)
            cost += transitions
        update(model,optimizer,trajectories,cfg,shuffle)
        table = snapshot(game, model)
        values = np.einsum("i,ij->j",game.realization(table),coeff)
        curve.append(dict(rollout=t,opponents=ids,weights=q.tolist(),transitions=cost,
                          native_returns=[reward for _,reward in trajectories],
                          train_payoff=float(values @ q),reference_payoff=float(values.mean())))
    torch.save(model.state_dict(),path)
    row.update(initial_policy_hash=initial,learner_seed=seed,optimizer="ppo",curve=curve,
               checkpoint=path.name,refreshes=refreshes,refresh_count=len(refreshes),
               updates=len(curve),episodes=len(curve)*settings["episodes_per_rollout"],
               final_weights=q.tolist(),train_payoff=curve[-1]["train_payoff"],
               training_interactions=cost,estimation_interactions=0,total_interactions=cost,
               exact_matchups=len(refreshes)*len(pool)*2,estimation_seconds=estimate_seconds,
               training_seconds=perf_counter()-start)
    return table


def train(cfg, inst, data, out):
    torch.set_num_threads(1)
    settings = cfg["pfsp"]
    require(settings["estimator"] == "exact" and settings["estimation_episodes"] == 0
            and settings["draw"] == "nonwin" and settings["roles"] == "alternating"
            and settings["episodes_per_rollout"] >= 2 and settings["episodes_per_rollout"]%2 == 0
            and 0 < settings["refresh_rollouts"] < settings["rollouts"] and settings["ppo"]["gamma"] == 1
            and settings["function"] in ("hard","variance"), "Unsupported PPO design")
    pool = data["pool"]
    reaches,coeff = leduc().coefficients(pool)
    rows = [r for r,_ in selections(cfg,inst,data)]
    rows.append(dict(method="PFSP-Hard-Full" if settings["function"]=="hard" else "PFSP-Variance-Full",
                     K=None,pool_size=len(pool),support=len(pool),selected_ids=list(range(len(pool))),
                     selection_seed=None,reference=data["target_weights"].tolist(),selection_seconds=0.,
                     weights=np.full(len(pool),1/len(pool)).tolist(),status="ok"))
    for seed in settings["learner_seeds"]:
        for j,base in enumerate(rows):
            row = dict(base,learner_seed=seed)
            policy = None
            if row["status"]=="ok":
                policy = learn(row,pool,settings,seed,inst["pool"],coeff,reaches,out/f"ppo-{seed}-{j}.pt")
            yield row,policy
