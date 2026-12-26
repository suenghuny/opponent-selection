"""SlimeVolley GA and serial estool-style pycma training."""
import numpy as np

from games.sb3_slime import Native
from policies.multi_slime import Actor, mlp


class Tournament:
    def __init__(self, config):
        self.rng = np.random.RandomState(config["seed"])
        self.population = self.rng.normal(size=(128, 273)) * .5
        self.streak = np.zeros(128, dtype=int)
        self.env = Native()
        self.env.seed(config["seed"])
        self.opponent = None

    def update(self, left, right, score):
        noise = self.rng.normal(size=273) * .1
        if score == 0:
            self.population[left] += noise
            return
        loser, winner = (left, right) if score > 0 else (right, left)
        self.population[loser] = self.population[winner] + noise
        self.streak[loser] = self.streak[winner]
        self.streak[winner] += 1

    def advance(self):
        left, right = self.rng.choice(128, 2, replace=False)
        a, b = [mlp(self.population[i], "ga-selfplay") for i in (right, left)]
        env = self.env
        x, y = env.reset(), env.game.agent_left.getObservation()
        score = 0
        while True:
            x, reward, done, info = env.step(a.act(x), otherAction=b.act(y))
            y = info["otherObs"]
            score += reward
            if done:
                break
        self.opponent = b
        self.update(left, right, score)
        return dict(steps=env.t, games=1, fitness=float(score), left=int(left), right=int(right))

    def representative(self):
        i = self.streak.argmax()
        return [self.population[i].tolist(), int(self.streak[i])]


class Evolution:
    def __init__(self, config):
        import cma
        self.method = config["method"]
        opts = config["evolution"]
        self.size, self.repeats = opts["size"], opts["repeats"]
        self.period = opts["period"]
        self.survival_bonus = opts["survival_bonus"] if self.method == "cma" else 0.
        self.generation = 0
        self.rng = np.random.RandomState(config["seed"])
        self.es = cma.CMAEvolutionStrategy(np.zeros(743), opts["sigma"], {
            "popsize": self.size, "seed": config["seed"], "verbose": -9,
            "verb_log": 0, "randn": self.rng.randn})
        self.best, self.record = None, None
        self.opponent = None

    def fitness(self, params, seed):
        actor = mlp(params, self.method)
        coop = self.method == "cma-selfplay"
        other = mlp(params, self.method) if coop else Actor("rnn")
        env = Native()
        env.seed(int(seed))
        total = steps = 0
        for _ in range(self.repeats):
            x, y = env.reset(), env.game.agent_left.getObservation()
            done = False
            while not done:
                x, reward, done, info = env.step(actor.act(x), otherAction=other.act(y))
                y = info["otherObs"]
                # estool rewards every transition, including the last one.
                total += .01 if coop else reward + self.survival_bonus
                steps += 1
        return total / self.repeats, steps

    def advance(self):
        xs = np.array(self.es.ask())
        seeds = self.rng.randint(2**31-1, size=self.size//2)
        jobs = [self.fitness(x.round(4), s) for x, s in zip(xs, np.tile(seeds, 2))]
        rewards, lengths = np.array(jobs).T
        self.es.tell(xs, (.01 * np.mean(xs**2, axis=1) - rewards).tolist())
        self.generation += 1
        steps, games = int(sum(lengths)), len(jobs)*self.repeats
        if self.generation % self.period == 0:
            mean = np.asarray(self.es.result[5]).round(4)
            checks = [self.fitness(mean, i) for i in range(self.size)]
            score = float(np.mean([r for r, _ in checks]))
            steps += sum(n for _, n in checks)
            games += len(checks)*self.repeats
            if self.record is None or score > self.record:
                self.record, self.best = score, mean.copy()
        return dict(steps=steps, games=games, fitness=float(rewards.mean()), record=self.record,
                    sigma=float(self.es.sigma), generation=self.generation)

    def representative(self):
        # A pre-record monitor may show the current mean, never export it.
        x = self.best if self.best is not None else np.asarray(self.es.result[5]).round(4)
        return [x.tolist(), self.record]
