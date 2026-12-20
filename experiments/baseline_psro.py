"""Simultaneous double-oracle expansion with optional Nash-mixture compression."""
from time import perf_counter

import numpy as np

from experiments.baseline_fixed import response
from experiments.exp2 import archive
from experiments.payoff_freeze import array_hash, check
from games.leduc import leduc
from population.leduc_ood import require
from selection.exp1 import Solver, SolverFailure, pgdm_greedy
from selection.game_theoretic import nash


def meta_game(game, rows, cols, b, cells):
    values = np.empty((len(rows),len(cols)))
    for i,(left,a) in enumerate(rows.items()):
        for j,(right,rho) in enumerate(cols.items()):
            key = left,right
            if key not in cells:
                if game=="matrix":
                    value = np.einsum("i,ij,j->",a,b,rho)
                else:
                    adapter = leduc()
                    pair = adapter.outcomes(adapter.realization(a),adapter.realization(rho)[None,:])
                    value = pair[0,:,3].mean()
                cells[key] = float(value)
            values[i,j] = cells[key]
    return values


def compress(g, reference, budget, solver):
    start = perf_counter()
    result = pgdm_greedy(g,reference,min(budget,len(reference)),solver)
    return result.probabilities,dict(selected_ids=result.support.tolist(),objective=result.objective,
                                     weights=result.probabilities.tolist(),history=result.history,
                                     support=int(np.count_nonzero(result.probabilities)),
                                     seconds=perf_counter()-start,diagnostics=result.metadata)


def mixture(game, rows, x):
    if game=="matrix":
        return np.einsum("i,ij->j",x,rows)
    # Convert a draw at episode start to a realization-equivalent strategy.
    adapter = leduc()
    reaches = np.stack([adapter.realization(t) for t in rows])
    reach = np.einsum("i,ij->j",x,reaches)
    parent = reach[adapter.parent,None]
    table = np.divide(reach[:-1].reshape(-1,3),parent,out=adapter.uniform.copy(),where=parent>0)
    check(adapter.realization(table),reach)
    return table


def expand(cfg, pool, b, budget, solver, cells, cache, history):
    game, settings = cfg["game"], cfg["psro"]
    tol = cfg["params"].get("payoff_tolerance",1e-9)
    require(settings["iterations"]>=1 and settings["stop"]=="both_duplicates"
            and settings["duplicate"]=="exact_hash", "Unsupported stopping settings")

    def initial(ids):
        require(ids and min(ids)>=0 and max(ids)<len(pool), "Initial policy ID outside training pool")
        result = {array_hash(pool[i]):pool[i] for i in ids}
        require(len(result)==len(ids),"Repeated seed strategy")
        return result

    rows,cols = initial(settings["friendly_ids"]),initial(settings["opponent_ids"])
    init = dict(rows=list(rows),cols=list(cols),x=[1/len(rows)]*len(rows),q=[1/len(cols)]*len(cols))
    stop = "iteration_budget"
    for t in range(settings["iterations"]):
        started = perf_counter()
        g = meta_game(game,rows,cols,b,cells)
        old_games = len(cache)
        ne = nash(g,solver,cache)
        x,q = ne.x,ne.q
        step = dict(iteration=t,nash_cache_hit=len(cache)==old_games,rows=list(rows),cols=list(cols),matrix=g.tolist(),x=x.tolist(),q=q.tolist(),
                    nash_key=ne.key,lower=ne.lower,upper=ne.upper,diagnostics=ne.diagnostics,
                    original_meta_payoff=float(x @ g @ q),positive_support=int(np.count_nonzero(q)))
        if budget is not None:
            q,step["compression"] = compress(g,q,budget,solver)
            if settings["symmetric"]:
                x,step["row_compression"] = compress(-g.T,x,budget,solver)
        # Both oracles see the pre-expansion game.
        a,ad = response(game,np.array(list(cols.values())),q,b,tol)
        rho,rd = response(game,np.array(list(rows.values())),x,b,tol,column=True)
        left,right = array_hash(a),array_hash(rho)
        versus_full = meta_game(game,{left:a},cols,b,cells)[0]
        opposing = -meta_game(game,rows,{right:rho},b,cells)[:,0]
        check(versus_full @ q,ad["train_payoff"])
        check(opposing @ x,rd["train_payoff"])
        step.update(row_response=left,column_response=right,row_br=ad,column_br=rd,
                    duplicate_row=left in rows,duplicate_column=right in cols,
                    row_against_full=float(versus_full @ ne.q),column_against_full=float(opposing @ ne.x),
                    elapsed=perf_counter()-started)
        history.append(step)
        rows[left],cols[right] = a,rho
        if step["duplicate_row"] and step["duplicate_column"]:
            stop = "both_duplicates"
            break
    final = meta_game(game,rows,cols,b,cells)
    old_games = len(cache)
    ne = nash(final,solver,cache)
    row_tables, col_tables = np.stack(list(rows.values())),np.stack(list(cols.values()))
    # Two additional certificates, not new population members.
    _,upper = response(game,col_tables,ne.q,b,tol)
    _,negative = response(game,row_tables,ne.x,b,tol,column=True)
    gap = upper["train_payoff"]+negative["train_payoff"]
    require(gap >= -2*tol,"Negative full-game exploitability")
    info = dict(initial=init,iterations=len(history),history=history,stop=stop,
                expansion_oracles=len(history)*2,certificate_oracles=2,
                rows=list(rows),cols=list(cols),distinct_rows=len(rows),distinct_columns=len(cols),
                post_matrix=final.tolist(),post_x=ne.x.tolist(),post_q=ne.q.tolist(),
                post_nash_key=ne.key,post_cache_hit=len(cache)==old_games,post_diagnostics=ne.diagnostics,
                restricted_gap=ne.upper-ne.lower,true_game_gap=gap,true_exploitability=gap/2,
                last_vs_post=float(final[list(rows).index(left)] @ ne.q),
                mixture_vs_post=float(ne.x @ final @ ne.q))
    return info,row_tables,col_tables,mixture(game,row_tables,ne.x),a


def train(cfg,inst,data,out):
    settings = cfg["psro"]
    solver = Solver(cfg["params"].get("solver_feasibility_tolerance",1e-9),
                    cfg["params"]["solver_time_limit_seconds"])
    cache,cells = {},{}
    for i,budget in enumerate([None,*settings["compression_budgets"]]):
        method = "Nash-PSRO" if budget is None else "PSRO-PGDM"
        start = perf_counter()
        before = len(cells)
        history = []
        row = dict(method=method,K=budget,selection_seed=None,optimizer="exact_br",status="ok",
                   selection_seconds=0.,symmetric=settings["symmetric"],root_seed=settings["root_seed"])
        try:
            details,rows,cols,mixed,last = expand(cfg,data["pool"],data.get("B"),budget,solver,cells,cache,history)
            path = out/f"populations-{i}.npz"
            archive(path,rows=rows,cols=cols)
            step = history[-1]
            q = step.get("compression",{}).get("weights",step["q"])
            ids = step.get("compression",{}).get("selected_ids",list(range(len(q))))
            row.update(details,population_path=path.name,computed_payoff_cells=len(cells)-before,
                       weights=q,reference=step["q"],selected_ids=ids,pool_size=len(q),
                       support=int(np.count_nonzero(q)),training_seconds=perf_counter()-start)
            yield dict(row,output="mixture",train_payoff=details["mixture_vs_post"]),mixed
            yield dict(row,output="last_br",train_payoff=step["row_br"]["train_payoff"]),last
        except SolverFailure as error:
            row.update(status="failed",failure=str(error),diagnostics=error.diagnostics,
                       solver_status=error.status,history=history,training_seconds=perf_counter()-start)
            for label in ("mixture","last_br"):
                yield dict(row,output=label),None
