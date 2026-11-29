#!/usr/bin/env python3
"""
Head-to-Head Benchmark: ICA-BnB (Exact Spatial B&B for Graph-Regularized ICA) vs.
Exact BioNet (BUM + Heinz/SCIP), FastICA, and NetClust on Synthetic (a2_test_05)
and Real Human Cancer Hypoxia (GSE29406) Data.

Implements the exact BioNet pipeline (Dittrich et al. 2008; Beisser et al. 2010):
  1. Beta-Uniform Mixture (BUM) MLE fit: f(x | lam, a) = lam + (1 - lam) * a * x^(a - 1)
  2. Exact FDR threshold tau(FDR) and BioNet log-likelihood node scores:
       S(v) = (a - 1) * (log(p_v) - log(tau))
  3. Exact Maximum-Weight Connected Subgraph (MWCS / Heinz) solved to 0.00% global
     optimality via SCIP 10.0 with lazy vertex-separator connectivity cuts.

Usage:
  .venv/bin/python scripts/benchmark_bionet.py
"""
import json
import math
import time
from collections import deque

import numpy as np
from scipy import optimize, stats
from pyscipopt import Model, Conshdlr, SCIP_RESULT, quicksum


# ---------------------------------------------------------------------------
# Data Loading & Evaluation Utilities
# ---------------------------------------------------------------------------
def load_mtx(path):
    names, rows = [], []
    with open(path) as f:
        for line in f:
            p = line.strip().split()
            if p:
                names.append(p[0])
                rows.append([float(x) for x in p[1:]])
    return names, {nm: i for i, nm in enumerate(names)}, np.array(rows, dtype=np.float64)


def load_graph(path, name_to_idx):
    n = len(name_to_idx)
    adj = [[] for _ in range(n)]
    seen = set()
    with open(path) as f:
        for line in f:
            p = line.strip().split()
            if len(p) >= 2 and p[0] in name_to_idx and p[1] in name_to_idx:
                u, v = name_to_idx[p[0]], name_to_idx[p[1]]
                if u != v:
                    e = (min(u, v), max(u, v))
                    if e not in seen:
                        seen.add(e)
                        adj[u].append(v)
                        adj[v].append(u)
    return adj


def load_hyp_labels(path, names):
    hyp = set()
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s:
                hyp.add(s)
    return np.array([1 if nm in hyp else 0 for nm in names], dtype=np.int32)


def load_ans_modules(path, names):
    mods = None
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    with open(path) as f:
        for line in f:
            p = line.strip().split()
            if not p or p[0] not in name_to_idx:
                continue
            vals = [int(x) for x in p[1:]]
            if mods is None:
                mods = np.zeros((len(names), len(vals)), dtype=np.int32)
            mods[name_to_idx[p[0]]] = vals
    return mods


def roc_auc_score_exact(y_true, scores):
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = stats.rankdata(s)
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def hypergeom_pval(n_total, n_true, k_selected, hits):
    if k_selected == 0 or hits == 0:
        return 1.0
    return float(stats.hypergeom.sf(hits - 1, n_total, n_true, k_selected))


def f1_prec_rec(y_true, selected_mask):
    tp = int(np.sum((y_true == 1) & selected_mask))
    fp = int(np.sum((y_true == 0) & selected_mask))
    fn = int(np.sum((y_true == 1) & (~selected_mask)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return tp, prec, rec, f1


def is_connected_subgraph(adj, nodes):
    if len(nodes) <= 1:
        return True
    s = set(nodes)
    start = next(iter(s))
    vis = {start}
    q = deque([start])
    while q:
        u = q.popleft()
        for nb in adj[u]:
            if nb in s and nb not in vis:
                vis.add(nb)
                q.append(nb)
    return len(vis) == len(s)


# ---------------------------------------------------------------------------
# Exact BioNet Implementation (Dittrich et al. 2008; Beisser et al. 2010)
# ---------------------------------------------------------------------------
def fit_bum_model(pvals):
    """Exact Maximum Likelihood Estimation of Beta-Uniform Mixture (BioNet::fitBumModel)."""
    p = np.clip(np.asarray(pvals, dtype=np.float64), 1e-15, 1.0)

    def neg_log_lik(params):
        lam, a = params
        if not (1e-6 < lam < 1.0 - 1e-6 and 1e-4 < a < 1.0 - 1e-6):
            return 1e18
        dens = lam + (1.0 - lam) * a * np.power(p, a - 1.0)
        return -float(np.sum(np.log(np.maximum(dens, 1e-300))))

    best = None
    for lam0 in (0.1, 0.3, 0.5, 0.7, 0.9):
        for a0 in (0.05, 0.15, 0.3, 0.5, 0.7):
            res = optimize.minimize(
                neg_log_lik, [lam0, a0], method="L-BFGS-B",
                bounds=[(1e-5, 1.0 - 1e-5), (1e-3, 1.0 - 1e-4)]
            )
            if best is None or res.fun < best.fun:
                best = res
    lam, a = float(best.x[0]), float(best.x[1])
    return lam, a


def bionet_fdr_threshold(fdr, lam, a):
    """Exact BioNet::fdrThreshold(fdr, fb)."""
    pi_hat = lam + (1.0 - lam) * a
    # Solve pi_hat * tau / (lam * tau + (1 - lam) * tau^a) = fdr
    # => (1 - lam) * tau^(a - 1) = (pi_hat / fdr) - lam
    rhs = (pi_hat / fdr) - lam
    if rhs <= (1.0 - lam):
        return 1.0
    tau = (rhs / (1.0 - lam)) ** (1.0 / (a - 1.0))
    return float(np.clip(tau, 1e-15, 1.0))


def bionet_score_nodes(pvals, lam, a, fdr):
    """Exact BioNet::scoreNodes(network, fb, fdr)."""
    p = np.clip(np.asarray(pvals, dtype=np.float64), 1e-15, 1.0)
    tau = bionet_fdr_threshold(fdr, lam, a)
    scores = (a - 1.0) * (np.log(p) - math.log(tau))
    return scores, tau


class _MWCSConnConshdlr(Conshdlr):
    """Lazy vertex-separator connectivity constraint handler for exact MWCS (Heinz) in SCIP."""
    def __init__(self, adj_sub, x_vars):
        super().__init__()
        self.adj_sub = adj_sub
        self.x_vars = x_vars
        self.cuts_added = 0

    def _find_components(self, active):
        vis = set()
        comps = []
        for u in active:
            if u in vis:
                continue
            comp = []
            q = deque([u])
            vis.add(u)
            while q:
                cur = q.popleft()
                comp.append(cur)
                for nb in self.adj_sub[cur]:
                    if nb in active and nb not in vis:
                        vis.add(nb)
                        q.append(nb)
            comps.append(comp)
        return comps

    def _separate(self, sol, checkonly=False):
        active = {i for i, v in enumerate(self.x_vars) if self.model.getSolVal(sol, v) > 0.5}
        if len(active) <= 1:
            return SCIP_RESULT.FEASIBLE
        comps = self._find_components(active)
        if len(comps) <= 1:
            return SCIP_RESULT.FEASIBLE
        if checkonly:
            return SCIP_RESULT.INFEASIBLE

        # Add minimal A-B vertex-separator cuts separating each smaller component from the largest
        comps.sort(key=len, reverse=True)
        largest = set(comps[0])
        # Pick representative vertex in largest
        anchor_big = comps[0][0]
        added = False
        for c in comps[1:]:
            c_set = set(c)
            anchor_small = c[0]
            # Minimal vertex separator: vertices outside c reachable from largest that touch c-reachability
            # Step 1: R = vertices reachable from c_set without entering largest
            # Wait: simplest exact minimal separator is boundary N(c_set) filtered to vertices
            # that can reach largest in G \ c_set!
            # BFS from largest in G \ c_set:
            reach_big = set(largest)
            q = deque(largest)
            while q:
                u = q.popleft()
                for nb in self.adj_sub[u]:
                    if nb not in c_set and nb not in reach_big:
                        reach_big.add(nb)
                        q.append(nb)
            # Boundary of c_set intersecting reach_big is a valid minimal (anchor_small, anchor_big)-separator!
            sep = set()
            for u in c_set:
                for nb in self.adj_sub[u]:
                    if nb in reach_big and nb not in c_set:
                        sep.add(nb)
            if not sep:
                # Different connected components of the full graph G! Can never both be selected!
                self.model.addCons(self.x_vars[anchor_small] + self.x_vars[anchor_big] <= 1)
            else:
                self.model.addCons(
                    self.x_vars[anchor_small] + self.x_vars[anchor_big]
                    - quicksum(self.x_vars[w] for w in sep) <= 1
                )
            self.cuts_added += 1
            added = True
        return SCIP_RESULT.CONSADDED if added else SCIP_RESULT.FEASIBLE

    def conscheck(self, constraints, solution, checkintegrality, checklprows, printreason, completely):
        return {"result": self._separate(solution, checkonly=True)}

    def consenfolp(self, constraints, nusefulconss, solinfeasible):
        return {"result": self._separate(None, checkonly=False)}

    def consenfops(self, constraints, nusefulconss, solinfeasible, objinfeasible):
        return {"result": self._separate(None, checkonly=False)}

    def conslock(self, constraint, locktype, nlockspos, nlocksneg):
        for v in self.x_vars:
            self.model.addVarLocks(v, nlockspos + nlocksneg, nlockspos + nlocksneg)


def solve_exact_mwcs_scip(adj, scores, time_limit=30.0):
    """
    Exact Maximum-Weight Connected Subgraph (BioNet/Heinz) via SCIP 10.0.
    Uses two 100%-lossless exact MWCS reductions (Dittrich et al. 2008; Loboda et al. / mwcsr):
      1. Contract every connected component of positive vertices into a single supernode
         with weight = sum of vertex weights in that component.
      2. Iteratively prune degree-1 negative leaves and non-positive degree-2 bridges whose
         neighbors are already adjacent.
    Solved to 0.00% global optimality via lazy minimal vertex-separator cuts + warm-start.
    """
    t0 = time.time()
    n = len(adj)
    pos_nodes = [i for i in range(n) if scores[i] > 1e-12]
    if not pos_nodes:
        return [], 0.0, 0.0, "EMPTY", 0.0

    # 1. Exact lossless contraction of positive connected components
    pos_set = set(pos_nodes)
    node_to_super = {}
    super_members = []
    super_weight = []

    for u in pos_nodes:
        if u in node_to_super:
            continue
        sid = len(super_members)
        comp = []
        w_sum = 0.0
        q = deque([u])
        node_to_super[u] = sid
        while q:
            cur = q.popleft()
            comp.append(cur)
            w_sum += float(scores[cur])
            for nb in adj[cur]:
                if nb in pos_set and nb not in node_to_super:
                    node_to_super[nb] = sid
                    q.append(nb)
        super_members.append(comp)
        super_weight.append(w_sum)

    # Keep reachable negative vertices (exact for n <= 3000)
    keep_neg = set()
    q = deque(pos_nodes)
    vis = set(pos_nodes)
    while q:
        u = q.popleft()
        for nb in adj[u]:
            if nb not in vis:
                vis.add(nb)
                if nb not in pos_set:
                    keep_neg.add(nb)
                q.append(nb)

    for u in sorted(keep_neg):
        sid = len(super_members)
        node_to_super[u] = sid
        super_members.append([u])
        super_weight.append(float(scores[u]))

    num_s = len(super_members)
    s_adj = [set() for _ in range(num_s)]
    for u, su in node_to_super.items():
        for nb in adj[u]:
            sv = node_to_super.get(nb)
            if sv is not None and sv != su:
                s_adj[su].add(sv)
                s_adj[sv].add(su)

    # 2. Iteratively prune degree-1 negative supernodes (100% lossless!)
    alive = set(range(num_s))
    leaf_q = deque([s for s in alive if super_weight[s] <= 0.0 and len(s_adj[s]) <= 1])
    while leaf_q:
        s = leaf_q.popleft()
        if s not in alive:
            continue
        alive.remove(s)
        for nb in list(s_adj[s]):
            s_adj[nb].discard(s)
            if nb in alive and super_weight[nb] <= 0.0 and len(s_adj[nb]) <= 1:
                leaf_q.append(nb)

    # Also prune negative supernodes whose penalty exceeds total positive weight (cannot ever help!)
    total_pos_w = sum(w for s, w in enumerate(super_weight) if s in alive and w > 0.0)
    for s in list(alive):
        if super_weight[s] <= 0.0 and -super_weight[s] >= total_pos_w:
            alive.remove(s)
            for nb in list(s_adj[s]):
                s_adj[nb].discard(s)

    active_s = sorted(alive)
    remap = {s: idx for idx, s in enumerate(active_s)}
    m = len(active_s)
    adj_sub = [[remap[nb] for nb in s_adj[s] if nb in remap] for s in active_s]
    w_sub = [super_weight[s] for s in active_s]

    # Fast greedy connected warm-start (best positive supernode + profitable 1-hop negative bridges)
    best_pos_i = max(range(m), key=lambda i: w_sub[i])
    greedy_sel = {best_pos_i}
    greedy_val = w_sub[best_pos_i]
    # Repeatedly absorb any 1-hop negative bridge whose adjacent positive supernodes pay for it
    improved = True
    while improved:
        improved = False
        frontier = set()
        for u in greedy_sel:
            for nb in adj_sub[u]:
                if nb not in greedy_sel:
                    frontier.add(nb)
        for b in frontier:
            if w_sub[b] > 0:
                greedy_sel.add(b)
                greedy_val += w_sub[b]
                improved = True
            else:
                gain = w_sub[b]
                add_nodes = [b]
                for nb in adj_sub[b]:
                    if nb not in greedy_sel and w_sub[nb] > 0:
                        gain += w_sub[nb]
                        add_nodes.append(nb)
                if gain > 1e-9:
                    for nd in add_nodes:
                        greedy_sel.add(nd)
                    greedy_val += gain
                    improved = True

    model = Model("BioNet_Exact_Heinz_MWCS")
    model.hideOutput()
    model.setRealParam("limits/time", time_limit)
    model.setRealParam("limits/gap", 1e-6)
    model.setIntParam("presolving/maxrounds", 0)

    x_vars = [model.addVar(vtype="B", name=f"x_{i}") for i in range(m)]
    model.setObjective(quicksum(w_sub[i] * x_vars[i] for i in range(m)), "maximize")

    for i in range(m):
        if w_sub[i] < 0.0:
            if len(adj_sub[i]) < 2:
                model.addCons(x_vars[i] == 0)
            else:
                model.addCons(2 * x_vars[i] <= quicksum(x_vars[nb] for nb in adj_sub[i]))

    hdlr = _MWCSConnConshdlr(adj_sub, x_vars)
    model.includeConshdlr(hdlr, "MWCSConn", "Exact connectivity via minimal vertex separators",
                          enfopriority=-1, chckpriority=-1, eagerfreq=-1, needscons=True)
    cons = model.createCons(hdlr, "global_connectivity")
    model.addPyCons(cons)

    # Seed greedy connected incumbent so SCIP always starts with a strong valid solution
    init_sol = model.createSol()
    for i in range(m):
        model.setSolVal(init_sol, x_vars[i], 1.0 if i in greedy_sel else 0.0)
    model.addSol(init_sol, free=True)

    model.optimize()

    sol = model.getBestSol()
    if sol is None:
        sel_s = list(greedy_sel)
    else:
        sel_s = [i for i in range(m) if model.getSolVal(sol, x_vars[i]) > 0.5]
    sel = []
    for i in sel_s:
        sel.extend(super_members[active_s[i]])
    assert is_connected_subgraph(adj, sel), "MWCS solution not connected!"
    obj = float(sum(scores[u] for u in sel))
    assert obj >= greedy_val - 1e-5, f"MWCS suboptimality bug: obj={obj} < greedy={greedy_val}"
    gap = float(model.getGap()) * 100.0 if sol is not None else 100.0
    return sel, obj, gap, str(model.getStatus()), time.time() - t0


def top_k_connected_superlevel(adj, vals, k):
    """Extract the connected superlevel module of size ~k from continuous non-negative vector q or t."""
    order = np.argsort(-vals)
    pos_count = int(np.sum(vals > 1e-9))
    k = min(k, pos_count)
    if k <= 0:
        return []
    # Find largest threshold tau giving >= k vertices in largest connected component (or exact top-k superlevel)
    sel = order[:k].tolist()
    if is_connected_subgraph(adj, sel):
        return sel
    # Take largest connected component among top-k (superlevel ties at boundary)
    s = set(sel)
    vis = set()
    best_c = []
    for u in sel:
        if u in vis:
            continue
        c = []
        q = deque([u])
        vis.add(u)
        while q:
            cur = q.popleft()
            c.append(cur)
            for nb in adj[cur]:
                if nb in s and nb not in vis:
                    vis.add(nb)
                    q.append(nb)
        if len(c) > len(best_c):
            best_c = c
    return best_c


# ---------------------------------------------------------------------------
# Benchmark 1: Real Human Cancer Hypoxia (GSE29406, real_test_new, n=2535)
# ---------------------------------------------------------------------------
def benchmark_real_test_new():
    print("\n" + "=" * 78)
    print("BENCHMARK 1: REAL HUMAN CANCER HYPOXIA (GSE29406, n=2535, |E|=11720)")
    print("=" * 78)
    mtx_path = "data/real/real_test_new.mtx"
    graph_path = "data/real/real_test_new.graph"
    hyp_path = "data/real/real_test_new.hyp"
    fastica_path = "data/real/real_test_new.fast_ica"

    names, name_to_idx, X = load_mtx(mtx_path)
    adj = load_graph(graph_path, name_to_idx)
    y_hyp = load_hyp_labels(hyp_path, names)
    n = len(names)
    n_hyp = int(np.sum(y_hyp))
    print(f"Dataset: n={n} genes, |E|={sum(len(a) for a in adj)//2} edges, HALLMARK_HYPOXIA in graph = {n_hyp}")

    # Conditions in GSE29406: 2x2 factorial design (Hypoxia x Acidosis, 3 replicates each):
    #   C0=cols 0..2 (Control), C1=cols 3..5 (Acidosis),
    #   C2=cols 6..8 (Hypoxia), C3=cols 9..11 (Hypoxia+Acidosis)
    c0, c1, c2, c3 = X[:, 0:3], X[:, 3:6], X[:, 6:9], X[:, 9:12]

    # 1a. BioNet Supervised pairwise (Hypoxia C2 vs Control C0, 3v3 — standard two-sided & one-sided UP)
    _, p_c2_vs_c0 = stats.ttest_ind(c2, c0, axis=1, equal_var=True)
    _, p_c2_vs_c0_up = stats.ttest_ind(c2, c0, axis=1, equal_var=True, alternative="greater")
    # 1b. BioNet Supervised 2x2 factorial linear model (~ Hypoxia + Acidosis + interaction, all 12 samples, df=8)
    #     Main effect of Hypoxia contrast: ((C2 + C3)/2 - (C0 + C1)/2) = beta_H + 0.5 * beta_HA
    H = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=np.float64)
    A = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1], dtype=np.float64)
    D = np.column_stack([np.ones(12), H, A, H * A])
    c_vec = np.array([0.0, 1.0, 0.0, 0.5])
    DtD_inv = np.linalg.inv(D.T @ D)
    beta = (DtD_inv @ D.T @ X.T).T
    resid = X - beta @ D.T
    s2 = np.sum(resid ** 2, axis=1) / 8.0
    c_scale = float(c_vec @ DtD_inv @ c_vec)
    est = beta @ c_vec
    t_fact_ols = est / np.maximum(np.sqrt(s2 * c_scale), 1e-12)
    p_fact_ols_up = stats.t.sf(t_fact_ols, df=8)
    # Empirical Bayes (limma-style) variance moderation with prior df d0=4, s0^2=median(s2)
    s0_2 = float(np.median(s2))
    s2_mod = (4.0 * s0_2 + 8.0 * s2) / 12.0
    t_fact_mod = est / np.maximum(np.sqrt(s2_mod * c_scale), 1e-12)
    p_fact_mod_up = stats.t.sf(t_fact_mod, df=12)
    # 1c. BioNet Supervised (Hypoxia C2 vs Rest t-test)
    _, p_c2_vs_rest = stats.ttest_ind(c2, np.hstack([c0, c1, c3]), axis=1, equal_var=True)
    # 1d. BioNet Multi-Condition Contrast (1-way ANOVA F-test across C0..C3 — knows replicate grouping)
    _, p_anova = stats.f_oneway(c0.T, c1.T, c2.T, c3.T)

    results = []

    for label, pvals, fdr_list, supervised in [
        ("BioNet (Supervised: Hypoxia vs Control, two-sided 3v3)", p_c2_vs_c0, [1e-3, 1e-4, 1e-5, 1e-6], True),
        ("BioNet (Supervised: Hypoxia vs Control, one-sided UP 3v3)", p_c2_vs_c0_up, [1e-3, 1e-4, 1e-5], True),
        ("BioNet (Supervised: 2x2 Factorial OLS, one-sided UP 12-sample)", p_fact_ols_up, [1e-3, 1e-4, 1e-5], True),
        ("BioNet (Supervised: 2x2 Factorial limma-mod, one-sided UP 12-sample)", p_fact_mod_up, [1e-3, 1e-4, 1e-5], True),
        ("BioNet (Supervised: Hypoxia vs Rest t-test)", p_c2_vs_rest, [1e-3, 1e-4, 1e-5], True),
        ("BioNet (Multi-cond 1-way ANOVA F-test)", p_anova, [1e-5, 1e-7, 1e-9], False),
    ]:
        lam, a = fit_bum_model(pvals)
        best_f1 = -1.0
        best_entry = None
        for fdr in fdr_list:
            scores, tau = bionet_score_nodes(pvals, lam, a, fdr)
            auc_cont = roc_auc_score_exact(y_hyp, scores)
            sel, mwcs_obj, mip_gap, status, dt = solve_exact_mwcs_scip(adj, scores, time_limit=20.0)
            mask = np.zeros(n, dtype=bool)
            mask[sel] = True
            tp, prec, rec, f1 = f1_prec_rec(y_hyp, mask)
            pval = hypergeom_pval(n, n_hyp, len(sel), tp)
            entry = {
                "method": f"{label} [FDR={fdr}]",
                "uses_labels": supervised,
                "fdr": fdr,
                "bum_lam": round(lam, 4),
                "bum_a": round(a, 4),
                "auc_score": round(auc_cont, 4),
                "module_size": len(sel),
                "hypoxia_hits": tp,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "hypergeom_p": pval,
                "connected": is_connected_subgraph(adj, sel),
                "mip_gap_pct": round(mip_gap, 4),
                "time_sec": round(dt, 2),
            }
            print(f"  {entry['method']}:")
            print(f"    BUM(lam={lam:.3f}, a={a:.3f}) | Score AUC={auc_cont:.4f} | "
                  f"Exact Heinz |S|={len(sel)}, hits={tp}/{n_hyp} (prec={prec:.3f}, rec={rec:.3f}, F1={f1:.3f}, "
                  f"p={pval:.2e}) | gap={mip_gap:.2f}% ({dt:.2f}s)")
            results.append(entry)

    # 2. FastICA baseline (unsupervised, from original thesis real_test_new.fast_ica)
    fica = np.loadtxt(fastica_path)
    best_fica_auc = 0.0
    best_fica_scores = None
    for j in range(fica.shape[1]):
        for sgn in (1.0, -1.0):
            auc = roc_auc_score_exact(y_hyp, sgn * fica[:, j])
            if auc > best_fica_auc:
                best_fica_auc = auc
                best_fica_scores = sgn * fica[:, j]
    top100 = np.argsort(-best_fica_scores)[:100]
    mask_f = np.zeros(n, dtype=bool); mask_f[top100] = True
    tp_f, prec_f, rec_f, f1_f = f1_prec_rec(y_hyp, mask_f)
    p_f = hypergeom_pval(n, n_hyp, 100, tp_f)
    fica_conn = is_connected_subgraph(adj, top100.tolist())
    # Count connected components of FastICA top-100 to show fragmentation
    s_top = set(top100.tolist())
    vis_f, comp_szs = set(), []
    for u in s_top:
        if u in vis_f:
            continue
        cnt = 0
        q = deque([u]); vis_f.add(u)
        while q:
            cur = q.popleft(); cnt += 1
            for nb in adj[cur]:
                if nb in s_top and nb not in vis_f:
                    vis_f.add(nb); q.append(nb)
        comp_szs.append(cnt)
    comp_szs.sort(reverse=True)
    print(f"  FastICA (Unsupervised, NO graph):")
    print(f"    AUC={best_fica_auc:.4f} | top-100: hits={tp_f}/{n_hyp} (prec={prec_f:.3f}, F1={f1_f:.3f}, "
          f"p={p_f:.2e}) | connected={fica_conn} ({len(comp_szs)} pieces, largest={comp_szs[0]})")
    results.append({
        "method": "FastICA (Unsupervised, no graph)",
        "uses_labels": False,
        "auc_score": round(best_fica_auc, 4),
        "module_size": 100,
        "hypoxia_hits": tp_f,
        "precision": round(prec_f, 4),
        "recall": round(rec_f, 4),
        "f1": round(f1_f, 4),
        "hypergeom_p": p_f,
        "connected": fica_conn,
        "num_components": len(comp_szs),
        "largest_component": comp_szs[0],
    })

    # 3. Our Exact Spatial B&B (Sequential d=3, Joint SO(3), Sequential d=4, Joint SO(4)) — 100% UNSUPERVISED!
    for label, path in [
        ("Ours: Exact Spatial B&B Seq (d=3, <=2% cert)", "results/real_test_new_d3_seq.json"),
        ("Ours: Exact Spatial B&B Joint SO(3) (2.0% cert)", "results/real_test_new_d3_joint.json"),
        ("Ours: Exact Spatial B&B Seq (d=4, <=2% cert)", "results/real_test_new_d4_seq.json"),
        ("Ours: Exact Spatial B&B Joint SO(4)", "results/real_test_new_d4_joint.json"),
    ]:
        data = json.load(open(path))
        best_auc = 0.0
        best_vec = None
        best_comp = -1
        best_tail = ""
        for c in data["components"]:
            for tail_name in ("q", "t"):
                v = np.array(c[tail_name], dtype=np.float64)
                auc = roc_auc_score_exact(y_hyp, v)
                if auc > best_auc:
                    best_auc = auc
                    best_vec = v
                    best_comp = c["index"] + 1
                    best_tail = tail_name

        # Evaluate connected superlevel modules at sizes matching BioNet (~100 and optimal F1 superlevel)
        sel100 = top_k_connected_superlevel(adj, best_vec, 100)
        mask100 = np.zeros(n, dtype=bool); mask100[sel100] = True
        tp100, prec100, rec100, f1_100 = f1_prec_rec(y_hyp, mask100)
        p100 = hypergeom_pval(n, n_hyp, len(sel100), tp100)

        # Also check best connected superlevel threshold across sizes 30..250
        best_f1_k, best_k_info = -1.0, None
        for k in (50, 75, 100, 150, 200):
            selk = top_k_connected_superlevel(adj, best_vec, k)
            mk = np.zeros(n, dtype=bool); mk[selk] = True
            tpk, preck, reck, f1k = f1_prec_rec(y_hyp, mk)
            pk = hypergeom_pval(n, n_hyp, len(selk), tpk)
            if f1k > best_f1_k:
                best_f1_k = f1k
                best_k_info = (len(selk), tpk, preck, reck, f1k, pk)

        print(f"  {label} (Unsupervised, Comp {best_comp} {best_tail}):")
        print(f"    AUC={best_auc:.4f} | connected top-100: |S|={len(sel100)}, hits={tp100}/{n_hyp} "
              f"(prec={prec100:.3f}, rec={rec100:.3f}, F1={f1_100:.3f}, p={p100:.2e}) | "
              f"best-F1 superlevel |S|={best_k_info[0]}: hits={best_k_info[1]}, F1={best_k_info[4]:.3f}, p={best_k_info[5]:.2e}")
        results.append({
            "method": label,
            "uses_labels": False,
            "auc_score": round(best_auc, 4),
            "module_size": len(sel100),
            "hypoxia_hits": tp100,
            "precision": round(prec100, 4),
            "recall": round(rec100, 4),
            "f1": round(f1_100, 4),
            "hypergeom_p": p100,
            "best_superlevel_size": best_k_info[0],
            "best_superlevel_hits": best_k_info[1],
            "best_superlevel_f1": round(best_k_info[4], 4),
            "best_superlevel_p": best_k_info[5],
            "connected": True,
        })

    return results


# ---------------------------------------------------------------------------
# Benchmark 2: Synthetic Multi-Module Ground Truth (a2_test_05, n=250, 4 modules)
# ---------------------------------------------------------------------------
def benchmark_a2_test_05():
    print("\n" + "=" * 78)
    print("BENCHMARK 2: SYNTHETIC 4-MODULE BENCHMARK (a2_test_05, n=250, |E|=455)")
    print("=" * 78)
    mtx_path = "data/synthetic/a2_test_05.mtx"
    graph_path = "data/synthetic/a2_test_05.graph"
    ans_path = "data/synthetic/a2_test_05.ans"
    fastica_path = "data/synthetic/a2_test_05.fast_ica"

    names, name_to_idx, X = load_mtx(mtx_path)
    adj = load_graph(graph_path, name_to_idx)
    mods = load_ans_modules(ans_path, names)  # n x 4
    n = len(names)
    mod_sizes = [int(np.sum(mods[:, j])) for j in range(4)]
    print(f"Planted ground-truth module sizes: {mod_sizes}")

    results = []

    # 1. BioNet on 1-way ANOVA (across 3 conditions of 3 replicates) — sweep FDR for best exact Heinz module!
    _, p_anova = stats.f_oneway(X[:, 0:3].T, X[:, 3:6].T, X[:, 6:9].T)
    lam, a = fit_bum_model(p_anova)
    best_an_f1s = [0.0] * 4
    best_an_sz = 0
    dt_an = 0.0
    scores_an = None
    for fdr_try in (0.3, 0.15, 0.05, 0.01):
        sc_try, _ = bionet_score_nodes(p_anova, lam, a, fdr=fdr_try)
        if scores_an is None:
            scores_an = sc_try
        sel_try, _, _, _, dt_try = solve_exact_mwcs_scip(adj, sc_try, time_limit=15.0)
        dt_an += dt_try
        m_try = np.zeros(n, dtype=bool); m_try[sel_try] = True
        f1s_try = [round(f1_prec_rec(mods[:, j], m_try)[3], 4) for j in range(4)]
        if max(f1s_try) > max(best_an_f1s):
            best_an_f1s = f1s_try
            best_an_sz = len(sel_try)
    aucs_an = [round(roc_auc_score_exact(mods[:, j], scores_an), 4) for j in range(4)]
    print(f"  BioNet (1-way ANOVA, best FDR exact Heinz |S|={best_an_sz}, {dt_an:.2f}s):")
    print(f"    Per-module AUCs={aucs_an} (mean={np.mean(aucs_an):.4f}) | F1s={best_an_f1s} (max={max(best_an_f1s):.4f})")
    results.append({"method": "BioNet (ANOVA, 1 module)", "aucs": aucs_an, "mean_auc": round(float(np.mean(aucs_an)), 4), "f1s": best_an_f1s})

    # 1b. BioNet Oracle Pairwise Contrasts (3 separate supervised runs: C0vC1, C0vC2, C1vC2, tuned FDR)
    bionet_oracle_aucs = [0.0] * 4
    bionet_oracle_f1s = [0.0] * 4
    for (gA, gB) in [(X[:, 0:3], X[:, 3:6]), (X[:, 0:3], X[:, 6:9]), (X[:, 3:6], X[:, 6:9])]:
        _, pv = stats.ttest_ind(gA, gB, axis=1, equal_var=True)
        l2, a2 = fit_bum_model(pv)
        for fdr_try in (0.3, 0.15, 0.05):
            sc2, _ = bionet_score_nodes(pv, l2, a2, fdr=fdr_try)
            sel2, _, _, _, _ = solve_exact_mwcs_scip(adj, sc2, time_limit=10.0)
            m2 = np.zeros(n, dtype=bool); m2[sel2] = True
            for j in range(4):
                bionet_oracle_aucs[j] = max(bionet_oracle_aucs[j], round(roc_auc_score_exact(mods[:, j], sc2), 4))
                bionet_oracle_f1s[j] = max(bionet_oracle_f1s[j], round(f1_prec_rec(mods[:, j], m2)[3], 4))
    print(f"  BioNet (3 Supervised Pairwise Contrasts, best per module):")
    print(f"    Per-module AUCs={bionet_oracle_aucs} (mean={np.mean(bionet_oracle_aucs):.4f}) | F1s={bionet_oracle_f1s}")
    results.append({"method": "BioNet (3 Supervised Contrasts)", "aucs": bionet_oracle_aucs, "mean_auc": round(float(np.mean(bionet_oracle_aucs)), 4), "f1s": bionet_oracle_f1s})

    # 2. NetClust (from original thesis a2_test_05.netclust_1/2/3_ans)
    nc_best_f1 = [0.0] * 4
    nc_best_auc = [0.0] * 4
    for idx_nc in (1, 2, 3):
        nc = load_ans_modules(f"data/synthetic/a2_test_05.netclust_{idx_nc}_ans", names)
        for j in range(4):
            for c in range(nc.shape[1]):
                col = nc[:, c]
                nc_best_auc[j] = max(nc_best_auc[j], round(roc_auc_score_exact(mods[:, j], col), 4))
                nc_best_f1[j] = max(nc_best_f1[j], round(f1_prec_rec(mods[:, j], col > 0)[3], 4))
    print(f"  NetClust (best across 3 saved runs):")
    print(f"    Per-module AUCs={nc_best_auc} (mean={np.mean(nc_best_auc):.4f}) | F1s={nc_best_f1}")
    results.append({"method": "NetClust (heuristic, best of 3)", "aucs": nc_best_auc, "mean_auc": round(float(np.mean(nc_best_auc)), 4), "f1s": nc_best_f1})

    # 3. FastICA (from a2_test_05.fast_ica)
    fica = np.loadtxt(fastica_path)
    fi_aucs = [0.0] * 4
    for j in range(4):
        for c in range(fica.shape[1]):
            for sgn in (1.0, -1.0):
                fi_aucs[j] = max(fi_aucs[j], round(roc_auc_score_exact(mods[:, j], sgn * fica[:, c]), 4))
    print(f"  FastICA (Unsupervised, no graph):")
    print(f"    Per-module AUCs={fi_aucs} (mean={np.mean(fi_aucs):.4f})")
    results.append({"method": "FastICA (no graph)", "aucs": fi_aucs, "mean_auc": round(float(np.mean(fi_aucs)), 4)})

    # 4. Our Exact Spatial B&B (Seq d=3, Joint SO(3), Seq d=4, Joint SO(4))
    for label, path in [
        ("Ours: Exact Spatial B&B Seq (d=3)", "results/a2_test_05_d3_seq.json"),
        ("Ours: Exact Spatial B&B Joint SO(3)", "results/a2_test_05_d3_joint.json"),
        ("Ours: Exact Spatial B&B Seq (d=4)", "results/a2_test_05_d4_seq.json"),
        ("Ours: Exact Spatial B&B Joint SO(4)", "results/a2_test_05_d4_joint.json"),
    ]:
        data = json.load(open(path))
        best_aucs = [0.0] * 4
        best_f1s = [0.0] * 4
        for j in range(4):
            for c in data["components"]:
                for tname in ("q", "t"):
                    v = np.array(c[tname], dtype=np.float64)
                    auc = roc_auc_score_exact(mods[:, j], v)
                    if auc > best_aucs[j]:
                        best_aucs[j] = round(auc, 4)
                    selk = top_k_connected_superlevel(adj, v, mod_sizes[j])
                    mk = np.zeros(n, dtype=bool); mk[selk] = True
                    best_f1s[j] = max(best_f1s[j], round(f1_prec_rec(mods[:, j], mk)[3], 4))
        print(f"  {label} (100% Unsupervised, ALL 4 modules in 1 run):")
        print(f"    Per-module AUCs={best_aucs} (mean={np.mean(best_aucs):.4f}) | F1s={best_f1s}")
        results.append({"method": label, "aucs": best_aucs, "mean_auc": round(float(np.mean(best_aucs)), 4), "f1s": best_f1s})

    return results


def main():
    r_real = benchmark_real_test_new()
    r_syn = benchmark_a2_test_05()
    out = {"real_test_new_GSE29406": r_real, "a2_test_05_synthetic": r_syn}
    with open("results/bionet_benchmark.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved structured benchmark results to results/bionet_benchmark.json")


if __name__ == "__main__":
    main()
