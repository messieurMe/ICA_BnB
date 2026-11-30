#!/usr/bin/env python3
"""
Decisive Reviewer Control Experiments for ICA-BnB:
  1. Decoupled Baseline (Pure L1-ICA + post-hoc MST Tree-PAV & FastICA + post-hoc Tree-PAV)
     vs. Coupled ICA-BnB across synthetic (a2_test_05) and real (GSE29406) benchmarks.
  2. Hub-Bias Control (Lazareva et al., Genome Biology 2021):
     30 degree-preserving Maslov-Sneppen rewired PPI networks on GSE29406 (real_test_new),
     comparing real PPI vs. degree-matched random networks on graph alignment error,
     Hypoxia ROC-AUC, and connected module enrichment.
  3. Full-Interactome Benchmark on real_test_05 (n=9,169 genes, |E|=314,235 edges):
     Exact BioNet (pairwise + 2x2 factorial one-sided UP + ANOVA, SCIP 0.00% gap),
     FastICA, and ICA-BnB (d=3 sequential).

Outputs structured results to results/reviewer_controls.json.
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections import deque
import heapq

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_bionet import (
    load_mtx,
    load_graph,
    load_hyp_labels,
    load_ans_modules,
    roc_auc_score_exact,
    hypergeom_pval,
    f1_prec_rec,
    is_connected_subgraph,
    fit_bum_model,
    bionet_score_nodes,
    solve_exact_mwcs_scip,
    top_k_connected_superlevel,
)


# ---------------------------------------------------------------------------
# Exact Python MST + Tree-PAV (matching C++ mst_tree_pav_single for post-hoc FastICA)
# ---------------------------------------------------------------------------
def mst_tree_pav_posthoc(adj, f):
    """Exact MST + O(n log n) Tree-PAV on disconnected or connected graphs."""
    n = len(adj)
    f = np.asarray(f, dtype=np.float64)
    edges = []
    for u in range(n):
        for v in adj[u]:
            if u < v:
                edges.append((u, v))

    best_err = float(np.sum(f * f))
    best_q = np.zeros(n, dtype=np.float64)

    for use_min in (True, False):
        if use_min:
            wedges = sorted(edges, key=lambda e: (min(f[e[0]], f[e[1]]), f[e[0]] + f[e[1]]), reverse=True)
        else:
            wedges = sorted(edges, key=lambda e: (f[e[0]] + f[e[1]], min(f[e[0]], f[e[1]])), reverse=True)

        par_dsu = list(range(n))

        def find(x):
            while par_dsu[x] != x:
                par_dsu[x] = par_dsu[par_dsu[x]]
                x = par_dsu[x]
            return x

        tadj = [[] for _ in range(n)]
        for u, v in wedges:
            ru, rv = find(u), find(v)
            if ru != rv:
                par_dsu[ru] = rv
                tadj[u].append(v)
                tadj[v].append(u)

        comp_root = {}
        for i in range(n):
            r = find(i)
            if r not in comp_root or f[i] > f[comp_root[r]]:
                comp_root[r] = i

        total_f2 = float(np.sum(f * f))
        for root in comp_root.values():
            if f[root] <= 1e-12:
                continue
            order = []
            parent = {root: -1}
            st = [root]
            while st:
                u = st.pop()
                order.append(u)
                for nb in tadj[u]:
                    if nb != parent[u]:
                        parent[nb] = u
                        st.append(nb)

            heaps = {u: [] for u in order}
            groups = {u: [u] for u in order}
            for u in reversed(order):
                s_val = float(f[u])
                cnt = 1
                cur_id = u
                h = heaps[u]
                while h and (-h[0][0]) > s_val / cnt:
                    _, tsum, tcnt, tid = heapq.heappop(h)
                    s_val += tsum
                    cnt += tcnt
                    if len(groups[cur_id]) < len(groups[tid]):
                        cur_id, tid = tid, cur_id
                    groups[cur_id].extend(groups[tid])
                    groups[tid] = []
                heapq.heappush(h, (-(s_val / cnt), s_val, cnt, cur_id))
                p = parent[u]
                if p != -1:
                    if len(heaps[p]) < len(h):
                        heaps[p], h = h, heaps[p]
                    for item in h:
                        heapq.heappush(heaps[p], item)

            comp_f2 = 0.0
            comp_err = 0.0
            assign = []
            for neg_m, _, _, gid in heaps[root]:
                val = max(0.0, -neg_m)
                for v in groups[gid]:
                    comp_f2 += float(f[v] * f[v])
                    d = float(f[v]) - val
                    comp_err += d * d
                    if val > 0.0:
                        assign.append((v, val))
            tot_err = (total_f2 - comp_f2) + comp_err
            if tot_err < best_err:
                best_err = tot_err
                best_q = np.zeros(n, dtype=np.float64)
                for v, val in assign:
                    best_q[v] = val
    return best_q, best_err


def run_fastica_numpy(X, n_comp=3, seed=42, max_iter=500, tol=1e-6):
    """Standard symmetric FastICA (logcosh) in pure NumPy."""
    rng = np.random.default_rng(seed)
    n, d0 = X.shape
    Xs = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-12)
    cov = (Xs.T @ Xs) / n
    evals, evecs = np.linalg.eigh(cov)
    idx = np.argsort(evals)[::-1][:n_comp]
    Xp = Xs @ evecs[:, idx]
    Xw = (Xp - Xp.mean(axis=0)) / np.maximum(Xp.std(axis=0), 1e-12)

    W = rng.standard_normal((n_comp, n_comp))
    u, _, vt = np.linalg.svd(W)
    W = u @ vt
    for _ in range(max_iter):
        WX = Xw @ W.T  # n x k
        g = np.tanh(WX)
        gp = 1.0 - g * g
        W_new = (g.T @ Xw) / n - np.diag(gp.mean(axis=0)) @ W
        # Symmetric decorrelation
        ev, ec = np.linalg.eigh(W_new @ W_new.T)
        W_new = (ec @ np.diag(1.0 / np.sqrt(np.maximum(ev, 1e-12))) @ ec.T) @ W_new
        lim = np.max(np.abs(np.abs(np.diag(W_new @ W.T)) - 1.0))
        W = W_new
        if lim < tol:
            break
    return Xw @ W.T


def eval_hypoxia_from_json(json_path, adj, y_hyp):
    data = json.load(open(json_path))
    n = len(y_hyp)
    n_hyp = int(y_hyp.sum())
    best_auc = 0.0
    best_vec = None
    tot_graph_err = 0.0
    tot_ica = 0.0
    us = []
    for c in data["components"]:
        tot_graph_err += float(c["err_f"]) + float(c["err_g"])
        tot_ica += float(c["ica_term"])
        us.append(np.array(c["u_white"], dtype=np.float64))
        for tname in ("q", "t"):
            v = np.array(c[tname], dtype=np.float64)
            auc = roc_auc_score_exact(y_hyp, v)
            if auc > best_auc:
                best_auc = auc
                best_vec = v
    sel100 = top_k_connected_superlevel(adj, best_vec, 100)
    m100 = np.zeros(n, dtype=bool); m100[sel100] = True
    tp100, prec100, rec100, f1_100 = f1_prec_rec(y_hyp, m100)
    p100 = hypergeom_pval(n, n_hyp, len(sel100), tp100)

    sel150 = top_k_connected_superlevel(adj, best_vec, 150)
    m150 = np.zeros(n, dtype=bool); m150[sel150] = True
    tp150, prec150, rec150, f1_150 = f1_prec_rec(y_hyp, m150)
    p150 = hypergeom_pval(n, n_hyp, len(sel150), tp150)
    return {
        "auc": round(best_auc, 4),
        "top100_size": len(sel100),
        "top100_hits": tp100,
        "top100_f1": round(f1_100, 4),
        "top100_p": p100,
        "top150_size": len(sel150),
        "top150_hits": tp150,
        "top150_f1": round(f1_150, 4),
        "top150_p": p150,
        "total_graph_err": round(tot_graph_err, 2),
        "total_ica_term": round(tot_ica, 2),
        "u_mat": np.column_stack(us),
    }


def eval_syn_from_json(json_path, adj, mods):
    data = json.load(open(json_path))
    n = mods.shape[0]
    mod_sizes = [int(mods[:, j].sum()) for j in range(4)]
    best_aucs = [0.0] * 4
    best_f1s = [0.0] * 4
    tot_graph_err = 0.0
    us = []
    for c in data["components"]:
        tot_graph_err += float(c["err_f"]) + float(c["err_g"])
        us.append(np.array(c["u_white"], dtype=np.float64))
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
    return {
        "aucs": best_aucs,
        "mean_auc": round(float(np.mean(best_aucs)), 4),
        "f1s": best_f1s,
        "mean_f1": round(float(np.mean(best_f1s)), 4),
        "total_graph_err": round(tot_graph_err, 2),
        "u_mat": np.column_stack(us),
    }


def max_frame_angle_deg(U1, U2):
    """Best-matched column angle difference (in degrees) between two d x d frames up to perm & sign."""
    from itertools import permutations
    d = U1.shape[1]
    best_max_ang = 180.0
    best_mean_ang = 180.0
    for perm in permutations(range(d)):
        angs = []
        for k in range(d):
            dot = min(1.0, abs(float(np.dot(U1[:, k], U2[:, perm[k]]))))
            angs.append(math.degrees(math.acos(dot)))
        if max(angs) < best_max_ang:
            best_max_ang = max(angs)
            best_mean_ang = float(np.mean(angs))
    return round(best_mean_ang, 2), round(best_max_ang, 2)


# ---------------------------------------------------------------------------
# Experiment 1: Decoupled (Pure L1-ICA / FastICA + post-hoc Tree-PAV) vs Coupled
# ---------------------------------------------------------------------------
def run_decoupled_baseline():
    print("\n" + "=" * 78)
    print("EXPERIMENT 1: DECOUPLED BASELINE (PURE ICA + POST-HOC TREE-PAV) VS COUPLED")
    print("=" * 78, flush=True)
    out = {"a2_test_05": {}, "real_test_new": {}}

    with tempfile.TemporaryDirectory() as tmpdir:
        # --- A. Synthetic a2_test_05 (n=250, 4 overlapping modules) ---
        names_s, n2i_s, _ = load_mtx("data/synthetic/a2_test_05.mtx")
        adj_s = load_graph("data/synthetic/a2_test_05.graph", n2i_s)
        mods_s = load_ans_modules("data/synthetic/a2_test_05.ans", names_s)
        mod_sizes_s = [int(mods_s[:, j].sum()) for j in range(4)]

        # 1) FastICA + post-hoc MST Tree-PAV
        fica_s = np.loadtxt("data/synthetic/a2_test_05.fast_ica")
        fi_raw_aucs = [0.0] * 4
        fi_pav_aucs = [0.0] * 4
        fi_pav_f1s = [0.0] * 4
        for c in range(fica_s.shape[1]):
            col = fica_s[:, c]
            # Normalize to L1 = n for fair scale comparison
            col = col * (len(names_s) / max(float(np.sum(np.abs(col))), 1e-12))
            for vec in (np.maximum(col, 0.0), np.maximum(-col, 0.0)):
                q_pav, _ = mst_tree_pav_posthoc(adj_s, vec)
                for j in range(4):
                    fi_raw_aucs[j] = max(fi_raw_aucs[j], round(roc_auc_score_exact(mods_s[:, j], vec), 4))
                    fi_pav_aucs[j] = max(fi_pav_aucs[j], round(roc_auc_score_exact(mods_s[:, j], q_pav), 4))
                    selk = top_k_connected_superlevel(adj_s, q_pav, mod_sizes_s[j])
                    mk = np.zeros(len(names_s), dtype=bool); mk[selk] = True
                    fi_pav_f1s[j] = max(fi_pav_f1s[j], round(f1_prec_rec(mods_s[:, j], mk)[3], 4))
        out["a2_test_05"]["fastica_plus_posthoc_pav"] = {
            "aucs": fi_pav_aucs, "mean_auc": round(float(np.mean(fi_pav_aucs)), 4),
            "f1s": fi_pav_f1s, "mean_f1": round(float(np.mean(fi_pav_f1s)), 4),
        }
        print(f"  [a2_test_05] FastICA + post-hoc Tree-PAV: mean_AUC={np.mean(fi_pav_aucs):.4f} {fi_pav_aucs} | mean_F1={np.mean(fi_pav_f1s):.4f} {fi_pav_f1s}", flush=True)

        # 2) Pure L1-ICA (lambda = 1e6 * n -> graph penalty negligible) + post-hoc Tree-PAV
        pref_pure = os.path.join(tmpdir, "a2_pure")
        subprocess.run([
            "./build/ica_bnb", "a2_test_05", "data/synthetic/a2_test_05.mtx", "data/synthetic/a2_test_05.graph",
            "3", "both", "0.005", "15", pref_pure, "1000000.0"
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ev_pure_seq = eval_syn_from_json(pref_pure + "_seq.json", adj_s, mods_s)
        ev_pure_jnt = eval_syn_from_json(pref_pure + "_joint.json", adj_s, mods_s)
        out["a2_test_05"]["pure_l1_ica_seq_plus_pav"] = {k: v for k, v in ev_pure_seq.items() if k != "u_mat"}
        out["a2_test_05"]["pure_l1_ica_joint_plus_pav"] = {k: v for k, v in ev_pure_jnt.items() if k != "u_mat"}
        print(f"  [a2_test_05] Pure L1-ICA (Seq) + post-hoc PAV:   mean_AUC={ev_pure_seq['mean_auc']:.4f} {ev_pure_seq['aucs']} | mean_F1={ev_pure_seq['mean_f1']:.4f} | graph_err={ev_pure_seq['total_graph_err']:.1f}", flush=True)
        print(f"  [a2_test_05] Pure L1-ICA (Joint) + post-hoc PAV: mean_AUC={ev_pure_jnt['mean_auc']:.4f} {ev_pure_jnt['aucs']} | mean_F1={ev_pure_jnt['mean_f1']:.4f} | graph_err={ev_pure_jnt['total_graph_err']:.1f}", flush=True)

        # 3) Coupled ICA-BnB across lambda = 10*n, 2*n, 0.5*n
        for lm_label, lm_val in [("coupled_lam10n", 10.0), ("coupled_lam2n", 2.0), ("coupled_lam0.5n", 0.5)]:
            pref_c = os.path.join(tmpdir, f"a2_{lm_label}")
            subprocess.run([
                "./build/ica_bnb", "a2_test_05", "data/synthetic/a2_test_05.mtx", "data/synthetic/a2_test_05.graph",
                "3", "both", "0.015", "15", pref_c, str(lm_val)
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for mode_tag, pure_u in [("seq", ev_pure_seq["u_mat"]), ("joint", ev_pure_jnt["u_mat"])]:
                ev_c = eval_syn_from_json(f"{pref_c}_{mode_tag}.json", adj_s, mods_s)
                mean_ang, max_ang = max_frame_angle_deg(ev_c["u_mat"], pure_u)
                entry = {k: v for k, v in ev_c.items() if k != "u_mat"}
                entry["mean_angle_shift_deg"] = mean_ang
                entry["max_angle_shift_deg"] = max_ang
                out["a2_test_05"][f"{lm_label}_{mode_tag}"] = entry
                print(
                    f"  [a2_test_05] Coupled ({lm_label}, {mode_tag:5s}): mean_AUC={ev_c['mean_auc']:.4f} {ev_c['aucs']} | "
                    f"mean_F1={ev_c['mean_f1']:.4f} | graph_err={ev_c['total_graph_err']:.1f} | angle_shift={mean_ang:.2f}deg (max {max_ang:.2f}deg)",
                    flush=True,
                )

        # --- B. Real GSE29406 (real_test_new, n=2535) ---
        names_r, n2i_r, _ = load_mtx("data/real/real_test_new.mtx")
        adj_r = load_graph("data/real/real_test_new.graph", n2i_r)
        y_r = load_hyp_labels("data/real/real_test_new.hyp", names_r)
        n_r = len(names_r); n_hyp_r = int(y_r.sum())

        # 1) FastICA + post-hoc MST Tree-PAV
        fica_r = np.loadtxt("data/real/real_test_new.fast_ica")
        best_fp_auc = 0.0; best_fp_vec = None
        for c in range(fica_r.shape[1]):
            col = fica_r[:, c]
            col = col * (n_r / max(float(np.sum(np.abs(col))), 1e-12))
            for vec in (np.maximum(col, 0.0), np.maximum(-col, 0.0)):
                q_pav, _ = mst_tree_pav_posthoc(adj_r, vec)
                auc = roc_auc_score_exact(y_r, q_pav)
                if auc > best_fp_auc:
                    best_fp_auc = auc
                    best_fp_vec = q_pav
        sel100 = top_k_connected_superlevel(adj_r, best_fp_vec, 100)
        m100 = np.zeros(n_r, dtype=bool); m100[sel100] = True
        tp100, _, _, f1_100 = f1_prec_rec(y_r, m100)
        sel150 = top_k_connected_superlevel(adj_r, best_fp_vec, 150)
        m150 = np.zeros(n_r, dtype=bool); m150[sel150] = True
        tp150, _, _, f1_150 = f1_prec_rec(y_r, m150)
        out["real_test_new"]["fastica_plus_posthoc_pav"] = {
            "auc": round(best_fp_auc, 4),
            "top100_hits": tp100, "top100_f1": round(f1_100, 4), "top100_p": hypergeom_pval(n_r, n_hyp_r, len(sel100), tp100),
            "top150_hits": tp150, "top150_f1": round(f1_150, 4), "top150_p": hypergeom_pval(n_r, n_hyp_r, len(sel150), tp150),
        }
        print(f"  [GSE29406] FastICA + post-hoc Tree-PAV: AUC={best_fp_auc:.4f} | top100={tp100}/93 (F1={f1_100:.3f}) | top150={tp150}/93 (F1={f1_150:.3f})", flush=True)

        # 2) Pure L1-ICA (lambda = 1e6 * n) + post-hoc Tree-PAV
        pref_rp = os.path.join(tmpdir, "real_pure")
        subprocess.run([
            "./build/ica_bnb", "real_test_new", "data/real/real_test_new.mtx", "data/real/real_test_new.graph",
            "3", "both", "0.005", "30", pref_rp, "1000000.0"
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ev_rp_seq = eval_hypoxia_from_json(pref_rp + "_seq.json", adj_r, y_r)
        ev_rp_jnt = eval_hypoxia_from_json(pref_rp + "_joint.json", adj_r, y_r)
        out["real_test_new"]["pure_l1_ica_seq_plus_pav"] = {k: v for k, v in ev_rp_seq.items() if k != "u_mat"}
        out["real_test_new"]["pure_l1_ica_joint_plus_pav"] = {k: v for k, v in ev_rp_jnt.items() if k != "u_mat"}
        print(f"  [GSE29406] Pure L1-ICA (Seq) + post-hoc PAV:   AUC={ev_rp_seq['auc']:.4f} | top150={ev_rp_seq['top150_hits']}/93 (F1={ev_rp_seq['top150_f1']:.3f}) | graph_err={ev_rp_seq['total_graph_err']:.1f}", flush=True)
        print(f"  [GSE29406] Pure L1-ICA (Joint) + post-hoc PAV: AUC={ev_rp_jnt['auc']:.4f} | top150={ev_rp_jnt['top150_hits']}/93 (F1={ev_rp_jnt['top150_f1']:.3f}) | graph_err={ev_rp_jnt['total_graph_err']:.1f}", flush=True)

        # 3) Compare saved Coupled lam=10n (seq & joint) + Coupled lam=1n (joint)
        for label, path, pure_u in [
            ("coupled_lam10n_seq", "results/real_test_new_d3_seq.json", ev_rp_seq["u_mat"]),
            ("coupled_lam10n_joint", "results/real_test_new_d3_joint.json", ev_rp_jnt["u_mat"]),
        ]:
            ev_c = eval_hypoxia_from_json(path, adj_r, y_r)
            mean_ang, max_ang = max_frame_angle_deg(ev_c["u_mat"], pure_u)
            entry = {k: v for k, v in ev_c.items() if k != "u_mat"}
            entry["mean_angle_shift_deg"] = mean_ang
            entry["max_angle_shift_deg"] = max_ang
            out["real_test_new"][label] = entry
            print(
                f"  [GSE29406] Coupled ({label:20s}): AUC={ev_c['auc']:.4f} | top150={ev_c['top150_hits']}/93 (F1={ev_c['top150_f1']:.3f}) | "
                f"graph_err={ev_c['total_graph_err']:.1f} | angle_shift={mean_ang:.2f}deg (max {max_ang:.2f}deg)",
                flush=True,
            )

        # Also test strong graph coupling (lam = 1*n) in joint mode on GSE29406
        pref_r1 = os.path.join(tmpdir, "real_lam1")
        subprocess.run([
            "./build/ica_bnb", "real_test_new", "data/real/real_test_new.mtx", "data/real/real_test_new.graph",
            "3", "joint", "0.02", "15", pref_r1, "1.0"
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ev_r1 = eval_hypoxia_from_json(pref_r1 + "_joint.json", adj_r, y_r)
        mean_ang, max_ang = max_frame_angle_deg(ev_r1["u_mat"], ev_rp_jnt["u_mat"])
        entry = {k: v for k, v in ev_r1.items() if k != "u_mat"}
        entry["mean_angle_shift_deg"] = mean_ang
        entry["max_angle_shift_deg"] = max_ang
        out["real_test_new"]["coupled_lam1n_joint"] = entry
        print(
            f"  [GSE29406] Coupled (coupled_lam1n_joint ): AUC={ev_r1['auc']:.4f} | top150={ev_r1['top150_hits']}/93 (F1={ev_r1['top150_f1']:.3f}) | "
            f"graph_err={ev_r1['total_graph_err']:.1f} | angle_shift={mean_ang:.2f}deg (max {max_ang:.2f}deg)",
            flush=True,
        )

    return out


# ---------------------------------------------------------------------------
# Experiment 2: Hub-Bias Control (Lazareva et al., Genome Biology 2021)
#   30 Degree-Preserving Maslov-Sneppen Rewired PPI Graphs on GSE29406
# ---------------------------------------------------------------------------
def maslov_sneppen_rewire(edges, rng, swaps_per_edge=8):
    """Degree-preserving random rewiring via double-edge swaps (exact degree sequence preserved)."""
    edge_list = [(min(u, v), max(u, v)) for u, v in edges]
    edge_set = set(edge_list)
    m = len(edge_list)
    n_attempts = m * swaps_per_edge
    # Vectorized index sampling for speed
    idxs = rng.integers(0, m, size=(n_attempts, 2))
    flips = rng.integers(0, 2, size=n_attempts)
    accepted = 0
    for k in range(n_attempts):
        i, j = int(idxs[k, 0]), int(idxs[k, 1])
        if i == j:
            continue
        a, b = edge_list[i]
        c, d = edge_list[j]
        if a == c or a == d or b == c or b == d:
            continue
        if flips[k] == 0:
            e1 = (a, d) if a < d else (d, a)
            e2 = (c, b) if c < b else (b, c)
        else:
            e1 = (a, c) if a < c else (c, a)
            e2 = (b, d) if b < d else (d, b)
        if e1 in edge_set or e2 in edge_set:
            continue
        edge_set.remove((a, b))
        edge_set.remove((c, d))
        edge_set.add(e1)
        edge_set.add(e2)
        edge_list[i] = e1
        edge_list[j] = e2
        accepted += 1
    return edge_list, accepted


def run_hub_bias_control(n_rewires=30):
    print("\n" + "=" * 78)
    print(f"EXPERIMENT 2: HUB-BIAS CONTROL (LAZAREVA ET AL. 2021) — {n_rewires} REWIRED PPIs")
    print("=" * 78, flush=True)
    names, n2i, _ = load_mtx("data/real/real_test_new.mtx")
    adj_real = load_graph("data/real/real_test_new.graph", n2i)
    y_hyp = load_hyp_labels("data/real/real_test_new.hyp", names)

    real_edges = []
    for u in range(len(names)):
        for v in adj_real[u]:
            if u < v:
                real_edges.append((u, v))
    deg_real = [len(a) for a in adj_real]

    real_seq = eval_hypoxia_from_json("results/real_test_new_d3_seq.json", adj_real, y_hyp)
    real_jnt = eval_hypoxia_from_json("results/real_test_new_d3_joint.json", adj_real, y_hyp)
    print(
        f"  Real PPI (Seq d=3):   AUC={real_seq['auc']:.4f} | top100={real_seq['top100_hits']}/93 (F1={real_seq['top100_f1']:.3f}) | "
        f"top150={real_seq['top150_hits']}/93 (F1={real_seq['top150_f1']:.3f}) | graph_err={real_seq['total_graph_err']:.1f}",
        flush=True,
    )
    print(
        f"  Real PPI (Joint d=3): AUC={real_jnt['auc']:.4f} | top100={real_jnt['top100_hits']}/93 (F1={real_jnt['top100_f1']:.3f}) | "
        f"top150={real_jnt['top150_hits']}/93 (F1={real_jnt['top150_f1']:.3f}) | graph_err={real_jnt['total_graph_err']:.1f}",
        flush=True,
    )

    rng = np.random.default_rng(2026)
    rew_aucs, rew_f1_100, rew_f1_150, rew_hits_150, rew_gerr = [], [], [], [], []

    with tempfile.TemporaryDirectory() as tmpdir:
        for r in range(n_rewires):
            rew_edges, n_swaps = maslov_sneppen_rewire(real_edges, rng, swaps_per_edge=6)
            # Sanity-check exact degree sequence preservation on first rewire
            if r == 0:
                deg_chk = [0] * len(names)
                for u, v in rew_edges:
                    deg_chk[u] += 1; deg_chk[v] += 1
                assert deg_chk == deg_real, "Degree sequence not preserved!"
                overlap = len(set(rew_edges) & set(real_edges))
                print(f"  Verified exact degree sequence preserved ({n_swaps} swaps, edge overlap={overlap}/{len(real_edges)} = {100.0*overlap/len(real_edges):.1f}%)", flush=True)

            gpath = os.path.join(tmpdir, f"rew_{r}.graph")
            with open(gpath, "w") as gf:
                for u, v in rew_edges:
                    gf.write(f"{names[u]} {names[v]}\n")

            pref = os.path.join(tmpdir, f"rew_{r}_out")
            subprocess.run([
                "./build/ica_bnb", "real_test_new", "data/real/real_test_new.mtx", gpath,
                "3", "seq", "0.02", "20", pref, "10.0"
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            adj_rew = [[] for _ in range(len(names))]
            for u, v in rew_edges:
                adj_rew[u].append(v); adj_rew[v].append(u)
            ev = eval_hypoxia_from_json(pref + "_seq.json", adj_rew, y_hyp)
            rew_aucs.append(ev["auc"])
            rew_f1_100.append(ev["top100_f1"])
            rew_f1_150.append(ev["top150_f1"])
            rew_hits_150.append(ev["top150_hits"])
            rew_gerr.append(ev["total_graph_err"])
            if (r + 1) % 10 == 0:
                print(f"  Completed {r+1}/{n_rewires} rewired PPIs (mean AUC={np.mean(rew_aucs):.4f}, mean top150 F1={np.mean(rew_f1_150):.3f}, mean graph_err={np.mean(rew_gerr):.1f})", flush=True)

    def summarize(arr, real_val, lower_is_better=False):
        mu = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        z = (real_val - mu) / sd if sd > 1e-12 else 0.0
        if lower_is_better:
            emp_p = (1 + sum(1 for x in arr if x <= real_val)) / (len(arr) + 1)
        else:
            emp_p = (1 + sum(1 for x in arr if x >= real_val)) / (len(arr) + 1)
        return {
            "real_seq": real_val,
            "rewired_mean": round(mu, 4),
            "rewired_std": round(sd, 4),
            "rewired_min": round(float(np.min(arr)), 4),
            "rewired_max": round(float(np.max(arr)), 4),
            "z_score": round(z, 2),
            "empirical_p": round(emp_p, 4),
        }

    res = {
        "n_rewires": n_rewires,
        "real_seq": {k: v for k, v in real_seq.items() if k != "u_mat"},
        "real_joint": {k: v for k, v in real_jnt.items() if k != "u_mat"},
        "auc_vs_rewired": summarize(rew_aucs, real_seq["auc"], lower_is_better=False),
        "top100_f1_vs_rewired": summarize(rew_f1_100, real_seq["top100_f1"], lower_is_better=False),
        "top150_f1_vs_rewired": summarize(rew_f1_150, real_seq["top150_f1"], lower_is_better=False),
        "top150_hits_vs_rewired": summarize(rew_hits_150, real_seq["top150_hits"], lower_is_better=False),
        "graph_err_vs_rewired": summarize(rew_gerr, real_seq["total_graph_err"], lower_is_better=True),
    }
    print("\n  SUMMARY (Real PPI Seq vs. 30 Degree-Preserving Rewired PPIs):")
    print(f"    Graph Error: Real={real_seq['total_graph_err']:.1f} vs Rewired={res['graph_err_vs_rewired']['rewired_mean']:.1f} +/- {res['graph_err_vs_rewired']['rewired_std']:.1f} (z={res['graph_err_vs_rewired']['z_score']:.2f}, p={res['graph_err_vs_rewired']['empirical_p']:.4f})")
    print(f"    Hypoxia AUC: Real={real_seq['auc']:.4f} (Joint {real_jnt['auc']:.4f}) vs Rewired={res['auc_vs_rewired']['rewired_mean']:.4f} +/- {res['auc_vs_rewired']['rewired_std']:.4f} (z={res['auc_vs_rewired']['z_score']:.2f}, p={res['auc_vs_rewired']['empirical_p']:.4f})")
    print(f"    Top-150 F1 : Real={real_seq['top150_f1']:.4f} (Joint {real_jnt['top150_f1']:.4f}) vs Rewired={res['top150_f1_vs_rewired']['rewired_mean']:.4f} +/- {res['top150_f1_vs_rewired']['rewired_std']:.4f} (z={res['top150_f1_vs_rewired']['z_score']:.2f}, p={res['top150_f1_vs_rewired']['empirical_p']:.4f})", flush=True)
    return res


# ---------------------------------------------------------------------------
# Experiment 3: Full-Interactome Benchmark on real_test_05 (n=9,169, |E|=314,235)
# ---------------------------------------------------------------------------
def run_full_interactome_benchmark():
    print("\n" + "=" * 78)
    print("EXPERIMENT 3: FULL INTERACTOME BENCHMARK (real_test_05, n=9,169, |E|=314,235)")
    print("=" * 78, flush=True)
    names, n2i, X = load_mtx("data/real/real_test_05.mtx")
    adj = load_graph("data/real/real_test_05.graph", n2i)
    y_hyp = load_hyp_labels("data/real/real_test_05.hyp", names)
    n = len(names); n_hyp = int(y_hyp.sum())
    print(f"Dataset: n={n} genes, |E|={sum(len(a) for a in adj)//2} edges, HALLMARK_HYPOXIA in graph={n_hyp}", flush=True)

    c0, c1, c2, c3 = X[:, 0:3], X[:, 3:6], X[:, 6:9], X[:, 9:12]
    _, p_c2_c0 = stats.ttest_ind(c2, c0, axis=1, equal_var=True)
    _, p_c2_c0_up = stats.ttest_ind(c2, c0, axis=1, equal_var=True, alternative="greater")
    _, p_anova = stats.f_oneway(c0.T, c1.T, c2.T, c3.T)

    # 2x2 factorial linear model (~ Hypoxia + Acidosis + interaction)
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
    t_ols = est / np.maximum(np.sqrt(s2 * c_scale), 1e-12)
    p_fact_ols_up = stats.t.sf(t_ols, df=8)
    s0_2 = float(np.median(s2))
    s2_mod = (4.0 * s0_2 + 8.0 * s2) / 12.0
    t_mod = est / np.maximum(np.sqrt(s2_mod * c_scale), 1e-12)
    p_fact_mod_up = stats.t.sf(t_mod, df=12)

    rows = []
    for label, pvals, fdr_list in [
        ("BioNet (Hypoxia vs Ctrl, two-sided 3v3)", p_c2_c0, [1e-4, 1e-5]),
        ("BioNet (Hypoxia vs Ctrl, one-sided UP 3v3)", p_c2_c0_up, [1e-3, 1e-4]),
        ("BioNet (2x2 Factorial OLS, one-sided UP 12-sample)", p_fact_ols_up, [1e-4, 1e-5, 1e-6]),
        ("BioNet (2x2 Factorial limma-mod, one-sided UP 12-sample)", p_fact_mod_up, [1e-5, 1e-6, 1e-7]),
        ("BioNet (1-way ANOVA)", p_anova, [1e-7, 1e-9]),
    ]:
        lam, a = fit_bum_model(pvals)
        for fdr in fdr_list:
            sc, _ = bionet_score_nodes(pvals, lam, a, fdr)
            auc_c = roc_auc_score_exact(y_hyp, sc)
            sel, _, gap, status, dt = solve_exact_mwcs_scip(adj, sc, time_limit=15.0)
            m = np.zeros(n, dtype=bool); m[sel] = True
            tp, prec, rec, f1 = f1_prec_rec(y_hyp, m)
            hp = hypergeom_pval(n, n_hyp, len(sel), tp)
            entry = {
                "method": f"{label} [FDR={fdr}]",
                "auc_score": round(auc_c, 4),
                "module_size": len(sel),
                "hypoxia_hits": tp,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "hypergeom_p": hp,
                "mip_gap_pct": round(gap, 3),
                "time_sec": round(dt, 2),
                "connected": True,
            }
            print(f"  {entry['method']}: AUC={auc_c:.4f} | |S|={len(sel):4d}, hits={tp:2d}/{n_hyp} (F1={f1:.3f}, p={hp:.2e}) | gap={gap:.2f}% ({dt:.2f}s)", flush=True)
            rows.append(entry)

    # FastICA (d=3, no graph)
    S_fi = run_fastica_numpy(X, n_comp=3, seed=42)
    best_fi_auc = 0.0; best_fi_vec = None
    for j in range(S_fi.shape[1]):
        for sgn in (1.0, -1.0):
            a = roc_auc_score_exact(y_hyp, sgn * S_fi[:, j])
            if a > best_fi_auc:
                best_fi_auc = a; best_fi_vec = sgn * S_fi[:, j]
    top150 = np.argsort(-best_fi_vec)[:150]
    m_f = np.zeros(n, dtype=bool); m_f[top150] = True
    tp_f, prec_f, rec_f, f1_f = f1_prec_rec(y_hyp, m_f)
    hp_f = hypergeom_pval(n, n_hyp, 150, tp_f)
    fi_conn = is_connected_subgraph(adj, top150.tolist())
    print(f"  FastICA (d=3, no graph): AUC={best_fi_auc:.4f} | top-150: hits={tp_f}/{n_hyp} (F1={f1_f:.3f}, p={hp_f:.2e}) | connected={fi_conn}", flush=True)
    rows.append({
        "method": "FastICA (d=3, Unsupervised, no graph)",
        "auc_score": round(best_fi_auc, 4),
        "module_size": 150,
        "hypoxia_hits": tp_f,
        "precision": round(prec_f, 4),
        "recall": round(rec_f, 4),
        "f1": round(f1_f, 4),
        "hypergeom_p": hp_f,
        "connected": fi_conn,
    })

    # ICA-BnB (d=3, Sequential, <= 1.98% certified)
    ev_ours = eval_hypoxia_from_json("results/real_test_05_d3_seq.json", adj, y_hyp)
    print(
        f"  Ours: ICA-BnB Seq (d=3, <=1.98% cert): AUC={ev_ours['auc']:.4f} | "
        f"conn top-100: hits={ev_ours['top100_hits']}/{n_hyp} (F1={ev_ours['top100_f1']:.3f}, p={ev_ours['top100_p']:.2e}) | "
        f"conn top-150: hits={ev_ours['top150_hits']}/{n_hyp} (F1={ev_ours['top150_f1']:.3f}, p={ev_ours['top150_p']:.2e})",
        flush=True,
    )
    rows.append({
        "method": "Ours: ICA-BnB Seq (d=3, <=1.98% cert, Unsupervised)",
        "auc_score": ev_ours["auc"],
        "top100_size": ev_ours["top100_size"],
        "top100_hits": ev_ours["top100_hits"],
        "top100_f1": ev_ours["top100_f1"],
        "top100_p": ev_ours["top100_p"],
        "top150_size": ev_ours["top150_size"],
        "top150_hits": ev_ours["top150_hits"],
        "top150_f1": ev_ours["top150_f1"],
        "top150_p": ev_ours["top150_p"],
        "connected": True,
    })

    return {"n": n, "edges": sum(len(a) for a in adj) // 2, "n_hyp": n_hyp, "results": rows}


def main():
    t0 = time.time()
    out = {
        "decoupled_baseline": run_decoupled_baseline(),
        "hub_bias_control": run_hub_bias_control(n_rewires=30),
        "full_interactome_real_test_05": run_full_interactome_benchmark(),
        "total_wall_sec": round(time.time() - t0, 2),
    }
    with open("results/reviewer_controls.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved all reviewer control results to results/reviewer_controls.json ({out['total_wall_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
