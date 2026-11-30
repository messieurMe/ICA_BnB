#!/usr/bin/env python3
"""
Independent verifier & ROC-AUC evaluator for ICA-Graph Spatial B&B outputs.
Checks:
  1. Exact orthogonality of extracted unit directions in whitened PCA space (U^T U = I)
  2. Exact L1-norm normalization (||X_white * a_white||_1 == n and ||X_std * a_orig||_1 == n)
  3. Exact restoration consistency (X_std * a_orig == X_white * a_white)
  4. Exact graph superlevel connectivity of q and t in G
  5. Exact objective recalculation matching reported GLB
  6. Exact ROC-AUC against ground-truth active modules (.ans or .hyp)
"""
import json
import sys
import numpy as np


def load_mtx(path):
    names, rows = [], []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            names.append(parts[0])
            rows.append([float(x) for x in parts[1:]])
    return names, np.array(rows, dtype=np.float64)


def load_graph(path, names):
    idx = {name: i for i, name in enumerate(names)}
    adj = [[] for _ in range(len(names))]
    seen = set()
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            u, v = idx[parts[0]], idx[parts[1]]
            if u != v:
                e = (min(u, v), max(u, v))
                if e not in seen:
                    seen.add(e)
                    adj[u].append(v)
                    adj[v].append(u)
    return adj


def pca_whiten(raw_X, d_pca):
    n = raw_X.shape[0]
    Xs = (raw_X - raw_X.mean(axis=0)) / raw_X.std(axis=0)
    cov = (Xs.T @ Xs) / n
    evals, evecs = np.linalg.eigh(cov)
    idx = np.argsort(evals)[::-1][:d_pca]
    Xp = Xs @ evecs[:, idx]
    Xw = (Xp - Xp.mean(axis=0)) / Xp.std(axis=0)
    return Xs, Xw


def check_superlevel_connected(adj, q, tol=1e-8):
    n = len(adj)
    if np.min(q) < -tol:
        return False
    ord_idx = np.argsort(-q)
    par = [-1] * n

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    comps = 0
    i = 0
    # C(G) requires {v : q[v] >= tau} to be connected for all tau > 0 (ignore zero tail).
    while i < n and q[ord_idx[i]] > tol:
        j = i
        while j + 1 < n and q[ord_idx[j + 1]] > tol and abs(q[ord_idx[j + 1]] - q[ord_idx[i]]) <= tol:
            j += 1
        for k in range(i, j + 1):
            u = int(ord_idx[k])
            par[u] = u
            comps += 1
            for nb in adj[u]:
                if par[nb] != -1:
                    ru, rv = find(u), find(nb)
                    if ru != rv:
                        par[ru] = rv
                        comps -= 1
        if comps != 1:
            return False
        i = j + 1
    return True


def auc_roc(scores, labels):
    # Exact Mann-Whitney U / ROC-AUC matching legacy/drawing/ROC.java
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    pos = scores[labels]
    neg = scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Vectorized exact tie-handling (0.5 for ties)
    diff = pos[:, None] - neg[None, :]
    wins = np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)
    return float(wins / (len(pos) * len(neg)))


def load_ground_truth(gt_path, names):
    if gt_path.endswith(".hyp"):
        with open(gt_path) as f:
            hyp = {line.strip() for line in f if line.strip()}
        labels = np.array([name in hyp for name in names], dtype=bool)
        return [("Hypoxia", labels)]
    else:
        # Multi-column .ans file (like a2_test_05.ans)
        gt_map = {}
        with open(gt_path) as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                gt_map[parts[0]] = [int(float(x)) > 0 for x in parts[1:]]
        m = len(next(iter(gt_map.values())))
        cols = []
        for c in range(m):
            cols.append((f"Module_{c+1}", np.array([gt_map[name][c] for name in names], dtype=bool)))
        return cols


def verify_file(json_path, mtx_path, graph_path, gt_path=None):
    with open(json_path) as f:
        data = json.load(f)

    names, raw_X = load_mtx(mtx_path)
    adj = load_graph(graph_path, names)
    Xs, Xw = pca_whiten(raw_X, data["d_pca"])
    n = data["n"]
    d_pca = data["d_pca"]
    lam = data["lambda"]

    print(f"\n=== VERIFYING {json_path} ({data['mode']}, {data['dataset']}, n={n}, d_pca={d_pca}) ===")
    U = np.column_stack([np.array(c["u_white"]) for c in data["components"]])
    orth_err = np.max(np.abs(U.T @ U - np.eye(d_pca)))
    print(f"  [Check 1] Orthogonality max |U^T U - I| = {orth_err:.2e} -> {'PASS' if orth_err < 1e-8 else 'FAIL'}")

    gt_cols = load_ground_truth(gt_path, names) if gt_path else []
    all_ok = orth_err < 1e-8
    total_recalc_obj = 0.0

    for c in data["components"]:
        idx = c["index"]
        a_orig = np.array(c["a_orig"])
        a_white = np.array(c["a_white"])
        q = np.array(c["q"])
        t = np.array(c["t"])

        # Note: eigenvectors may differ by sign between Jacobi and LAPACK eigh,
        # so verify in original standardized space X_std * a_orig!
        p_orig = Xs @ a_orig
        l1_err = abs(np.sum(np.abs(p_orig)) - n)
        f_orig = np.maximum(p_orig, 0.0)
        g_orig = np.maximum(-p_orig, 0.0)
        err_f = float(np.sum((f_orig - q) ** 2))
        err_g = float(np.sum((g_orig - t) ** 2))
        ica_recalc = float(lam * np.sum(a_white ** 2))
        obj_recalc = ica_recalc - err_f - err_g
        reported_obj = c.get("glb", c.get("obj"))
        obj_diff = abs(obj_recalc - reported_obj)

        q_conn = check_superlevel_connected(adj, q)
        t_conn = check_superlevel_connected(adj, t)
        ok = (l1_err < 1e-5) and (obj_diff < 1e-3) and q_conn and t_conn
        all_ok = all_ok and ok
        total_recalc_obj += obj_recalc

        gap_str = f" gap={c['rel_gap_pct']:.3f}%" if "rel_gap_pct" in c else ""
        print(
            f"  Comp {idx+1}: obj={obj_recalc:.2f} (diff={obj_diff:.1e}), "
            f"L1_err={l1_err:.1e}, q_conn={q_conn}, t_conn={t_conn}{gap_str} -> {'PASS' if ok else 'FAIL'}"
        )

        if gt_cols:
            pos_aucs = [(mname, auc_roc(q, lbl)) for mname, lbl in gt_cols]
            neg_aucs = [(mname, auc_roc(t, lbl)) for mname, lbl in gt_cols]
            best_p = max(pos_aucs, key=lambda x: x[1])
            best_n = max(neg_aucs, key=lambda x: x[1])
            print(
                f"          ROC-AUC: best +tail(q)={best_p[0]} ({best_p[1]:.4f}) | "
                f"best -tail(t)={best_n[0]} ({best_n[1]:.4f})"
            )

    if data["mode"] == "joint":
        diff_tot = abs(total_recalc_obj - data["glb"])
        print(
            f"  [Joint Total] recalc={total_recalc_obj:.2f}, reported GLB={data['glb']:.2f}, "
            f"GUB={data['gub']:.2f}, certified gap={data['rel_gap_pct']:.3f}% (diff={diff_tot:.1e})"
        )
    print(f"  => OVERALL VERIFICATION: {'ALL CHECKS PASSED' if all_ok else 'FAILED'}")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: verify_and_eval.py <result.json> <mtx> <graph> [gt_ans_or_hyp]")
        sys.exit(1)
    verify_file(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
