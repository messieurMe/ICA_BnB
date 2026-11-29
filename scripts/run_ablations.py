#!/usr/bin/env python3
"""
Parameter Sensitivity Ablations on GSE29406 (real_test_new):
  1. Lambda-sensitivity: lambda / n in {0.5, 1, 2, 5, 10, 25, 50} (d_pca=3, sequential)
  2. d_pca-sensitivity:  d_pca in {2, 3, 4, 5} (lambda=10n, sequential)

Measures biological accuracy (HALLMARK_HYPOXIA ROC-AUC, connected top-100 hits/F1/p-val),
graph regularization weight fraction, certified optimality gap, and wall-clock runtime.
"""
import json
import os
import subprocess
import tempfile
import time

import numpy as np
from scipy.stats import hypergeom


def load_mtx_names(path):
    names = []
    with open(path) as f:
        for line in f:
            p = line.strip().split()
            if p:
                names.append(p[0])
    return names


def load_hypoxia(path):
    with open(path) as f:
        return set(line.strip() for line in f if line.strip())


def roc_auc(scores, labels):
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # Tie handling
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    r_pos = ranks[labels == 1].sum()
    n1, n0 = len(pos), len(neg)
    return float((r_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def eval_seq_json(json_path, labels):
    data = json.load(open(json_path))
    n = len(labels)
    n_pos = int(labels.sum())

    best_auc = 0.0
    best_top100 = {"hits": 0, "f1": 0.0, "pval": 1.0, "size": 0}
    max_gap = 0.0
    total_time = 0.0
    graph_ratios = []
    all_conn = True

    for c in data["components"]:
        max_gap = max(max_gap, float(c["rel_gap_pct"]))
        total_time += float(c["elapsed_sec"])
        all_conn = all_conn and bool(c["q_connected"]) and bool(c["t_connected"])
        ica_t = float(c["ica_term"])
        g_err = float(c["err_f"]) + float(c["err_g"])
        if ica_t > 1e-12:
            graph_ratios.append(100.0 * g_err / ica_t)

        q = np.array(c["q"], dtype=np.float64)
        t = np.array(c["t"], dtype=np.float64)
        for vec in (q, t, q - t, t - q):
            auc = roc_auc(vec, labels)
            if auc > best_auc:
                best_auc = auc
        for vec in (q, t):
            pos_idx = np.nonzero(vec > 1e-12)[0]
            if len(pos_idx) == 0:
                continue
            # Best connected superlevel set near size ~100
            uniq = np.unique(vec[pos_idx])
            best_tau_diff = 10**9
            chosen = None
            for tau in uniq:
                mask = vec >= tau - 1e-12
                sz = int(mask.sum())
                if 20 <= sz <= 200 and abs(sz - 100) < best_tau_diff:
                    best_tau_diff = abs(sz - 100)
                    chosen = mask
            if chosen is not None:
                sz = int(chosen.sum())
                hits = int(labels[chosen].sum())
                prec = hits / sz
                rec = hits / n_pos
                f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
                pval = float(hypergeom.sf(hits - 1, n, n_pos, sz))
                if f1 > best_top100["f1"]:
                    best_top100 = {"hits": hits, "size": sz, "f1": round(f1, 4), "pval": pval}

    return {
        "explained_var_pct": round(float(data["explained_var_pct"]), 2),
        "best_hypoxia_auc": round(best_auc, 4),
        "best_connected_module": best_top100,
        "max_gap_pct": round(max_gap, 3),
        "mean_graph_err_pct_of_ica": round(float(np.mean(graph_ratios)), 2) if graph_ratios else 0.0,
        "total_time_sec": round(total_time, 2),
        "all_connected": all_conn,
    }


def main():
    mtx = "data/real/real_test_new.mtx"
    graph = "data/real/real_test_new.graph"
    hyp_path = "data/real/real_test_new.hyp"

    names = load_mtx_names(mtx)
    hyp_set = load_hypoxia(hyp_path)
    labels = np.array([1 if nm in hyp_set else 0 for nm in names], dtype=np.int32)
    print(f"Loaded real_test_new: n={len(names)}, hypoxia_in_graph={labels.sum()}", flush=True)

    results = {"lambda_ablation_d3": [], "dpca_ablation_lam10": []}

    with tempfile.TemporaryDirectory() as tmpdir:
        print("\n=== 1. LAMBDA SENSITIVITY ABLATION (real_test_new, d_pca=3, Sequential) ===", flush=True)
        for lm in [0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0]:
            prefix = os.path.join(tmpdir, f"lam_{lm}")
            cmd = [
                "./build/ica_bnb", "real_test_new", mtx, graph,
                "3", "seq", "0.02", "25", prefix, str(lm)
            ]
            t0 = time.time()
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            wall = time.time() - t0
            metrics = eval_seq_json(prefix + "_seq.json", labels)
            metrics["lambda_mult"] = lm
            metrics["wall_sec"] = round(wall, 2)
            results["lambda_ablation_d3"].append(metrics)
            bm = metrics["best_connected_module"]
            print(
                f"  lambda={lm:4.1f}*n | AUC={metrics['best_hypoxia_auc']:.4f} | "
                f"ConnMod(|S|={bm['size']:3d}, hits={bm['hits']:2d}, F1={bm['f1']:.3f}, p={bm['pval']:.1e}) | "
                f"GraphErr/ICA={metrics['mean_graph_err_pct_of_ica']:5.2f}% | "
                f"MaxGap={metrics['max_gap_pct']:5.2f}% | {wall:5.2f}s",
                flush=True,
            )

        print("\n=== 2. d_pca SENSITIVITY ABLATION (real_test_new, lambda=10*n, Sequential) ===", flush=True)
        for d in [2, 3, 4, 5]:
            prefix = os.path.join(tmpdir, f"d_{d}")
            tlim = "45" if d >= 5 else "25"
            cmd = [
                "./build/ica_bnb", "real_test_new", mtx, graph,
                str(d), "seq", "0.02", tlim, prefix, "10.0"
            ]
            t0 = time.time()
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            wall = time.time() - t0
            metrics = eval_seq_json(prefix + "_seq.json", labels)
            metrics["d_pca"] = d
            metrics["wall_sec"] = round(wall, 2)
            results["dpca_ablation_lam10"].append(metrics)
            bm = metrics["best_connected_module"]
            print(
                f"  d_pca={d} (Var={metrics['explained_var_pct']:5.2f}%) | AUC={metrics['best_hypoxia_auc']:.4f} | "
                f"ConnMod(|S|={bm['size']:3d}, hits={bm['hits']:2d}, F1={bm['f1']:.3f}, p={bm['pval']:.1e}) | "
                f"MaxGap={metrics['max_gap_pct']:5.2f}% | {wall:5.2f}s",
                flush=True,
            )

    out_path = "results/ablations.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved ablation results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
