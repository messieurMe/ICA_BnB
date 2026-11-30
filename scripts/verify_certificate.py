#!/usr/bin/env python3
"""
Standalone Independent Global Optimality Certificate Verifier for Proposal B.

Shares ZERO code with the C++ solver. Given a certificate JSON (*_seq_cert.json or
*_joint_cert.json), the raw expression matrix (.mtx), and the interactome graph (.graph),
this script independently proves:

  1. Exact Whitening & Deflation Subspace Validity:
       - X_white = X_std @ recovery_W has (1/n) X_white^T X_white == I and matches the
         exact top-d_pca eigenspace of (1/n) X_std^T X_std.
       - For sequential certificates: each component's lift_matrix L satisfies
         L^T L == I and L^T u_white[prev] == 0 (exact orthogonal complement).
  2. Exact Disjoint Space Tiling (ZERO holes, ZERO overlaps):
       - Using ONLY raw (lo, hi) box coordinates, proves via recursive guillotine
         hyperplane decomposition + exact volume equality that the leaf boxes form
         a 100% disjoint partition of all d hypercube faces covering S^{d-1}
         (Sequential) or the full surjective Givens domain [-pi/2, pi/2]^M (Joint).
  3. Independent Leaf Upper Bound & Dual Feasibility Audit:
       - Independently recomputes the exact O(rho^2) spherical-cap Step-2 ICA upper
         bound on 100% of leaf boxes.
       - Independently recomputes the Layer-Cake Multi-Hop Goemans-Williamson
         NW-PCST dual lower bound (with explicit dual-packing feasibility checks)
         on Step-3 leaf boxes and verifies every audited leaf satisfies UB <= GUB.

Usage:
  python3 scripts/verify_certificate.py <cert.json> <mtx> <graph> [--max-step3 N]
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time

# Prevent OpenBLAS/OMP thread oversubscription or post-fork deadlocks in worker processes
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np


def load_mtx(path):
    names, rows = [], []
    with open(path) as f:
        for line in f:
            p = line.strip().split()
            if p:
                names.append(p[0])
                rows.append([float(x) for x in p[1:]])
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    return names, name_to_idx, np.array(rows, dtype=np.float64)


def load_graph(path, name_to_idx):
    n = len(name_to_idx)
    adj = [[] for _ in range(n)]
    seen = set()
    with open(path) as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 2:
                continue
            if p[0] in name_to_idx and p[1] in name_to_idx:
                u, v = name_to_idx[p[0]], name_to_idx[p[1]]
                if u != v:
                    e = (min(u, v), max(u, v))
                    if e not in seen:
                        seen.add(e)
                        adj[u].append(v)
                        adj[v].append(u)
    return adj


def verify_whitening(X_raw, recovery_W):
    n, d0 = X_raw.shape
    mu = X_raw.mean(axis=0)
    sd = np.sqrt(((X_raw - mu) ** 2).mean(axis=0))
    sd = np.where(sd < 1e-15, 1.0, sd)
    X_std = (X_raw - mu) / sd

    W = np.array(recovery_W, dtype=np.float64)
    d_pca = W.shape[1]
    X_white = X_std @ W

    # Check zero mean & identity covariance
    mean_err = float(np.max(np.abs(X_white.mean(axis=0))))
    cov_w = (X_white.T @ X_white) / n
    cov_err = float(np.max(np.abs(cov_w - np.eye(d_pca))))

    # Check columns of W span exact top-d_pca eigenspace of (1/n) X_std^T X_std
    cov_std = (X_std.T @ X_std) / n
    evals, evecs = np.linalg.eigh(cov_std)
    order = np.argsort(-evals)
    V_top = evecs[:, order[:d_pca]]
    # Project normalized columns of W onto V_top
    W_unit = W / np.linalg.norm(W, axis=0, keepdims=True)
    proj_err = float(np.max(np.abs(W_unit - V_top @ (V_top.T @ W_unit))))

    ok = (mean_err < 1e-9) and (cov_err < 1e-9) and (proj_err < 1e-7)
    return ok, X_white, mean_err, cov_err, proj_err


def verify_exact_tiling(lo_arr, hi_arr, dom_lo, dom_hi, tol=1e-9):
    """
    Independently proves that boxes [lo_arr[i], hi_arr[i]] form an EXACT, DISJOINT
    partition of [dom_lo, dom_hi] (ZERO holes, ZERO overlaps) via recursive
    guillotine-hyperplane decomposition + exact volume equality.
    """
    num_boxes, dim = lo_arr.shape
    if num_boxes == 0:
        return False, "empty box list"

    # 1. Basic box validity & containment
    if np.any(hi_arr <= lo_arr + 1e-15):
        return False, "degenerate box (lo >= hi)"
    if np.any(lo_arr < dom_lo - tol) or np.any(hi_arr > dom_hi + tol):
        return False, "box outside domain bounds"

    # 2. Exact volume conservation check
    vol_sum = float(np.sum(np.prod(hi_arr - lo_arr, axis=1)))
    dom_vol = float(np.prod(dom_hi - dom_lo))
    if abs(vol_sum - dom_vol) > 1e-8 * max(1.0, dom_vol):
        return False, f"volume mismatch: sum={vol_sum:.12g} vs domain={dom_vol:.12g}"

    # 3. Iterative guillotine partition check (avoids Python recursion limit on deep trees)
    stack = [(np.arange(num_boxes, dtype=np.int32), dom_lo.copy(), dom_hi.copy())]
    while stack:
        idxs, d_lo, d_hi = stack.pop()
        if len(idxs) == 1:
            b = idxs[0]
            if np.max(np.abs(lo_arr[b] - d_lo)) > tol or np.max(np.abs(hi_arr[b] - d_hi)) > tol:
                return False, f"leaf box {b} does not match exact sub-domain"
            continue

        # Find any coordinate k with a clean non-cutting hyperplane c in (d_lo[k], d_hi[k])
        found_split = False
        sub_lo = lo_arr[idxs]
        sub_hi = hi_arr[idxs]
        for k in range(dim):
            order = np.argsort(sub_lo[:, k], kind="mergesort")
            s_lo = sub_lo[order, k]
            s_hi = sub_hi[order, k]
            pref_max_hi = np.maximum.accumulate(s_hi)
            # Clean cut between i and i+1 if max_{j<=i} hi[j] <= lo[i+1] + tol
            gaps = np.where(pref_max_hi[:-1] <= s_lo[1:] + 1e-11)[0]
            for pos in gaps:
                c = 0.5 * (pref_max_hi[pos] + s_lo[pos + 1])
                if c > d_lo[k] + 1e-11 and c < d_hi[k] - 1e-11:
                    left_idxs = idxs[order[: pos + 1]]
                    right_idxs = idxs[order[pos + 1 :]]
                    ld_hi = d_hi.copy()
                    ld_hi[k] = c
                    rd_lo = d_lo.copy()
                    rd_lo[k] = c
                    stack.append((left_idxs, d_lo, ld_hi))
                    stack.append((right_idxs, rd_lo, d_hi))
                    found_split = True
                    break
            if found_split:
                break

        if not found_split:
            return False, f"no clean disjoint guillotine split for {len(idxs)} boxes (overlap or hole)"

    return True, f"EXACT disjoint tiling ({num_boxes} leaves, vol={vol_sum:.10g})"


def bound_unit_ball_py(X, row_norm_sq, lambda_val, u_c, rho):
    """
    Independent NumPy computation of the exact O(rho^2) spherical-cap Step-2 ICA upper bound
    and exact coordinate bounds [f_lo, f_hi], [g_lo, g_hi].
    """
    n = X.shape[0]
    if rho >= 2.0:
        return math.inf, None, None, None, None

    rho_safe = min(2.0, rho * (1.0 + 1e-12) + 1e-12)
    half_r2 = min(2.0, 0.5 * rho_safe * rho_safe)
    perp_r = min(1.0, rho_safe)

    x_par = X @ u_c
    perp_sq = np.maximum(0.0, row_norm_sq - x_par * x_par)
    x_perp = np.sqrt(perp_sq)
    pad = 1e-12 * (np.abs(x_par) + x_perp + 1.0)
    rlo = x_par - np.maximum(0.0, x_par) * half_r2 - x_perp * perp_r - pad
    rhi = x_par - np.minimum(0.0, x_par) * half_r2 + x_perp * perp_r + pad

    pos_mask = rlo >= 0.0
    neg_mask = (~pos_mask) & (rhi <= 0.0)
    amb_mask = (~pos_mask) & (~neg_mask)

    c_vec = X[pos_mask].sum(axis=0) - X[neg_mask].sum(axis=0)
    l1_hi_ambig = float(np.maximum(np.abs(rlo[amb_mask]), np.abs(rhi[amb_mask])).sum())

    c_par = float(np.dot(c_vec, u_c))
    c_perp = math.sqrt(max(0.0, float(np.dot(c_vec, c_vec)) - c_par * c_par))
    c_pad = 1e-12 * (abs(c_par) + c_perp + 1.0)
    l1_lo = c_par - max(0.0, c_par) * half_r2 - c_perp * perp_r - c_pad
    l1_hi = c_par - min(0.0, c_par) * half_r2 + c_perp * perp_r + l1_hi_ambig + c_pad

    if l1_lo <= 1e-9:
        return math.inf, None, None, None, None

    s_hi = (n / l1_lo) * (1.0 + 1e-12)
    s_lo = (n / l1_hi) * (1.0 - 1e-12) if l1_hi > 1e-12 else 0.0
    ub_ica = lambda_val * s_hi * s_hi

    flo = np.where(rlo > 0.0, s_lo * rlo, 0.0)
    fhi = np.where(rhi > 0.0, s_hi * rhi, 0.0)
    glo = np.where(rhi < 0.0, s_lo * (-rhi), 0.0)
    ghi = np.where(rlo < 0.0, s_hi * (-rlo), 0.0)
    return ub_ica, flo, fhi, glo, ghi


def gw_pcst_dual_lb_py(adj, f_lo, f_hi, pos_lo_nodes, tau_lo, tau_hi, max_rounds=48):
    """
    Independent pure-Python Multi-Hop Goemans-Williamson Unrooted NW-PCST Dual Lower Bound,
    with explicit weak-duality packing feasibility assertions on EVERY bin:
      1. Every non-H vertex w satisfies sum_{C : w in boundary(C)} y_C <= tau_lo - f_hi[w].
      2. Every laminar cluster C satisfies sum_{C' <= C} y_{C'} <= sum_{u in C} max(0, f_lo[u] - tau_hi).
      3. Unrooted subtraction: LB = (sum y_C) - max_{terminal k} (sum_{C ni k} y_C) <= OPT_PCST.
    """
    # 1. Discover connected components of H = {v : f_hi[v] >= tau_lo} containing >= 1 v with f_lo[v] > tau_hi
    v_comp = {}        # vertex -> cluster id (or -1 if unabsorbed non-H vertex)
    absorbed = set()   # vertices inside some cluster (H vertices + saturated W vertices)
    orig_c = {}        # vertex w -> tau_lo - f_hi[w]
    rem_c = {}         # vertex w -> remaining capacity
    used_c = {}        # vertex w -> explicit accumulated moat load (for feasibility assertion)

    c_par = []
    orig_D = []
    rem_D = []
    used_D = []
    max_leaf_y = []
    has_term = []
    c_boundary = []
    active_roots = []

    def find_c(x):
        r = x
        while c_par[r] != r:
            r = c_par[r]
        while c_par[x] != r:
            nxt = c_par[x]
            c_par[x] = r
            x = nxt
        return r

    def union_c(a, b):
        a, b = find_c(a), find_c(b)
        if a == b:
            return a
        if len(c_boundary[a]) < len(c_boundary[b]):
            a, b = b, a
        c_par[b] = a
        orig_D[a] += orig_D[b]
        rem_D[a] += rem_D[b]
        used_D[a] += used_D[b]
        if max_leaf_y[b] > max_leaf_y[a]:
            max_leaf_y[a] = max_leaf_y[b]
        has_term[a] = has_term[a] or has_term[b]
        c_boundary[a].extend(c_boundary[b])
        c_boundary[b].clear()
        return a

    for seed in pos_lo_nodes:
        if f_lo[seed] <= tau_hi or seed in v_comp:
            continue
        cid = len(c_par)
        c_par.append(cid)
        orig_D.append(0.0)
        rem_D.append(0.0)
        used_D.append(0.0)
        max_leaf_y.append(0.0)
        has_term.append(True)
        c_boundary.append([])

        q = [seed]
        v_comp[seed] = cid
        absorbed.add(seed)
        D = 0.0
        head = 0
        while head < len(q):
            u = q[head]
            head += 1
            if f_lo[u] > tau_hi:
                D += float(f_lo[u] - tau_hi)
            for nb in adj[u]:
                if f_hi[nb] >= tau_lo:
                    if nb not in absorbed:
                        v_comp[nb] = cid
                        absorbed.add(nb)
                        q.append(nb)
                else:
                    if nb not in v_comp:
                        v_comp[nb] = -1
                        cap = float(tau_lo - f_hi[nb])
                        orig_c[nb] = cap
                        rem_c[nb] = cap
                        used_c[nb] = 0.0
                    c_boundary[cid].append(nb)
        orig_D[cid] = D
        rem_D[cid] = D
        if D > 1e-12:
            active_roots.append(cid)

    if len(active_roots) <= 1:
        return 0.0

    y_total = 0.0
    unpaid_c = 0.0
    for _ in range(max_rounds):
        active_roots = sorted({find_c(r) for r in active_roots if rem_D[find_c(r)] > 1e-12})
        if len(active_roots) <= 1:
            break

        w_deg = {}
        delta = math.inf
        for r in active_roots:
            if rem_D[r] < delta:
                delta = rem_D[r]
            seen_w = set()
            new_b = []
            for w in c_boundary[r]:
                if w in absorbed or w in seen_w:
                    continue
                seen_w.add(w)
                new_b.append(w)
                w_deg[w] = w_deg.get(w, 0) + 1
            c_boundary[r] = new_b

        for w, deg in w_deg.items():
            step_w = rem_c[w] / deg
            if step_w < delta:
                delta = step_w

        if not (delta > 1e-15) or not math.isfinite(delta):
            break

        # Advance active moats by delta
        for r in active_roots:
            y_total += delta
            max_leaf_y[r] += delta
            used_D[r] += delta
            rem_D[r] -= delta
            if rem_D[r] < 1e-12:
                rem_D[r] = 0.0

        # Deduct from touched boundary W vertices & absorb saturated ones
        for w, deg in w_deg.items():
            load = delta * deg
            used_c[w] += load
            rem_c[w] -= load
            if rem_c[w] <= 1e-12 and w not in absorbed:
                if rem_c[w] > 0.0:
                    unpaid_c += rem_c[w]
                rem_c[w] = 0.0
                absorbed.add(w)
                merged = -1
                for nb in adj[w]:
                    c_nb = v_comp.get(nb, -1)
                    if c_nb != -1:
                        rnb = find_c(c_nb)
                        merged = rnb if merged == -1 else union_c(merged, rnb)
                if merged == -1:
                    continue
                v_comp[w] = merged

                # BFS-absorb any unvisited H-vertices reachable from w (c = 0)
                q = [w]
                head = 0
                while head < len(q):
                    u = q[head]
                    head += 1
                    for nb in adj[u]:
                        if nb in absorbed:
                            c_nb = v_comp.get(nb, -1)
                            if c_nb != -1:
                                merged = union_c(merged, c_nb)
                                v_comp[w] = merged
                            continue
                        if f_hi[nb] >= tau_lo:
                            v_comp[nb] = merged
                            absorbed.add(nb)
                            q.append(nb)
                        else:
                            if nb not in v_comp:
                                v_comp[nb] = -1
                                cap = float(tau_lo - f_hi[nb])
                                orig_c[nb] = cap
                                rem_c[nb] = cap
                                used_c[nb] = 0.0
                            c_boundary[merged].append(nb)
                if rem_D[merged] > 1e-12:
                    active_roots.append(merged)

    # EXPLICIT WEAK-DUALITY FEASIBILITY ASSERTIONS:
    for w, load in used_c.items():
        if load > orig_c[w] + 1e-8 * max(1.0, orig_c[w]):
            raise AssertionError(f"Vertex dual capacity violated at v={w}: {load} > {orig_c[w]}")
    for c in range(len(c_par)):
        if c_par[c] == c and used_D[c] > orig_D[c] + 1e-8 * max(1.0, orig_D[c]):
            raise AssertionError(f"Cluster dual prize violated at c={c}: {used_D[c]} > {orig_D[c]}")

    max_root_leaf_y = 0.0
    for c in range(len(c_par)):
        if c_par[c] == c and has_term[c] and max_leaf_y[c] > max_root_leaf_y:
            max_root_leaf_y = max_leaf_y[c]

    lb = y_total - max_root_leaf_y - unpaid_c
    if lb <= 0.0:
        return 0.0
    return lb * (1.0 - 1e-11)


def layer_cake_lb_py(adj, f_lo, f_hi, K=24):
    """
    Independent Layer-Cake Integral Lower Bound on min_{f in [f_lo, f_hi], q in C(G)} ||f - q||_2^2.
    """
    pos_lo_nodes = np.nonzero(f_lo > 1e-12)[0].tolist()
    if len(pos_lo_nodes) <= 1:
        return 0.0
    fmax = float(np.max(f_lo[pos_lo_nodes]))
    if fmax <= 1e-12:
        return 0.0

    # Convert to native Python lists once to avoid per-vertex NumPy scalar indexing overhead
    f_lo_l = f_lo.tolist()
    f_hi_l = f_hi.tolist()

    total = 0.0
    prev_tau = 0.0
    for j in range(1, K + 1):
        t = j / K
        cur_tau = fmax * (0.4 * t + 0.6 * t * t)
        width = cur_tau - prev_tau
        if width > 1e-15:
            lb_bin = gw_pcst_dual_lb_py(adj, f_lo_l, f_hi_l, pos_lo_nodes, prev_tau, cur_tau)
            total += width * lb_bin
        prev_tau = cur_tau
    return 2.0 * total


# Shared read-only globals inherited via fork() for zero-copy parallel leaf auditing
_W_STATE = {}


def _audit_seq_chunk(chunk_indices):
    st = _W_STATE
    X_sub = st["X"]
    row_norm_sq = st["row_norm_sq"]
    adj = st["adj"]
    lam = st["lam"]
    gub = st["gub"]
    K_lc = st["K_lc"]
    leaves = st["leaves"]
    s3_audit_set = st["s3_audit_set"]

    s2_fail = 0
    s3_fail = 0
    s2_checked = 0
    s3_audited = 0
    max_indep_ub = -1e30

    for i_lf in chunk_indices:
        lf = leaves[i_lf]
        lo = np.array(lf["lo"], dtype=np.float64)
        hi = np.array(lf["hi"], dtype=np.float64)
        m = 0.5 * (lo + hi)
        h = 0.5 * (hi - lo)
        m_norm = float(np.linalg.norm(m))
        h_norm = float(np.linalg.norm(h))
        u_c = m / m_norm
        if h_norm < m_norm:
            ratio = h_norm / m_norm
            cos_a = math.sqrt(max(0.0, 1.0 - ratio * ratio))
            rho = math.sqrt(max(0.0, 2.0 * (1.0 - cos_a)))
        else:
            rho = 2.0

        ub_ica_py, flo, fhi, glo, ghi = bound_unit_ball_py(X_sub, row_norm_sq, lam, u_c, rho)

        if not lf["s3"]:
            s2_checked += 1
            if ub_ica_py > gub + 1e-6 * max(1.0, gub):
                s2_fail += 1
            if ub_ica_py > max_indep_ub:
                max_indep_ub = ub_ica_py
        else:
            if lf["ub"] > gub + 1e-6 * max(1.0, gub) or lf["ub"] > ub_ica_py + 1e-6 * max(1.0, ub_ica_py):
                s2_fail += 1
            if i_lf in s3_audit_set:
                s3_audited += 1
                lb_f_py = layer_cake_lb_py(adj, flo, fhi, K=K_lc)
                lb_g_py = layer_cake_lb_py(adj, glo, ghi, K=K_lc)
                ub_tot_py = ub_ica_py - lb_f_py - lb_g_py
                if ub_tot_py > gub + 1e-6 * max(1.0, gub):
                    s3_fail += 1
                if ub_tot_py > max_indep_ub:
                    max_indep_ub = ub_tot_py

    return s2_fail, s3_fail, s2_checked, s3_audited, max_indep_ub


def _audit_joint_chunk(chunk_indices):
    st = _W_STATE
    X_white = st["X"]
    row_norm_sq = st["row_norm_sq"]
    adj = st["adj"]
    lam = st["lam"]
    gub = st["gub"]
    cap = st["cap"]
    d = st["d"]
    M = st["M"]
    pairs = st["pairs"]
    K_lc = st["K_lc"]
    leaves = st["leaves"]
    s3_audit_set = st["s3_audit_set"]

    s2_fail = 0
    s3_fail = 0
    s2_only = 0
    s3_audited = 0
    max_indep_ub = -1e30

    for i_lf in chunk_indices:
        lf = leaves[i_lf]
        lo = lf["lo"]
        hi = lf["hi"]
        mid = [0.5 * (lo[m] + hi[m]) for m in range(M)]
        tshd = [2.0 if 0.5 * (hi[m] - lo[m]) >= math.pi else 2.0 * math.sin(0.25 * (hi[m] - lo[m])) for m in range(M)]

        need_s3 = (i_lf in s3_audit_set)
        chain_cap2 = cap
        sum_ica_ub = 0.0
        col_balls = []
        for k in range(d):
            v = np.zeros(d, dtype=np.float64)
            v[k] = 1.0
            rho = 0.0
            for m in range(M - 1, -1, -1):
                p, q = pairs[m]
                vp, vq = v[p], v[q]
                pn = math.hypot(vp, vq)
                if pn > 0.0:
                    rho += tshd[m] * pn
                    c, s = math.cos(mid[m]), math.sin(mid[m])
                    v[p] = c * vp - s * vq
                    v[q] = s * vp + c * vq
            nrm = float(np.linalg.norm(v))
            drift = abs(nrm - 1.0)
            v /= nrm
            rho = min(2.0, rho + drift + 1e-12)
            raw_ub2 = cap
            flo = fhi = glo = ghi = None
            if rho < 1.5:
                ub_k, flo, fhi, glo, ghi = bound_unit_ball_py(X_white, row_norm_sq, lam, v, rho)
                raw_ub2 = ub_k
            chain_cap2 = min(chain_cap2, raw_ub2)
            sum_ica_ub += chain_cap2
            if need_s3:
                col_balls.append((rho, raw_ub2, flo, fhi, glo, ghi))

        if not lf["s3"]:
            s2_only += 1
            if sum_ica_ub > gub + 1e-6 * max(1.0, gub):
                s2_fail += 1
            if sum_ica_ub > max_indep_ub:
                max_indep_ub = sum_ica_ub
        else:
            if lf["ub"] > gub + 1e-6 * max(1.0, gub) or lf["ub"] > sum_ica_ub + 1e-6 * max(1.0, sum_ica_ub):
                s2_fail += 1
            if need_s3:
                s3_audited += 1
                chain_cap3 = cap
                sum_tot_ub = 0.0
                early_ub = None
                for k in range(d):
                    rho, raw_ub2, flo, fhi, glo, ghi = col_balls[k]
                    raw_ub3 = cap
                    if rho < 1.5 and flo is not None:
                        lb_f = layer_cake_lb_py(adj, flo, fhi, K=K_lc)
                        lb_g = layer_cake_lb_py(adj, glo, ghi, K=K_lc)
                        raw_ub3 = raw_ub2 - lb_f - lb_g
                    chain_cap3 = min(chain_cap3, raw_ub3)
                    sum_tot_ub += chain_cap3
                    rem_bound = sum_tot_ub + (d - 1 - k) * chain_cap3
                    if rem_bound <= gub + 1e-7 * max(1.0, gub):
                        early_ub = rem_bound
                        break
                final_ub_py = early_ub if early_ub is not None else sum_tot_ub
                if final_ub_py > gub + 1e-6 * max(1.0, gub):
                    s3_fail += 1
                if final_ub_py > max_indep_ub:
                    max_indep_ub = final_ub_py

    return s2_fail, s3_fail, s2_only, s3_audited, max_indep_ub


def run_parallel_audit(worker_fn, num_items, jobs):
    if num_items == 0:
        return 0, 0, 0, 0, -1e30
    if jobs <= 1 or num_items < 64:
        return worker_fn(list(range(num_items)))
    n_chunks = min(num_items, jobs * 4)
    chunks = [list(range(i, num_items, n_chunks)) for i in range(n_chunks)]
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=jobs) as pool:
        results = pool.map(worker_fn, chunks)
    s2_f = sum(r[0] for r in results)
    s3_f = sum(r[1] for r in results)
    s2_c = sum(r[2] for r in results)
    s3_c = sum(r[3] for r in results)
    max_ub = max(r[4] for r in results)
    return s2_f, s3_f, s2_c, s3_c, max_ub


def main():
    ap = argparse.ArgumentParser(description="Independent Global Optimality Certificate Verifier")
    ap.add_argument("cert_json", help="Path to *_seq_cert.json or *_joint_cert.json")
    ap.add_argument("mtx", help="Path to raw .mtx file")
    ap.add_argument("graph", help="Path to .graph file")
    ap.add_argument("--seq-cert", default=None, help="Optional seq cert to cross-check joint single_comp_cap")
    ap.add_argument("--max-step3", type=int, default=0, help="Max Step-3 leaves to audit in Python (0 = ALL)")
    ap.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 16), help="Parallel worker processes")
    args = ap.parse_args()

    t0 = time.time()
    cert = json.load(open(args.cert_json))
    names, name_to_idx, X_raw = load_mtx(args.mtx)
    adj = load_graph(args.graph, name_to_idx)
    lam = float(cert["lambda"])
    K_lc = int(cert.get("layer_cake_K", 24))
    mode = cert["mode"]

    print(f"=== INDEPENDENT CERTIFICATE AUDIT: {args.cert_json} ({mode}) ===")
    ok_w, X_white, mean_err, cov_err, proj_err = verify_whitening(X_raw, cert["recovery_W"])
    print(f"  [Check 1] Whitening & PCA Subspace: mean={mean_err:.2e}, cov={cov_err:.2e}, "
          f"eigenspace={proj_err:.2e} -> {'PASS' if ok_w else 'FAIL'}")
    if not ok_w:
        sys.exit(1)

    all_ok = True

    if mode == "sequential_certificate":
        prev_us = []
        for comp in cert["components"]:
            idx = comp["index"]
            d_sub = comp["sub_dim"]
            glb = float(comp["glb"])
            gub = float(comp["gub"])
            L = np.array(comp["lift_matrix"], dtype=np.float64)
            u_w = np.array(comp["u_white"], dtype=np.float64)

            ortho_L = float(np.max(np.abs(L.T @ L - np.eye(d_sub))))
            prev_orth = max((float(np.max(np.abs(L.T @ pu))) for pu in prev_us), default=0.0)
            ok_sub = (ortho_L < 1e-10) and (prev_orth < 1e-10)
            prev_us.append(u_w)

            X_sub = X_white @ L
            row_norm_sq = np.sum(X_sub * X_sub, axis=1)
            leaves = comp["leaves"]

            if d_sub == 1:
                ok_tile = (len(leaves) == 1)
                tile_msg = "1D exact point"
                ub_ica_1d, flo, fhi, glo, ghi = bound_unit_ball_py(X_sub, row_norm_sq, lam, np.array([1.0]), 0.0)
                lb_f_1d = layer_cake_lb_py(adj, flo, fhi, K=K_lc * 2)
                lb_g_1d = layer_cake_lb_py(adj, glo, ghi, K=K_lc * 2)
                ub_tot_1d = ub_ica_1d - lb_f_1d - lb_g_1d
                ok_bounds = (ub_tot_1d <= gub + 1e-3 * max(1.0, gub)) and (gub >= glb - 1e-6)
                bound_msg = (f"1D independent Step-2+Step-3: ub_ica={ub_ica_1d:.2f}, "
                             f"lb_graph={lb_f_1d + lb_g_1d:.2f}, ub_py={ub_tot_1d:.2f} <= gub={gub:.2f}")
            else:
                ok_tile = True
                tile_msgs = []
                for f in range(d_sub):
                    f_leaves = [lf for lf in leaves if lf["f"] == f]
                    if not f_leaves:
                        ok_tile = False
                        tile_msgs.append(f"face {f} MISSING")
                        continue
                    dims = [j for j in range(d_sub) if j != f]
                    for lf in f_leaves:
                        if abs(lf["lo"][f] - 1.0) > 1e-12 or abs(lf["hi"][f] - 1.0) > 1e-12:
                            ok_tile = False
                            tile_msgs.append(f"face {f} coord not pinned to 1")
                            break
                    lo_arr = np.array([[lf["lo"][j] for j in dims] for lf in f_leaves], dtype=np.float64)
                    hi_arr = np.array([[lf["hi"][j] for j in dims] for lf in f_leaves], dtype=np.float64)
                    dom_lo = -np.ones(d_sub - 1, dtype=np.float64)
                    dom_hi = np.ones(d_sub - 1, dtype=np.float64)
                    ok_f, msg_f = verify_exact_tiling(lo_arr, hi_arr, dom_lo, dom_hi)
                    if not ok_f:
                        ok_tile = False
                        tile_msgs.append(f"face {f}: {msg_f}")
                tile_msg = (f"ALL {d_sub} faces EXACTLY tiled ({len(leaves)} total leaves, 0 holes, 0 overlaps)"
                            if ok_tile else "; ".join(tile_msgs))

                s3_indices = [i for i, lf in enumerate(leaves) if lf["s3"]]
                if args.max_step3 > 0 and len(s3_indices) > args.max_step3:
                    rng = random.Random(42)
                    s3_audit_set = set(rng.sample(s3_indices, args.max_step3))
                else:
                    s3_audit_set = set(s3_indices)

                _W_STATE.clear()
                _W_STATE.update(
                    X=X_sub, row_norm_sq=row_norm_sq, adj=adj, lam=lam,
                    gub=gub, K_lc=K_lc, leaves=leaves, s3_audit_set=s3_audit_set
                )
                s2_fail, s3_fail, s2_checked, s3_audited, max_indep_ub = run_parallel_audit(
                    _audit_seq_chunk, len(leaves), args.jobs
                )

                ok_bounds = (s2_fail == 0) and (s3_fail == 0) and (gub >= glb - 1e-6)
                bound_msg = (f"Step-2 100% ({s2_checked} leaves, fails={s2_fail}) + "
                             f"Step-3 {s3_audited}/{len(s3_indices)} GW-dual audited (fails={s3_fail}), "
                             f"max_indep_ub={max_indep_ub:.2f} <= gub={gub:.2f}")

            comp_ok = ok_sub and ok_tile and ok_bounds
            all_ok = all_ok and comp_ok
            gap_pct = 100.0 * (gub - glb) / glb if glb > 0 else 0.0
            print(f"  Comp {idx+1} (d_sub={d_sub}, gap={gap_pct:.3f}%):")
            print(f"    Subspace orthonormality: L^TL-I={ortho_L:.1e}, prev_orth={prev_orth:.1e} -> {'PASS' if ok_sub else 'FAIL'}")
            print(f"    Space Tiling Proof:      {tile_msg} -> {'PASS' if ok_tile else 'FAIL'}")
            print(f"    Independent Bound Audit: {bound_msg} -> {'PASS' if ok_bounds else 'FAIL'}")

    elif mode == "joint_certificate":
        d = int(cert["d_pca"])
        M = d * (d - 1) // 2
        pairs = [(i, j) for i in range(d - 1) for j in range(i + 1, d)]
        glb = float(cert["glb"])
        gub = float(cert["gub"])
        cap = float(cert["single_comp_cap"])
        if cap < 0:
            cap = math.inf
        leaves = cert["leaves"]

        lo_arr = np.array([lf["lo"] for lf in leaves], dtype=np.float64)
        hi_arr = np.array([lf["hi"] for lf in leaves], dtype=np.float64)
        dom_lo = np.full(M, -0.5 * math.pi, dtype=np.float64)
        dom_hi = np.full(M, 0.5 * math.pi, dtype=np.float64)
        ok_tile, tile_msg = verify_exact_tiling(lo_arr, hi_arr, dom_lo, dom_hi)
        print(f"  [Check 2] SO({d}) Domain [-pi/2, pi/2]^{M} Tiling: {tile_msg} -> {'PASS' if ok_tile else 'FAIL'}")

        row_norm_sq = np.sum(X_white * X_white, axis=1)
        s3_indices = [i for i, lf in enumerate(leaves) if lf["s3"]]
        if args.max_step3 > 0 and len(s3_indices) > args.max_step3:
            rng = random.Random(42)
            s3_audit_set = set(rng.sample(s3_indices, args.max_step3))
        else:
            s3_audit_set = set(s3_indices)

        _W_STATE.clear()
        _W_STATE.update(
            X=X_white, row_norm_sq=row_norm_sq, adj=adj, lam=lam, gub=gub, cap=cap,
            d=d, M=M, pairs=pairs, K_lc=K_lc, leaves=leaves, s3_audit_set=s3_audit_set
        )
        s2_fail, s3_fail, s2_only, s3_audited, max_indep_ub = run_parallel_audit(
            _audit_joint_chunk, len(leaves), args.jobs
        )

        ok_bounds = (s2_fail == 0) and (s3_fail == 0) and (gub >= glb - 1e-6)
        print(f"  [Check 3] Independent Leaf Bound Audit: Step-2 100% ({s2_only} leaves, fails={s2_fail}) + "
              f"Step-3 {s3_audited}/{len(s3_indices)} GW-dual audited (fails={s3_fail}), "
              f"max_indep_ub={max_indep_ub:.2f} <= gub={gub:.2f} -> {'PASS' if ok_bounds else 'FAIL'}")

        if args.seq_cert:
            sc = json.load(open(args.seq_cert))
            seq_c1_gub = float(sc["components"][0]["gub"])
            ok_cap = (cap >= seq_c1_gub - 1e-6)
            print(f"  [Check 4] Single-Comp Cap Cross-Check: joint_cap={cap:.2f} >= seq_comp1_gub={seq_c1_gub:.2f} "
                  f"-> {'PASS' if ok_cap else 'FAIL'}")
            all_ok = all_ok and ok_cap

        all_ok = all_ok and ok_tile and ok_bounds
    else:
        print(f"Unknown certificate mode: {mode}")
        sys.exit(1)

    dt = time.time() - t0
    print(f"  => CERTIFICATE VERDICT ({dt:.2f}s): {'100% VERIFIED PASS' if all_ok else 'FAILED'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
