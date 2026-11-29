#pragma once

#include "graph_bound.hpp"
#include "linalg.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <queue>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ica {

struct DirectionEval {
    std::vector<double> u_unit; // unit direction in current R^d
    std::vector<double> a;      // scaled direction with ||Xa||_1 = n
    double ica_term = 0.0;
    double err_f = 0.0;
    double err_g = 0.0;
    double obj = -1e30;
    std::vector<double> f, g, q, t;
};

// Evaluate exact feasible objective for unit direction u in R^d
inline DirectionEval evaluate_feasible_direction(
    const Matrix& X,
    const Graph& graph,
    double lambda,
    const std::vector<double>& dir_raw
) {
    int n = X.rows;
    int d = X.cols;
    DirectionEval ev;
    double nrm = vec_norm2(dir_raw);
    ev.u_unit.resize(d);
    for (int j = 0; j < d; ++j) ev.u_unit[j] = dir_raw[j] / nrm;

    std::vector<double> r = matvec(X, ev.u_unit);
    double l1 = 0.0;
    for (double x : r) l1 += std::abs(x);
    if (l1 < 1e-12) return ev;

    double scale = static_cast<double>(n) / l1;
    ev.a.resize(d);
    for (int j = 0; j < d; ++j) ev.a[j] = ev.u_unit[j] * scale;

    ev.f.assign(n, 0.0);
    ev.g.assign(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double p = r[i] * scale;
        if (p > 0.0) ev.f[i] = p;
        else ev.g[i] = -p;
    }

    auto rf = compute_feasible_q(graph, ev.f);
    auto rg = compute_feasible_q(graph, ev.g);
    ev.q = std::move(rf.q);
    ev.t = std::move(rg.q);
    ev.err_f = rf.error;
    ev.err_g = rg.error;
    ev.ica_term = lambda * scale * scale;
    ev.obj = ev.ica_term - ev.err_f - ev.err_g;
    return ev;
}

inline double evaluate_pure_ica(const Matrix& X, double lambda, const std::vector<double>& u_unit) {
    int n = X.rows;
    int d = X.cols;
    double l1 = 0.0;
    for (int i = 0; i < n; ++i) {
        const double* rp = X.row_ptr(i);
        double dot = 0.0;
        for (int j = 0; j < d; ++j) dot += rp[j] * u_unit[j];
        l1 += std::abs(dot);
    }
    if (l1 < 1e-12) return 0.0;
    double s = static_cast<double>(n) / l1;
    return lambda * s * s;
}

// Fast multi-start heuristic (Proposal A) to obtain a strong initial feasible incumbent LB*
inline DirectionEval find_initial_incumbent(
    const Matrix& X,
    const Graph& graph,
    double lambda,
    int num_random_dirs = 3000,
    uint64_t seed = 42
) {
    int d = X.cols;
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> ndist(0.0, 1.0);

    std::vector<std::vector<double>> cands;
    cands.reserve(num_random_dirs + d + 20);
    for (int j = 0; j < d; ++j) {
        std::vector<double> e(d, 0.0);
        e[j] = 1.0;
        cands.push_back(std::move(e));
    }
    for (int k = 0; k < num_random_dirs; ++k) {
        std::vector<double> v(d);
        for (int j = 0; j < d; ++j) v[j] = ndist(rng);
        double nrm = vec_norm2(v);
        if (nrm > 1e-12) {
            for (double& x : v) x /= nrm;
            cands.push_back(std::move(v));
        }
    }

    // Score all candidates by pure ICA in parallel
    std::vector<std::pair<double, int>> scored(cands.size());
    #pragma omp parallel for schedule(static)
    for (int k = 0; k < static_cast<int>(cands.size()); ++k) {
        scored[k] = {evaluate_pure_ica(X, lambda, cands[k]), k};
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    // Evaluate top 32 distinct directions with exact graph PAV
    std::vector<DirectionEval> top_evals;
    std::vector<int> picked;
    for (const auto& [sc, idx] : scored) {
        if (picked.size() >= 32) break;
        bool dup = false;
        for (int p : picked) {
            if (std::abs(vec_dot(cands[idx], cands[p])) > 0.995) { dup = true; break; }
        }
        if (!dup) picked.push_back(idx);
    }

    top_evals.resize(picked.size());
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < static_cast<int>(picked.size()); ++i) {
        top_evals[i] = evaluate_feasible_direction(X, graph, lambda, cands[picked[i]]);
    }
    std::sort(top_evals.begin(), top_evals.end(), [](const auto& a, const auto& b) { return a.obj > b.obj; });

    // Local spherical pattern search refinement on top 6 candidates
    int refine_cnt = std::min(6, static_cast<int>(top_evals.size()));
    #pragma omp parallel for schedule(dynamic)
    for (int r = 0; r < refine_cnt; ++r) {
        DirectionEval best = top_evals[r];
        double step = 0.15;
        while (step > 1e-4) {
            bool improved = false;
            for (int j = 0; j < d; ++j) {
                for (double sgn : {-1.0, 1.0}) {
                    std::vector<double> trial = best.u_unit;
                    trial[j] += sgn * step;
                    double nrm = vec_norm2(trial);
                    if (nrm < 1e-12) continue;
                    for (double& x : trial) x /= nrm;
                    auto ev = evaluate_feasible_direction(X, graph, lambda, trial);
                    if (ev.obj > best.obj + 1e-9) {
                        best = std::move(ev);
                        improved = true;
                    }
                }
            }
            if (!improved) step *= 0.5;
        }
        top_evals[r] = std::move(best);
    }

    DirectionEval global_best = top_evals[0];
    for (int i = 1; i < refine_cnt; ++i) {
        if (top_evals[i].obj > global_best.obj) global_best = top_evals[i];
    }
    return global_best;
}

// ============================================================================
// Exact Interval Bounding on a Box B in a Hypercube Face (u_face = 1, u_j in [lo_j, hi_j])
// ============================================================================
struct Box1D {
    int face = 0;
    std::vector<double> lo;
    std::vector<double> hi;
    double ub = std::numeric_limits<double>::infinity();
    double ub_ica = std::numeric_limits<double>::infinity();
    double lb_err_f = 0.0;
    double lb_err_g = 0.0;
    bool used_step3 = false;

    bool operator<(const Box1D& o) const { return ub < o.ub; } // max-heap by UB

    double max_width() const {
        double w = 0.0;
        for (size_t j = 0; j < lo.size(); ++j) {
            if (static_cast<int>(j) != face) w = std::max(w, hi[j] - lo[j]);
        }
        return w;
    }

    int widest_dim() const {
        int best_j = -1;
        double best_w = -1.0;
        for (size_t j = 0; j < lo.size(); ++j) {
            if (static_cast<int>(j) == face) continue;
            double w = hi[j] - lo[j];
            if (w > best_w) { best_w = w; best_j = static_cast<int>(j); }
        }
        return best_j;
    }
};

struct BoxEvalResult {
    double ub_ica = std::numeric_limits<double>::infinity();
    double ub_total = std::numeric_limits<double>::infinity();
    double lb_err_f = 0.0;
    double lb_err_g = 0.0;
    double center_ica = 0.0;
    bool pruned_by_step2 = false;
    bool used_step3 = false;
};

// Exact rigorous upper bound on max_{u in S^{d-1}, ||u - u_c||_2 <= rho} F(u)
// Uses the exact unit-sphere decomposition: for any unit vector u with ||u - u_c||_2 = r <= rho,
//   v . u = v_par * (1 - r^2/2) + v_perp . u_perp,  ||u_perp||_2 <= min(r, 1),
// giving O(rho^2) second-order convergence near optima and ZERO norm-inflation or wrapping slack!
inline BoxEvalResult bound_unit_ball(
    const Matrix& X,
    const std::vector<double>& row_norm_sq,
    const Graph& graph,
    double lambda,
    const std::vector<double>& u_c, // exact unit center vector
    double rho,                     // guaranteed Euclidean radius bound on S^{d-1}
    double prune_threshold,
    double step3_trigger_ratio,     // run Step 3 only if ub_ica <= prune_threshold * ratio (or <= 0 to force)
    GraphBoundWorkspace& ws,
    int layer_cake_K,
    std::vector<double>& buf_rlo,
    std::vector<double>& buf_rhi,
    std::vector<double>& buf_flo,
    std::vector<double>& buf_fhi,
    std::vector<double>& buf_glo,
    std::vector<double>& buf_ghi
) {
    const int n = X.rows;
    const int d = X.cols;

    BoxEvalResult res;
    if (rho >= 2.0) {
        res.ub_ica = std::numeric_limits<double>::infinity();
        res.ub_total = std::numeric_limits<double>::infinity();
        return res;
    }

    // Outward-padded sphere-ball parameters
    const double rho_safe = std::min(2.0, rho * (1.0 + 1e-12) + 1e-12);
    const double half_r2 = std::min(2.0, 0.5 * rho_safe * rho_safe);
    const double perp_r = std::min(1.0, rho_safe);

    double c_vec[16];
    for (int j = 0; j < d; ++j) c_vec[j] = 0.0;

    double center_l1 = 0.0;
    double l1_hi_ambig = 0.0;
    for (int i = 0; i < n; ++i) {
        const double* rp = X.row_ptr(i);
        double x_par = 0.0;
        for (int j = 0; j < d; ++j) x_par += rp[j] * u_c[j];
        center_l1 += std::abs(x_par);

        double perp_sq = row_norm_sq[i] - x_par * x_par;
        double x_perp = (perp_sq > 0.0) ? std::sqrt(perp_sq) : 0.0;

        double pad = 1e-12 * (std::abs(x_par) + x_perp + 1.0);
        double rlo = x_par - std::max(0.0, x_par) * half_r2 - x_perp * perp_r - pad;
        double rhi = x_par - std::min(0.0, x_par) * half_r2 + x_perp * perp_r + pad;
        buf_rlo[i] = rlo;
        buf_rhi[i] = rhi;

        if (rlo >= 0.0) {
            for (int j = 0; j < d; ++j) c_vec[j] += rp[j];
        } else if (rhi <= 0.0) {
            for (int j = 0; j < d; ++j) c_vec[j] -= rp[j];
        } else {
            l1_hi_ambig += std::max(std::abs(rlo), std::abs(rhi));
        }
    }

    if (center_l1 > 1e-12) {
        double cs = static_cast<double>(n) / center_l1;
        res.center_ica = lambda * cs * cs;
    }

    // Exact lower & upper bounds on c_vec . u over {u in S^{d-1} : ||u - u_c||_2 <= rho_safe}
    double c_par = 0.0;
    double c_norm_sq = 0.0;
    for (int j = 0; j < d; ++j) {
        c_par += c_vec[j] * u_c[j];
        c_norm_sq += c_vec[j] * c_vec[j];
    }
    double c_perp_sq = c_norm_sq - c_par * c_par;
    double c_perp = (c_perp_sq > 0.0) ? std::sqrt(c_perp_sq) : 0.0;

    double c_pad = 1e-12 * (std::abs(c_par) + c_perp + 1.0);
    double l1_lo = c_par - std::max(0.0, c_par) * half_r2 - c_perp * perp_r - c_pad;
    double l1_hi = c_par - std::min(0.0, c_par) * half_r2 + c_perp * perp_r + l1_hi_ambig + c_pad;

    if (l1_lo <= 1e-9) {
        res.ub_ica = std::numeric_limits<double>::infinity();
        res.ub_total = std::numeric_limits<double>::infinity();
        return res;
    }

    double s_hi = (static_cast<double>(n) / l1_lo) * (1.0 + 1e-12);
    double s_lo = (l1_hi > 1e-12) ? (static_cast<double>(n) / l1_hi) * (1.0 - 1e-12) : 0.0;
    // Exact unit norm on S^{d-1}: ||a||_2 = s * ||u||_2 = s!
    res.ub_ica = lambda * s_hi * s_hi;

    // Step 2 pruning: pure ICA upper bound alone already below threshold!
    if (res.ub_ica <= prune_threshold) {
        res.ub_total = res.ub_ica;
        res.pruned_by_step2 = true;
        return res;
    }

    // Lazy Step 3: if pure ICA UB is still far above threshold, skip graph dual (sound since lb_err >= 0)
    if (step3_trigger_ratio > 0.0 && res.ub_ica > prune_threshold * step3_trigger_ratio) {
        res.ub_total = res.ub_ica;
        return res;
    }

    // Step 3: Rigorous Layer-Cake Multi-Hop GW NW-PCST Lower Bound on graph error
    for (int i = 0; i < n; ++i) {
        buf_flo[i] = (buf_rlo[i] > 0.0) ? (s_lo * buf_rlo[i]) : 0.0;
        buf_fhi[i] = (buf_rhi[i] > 0.0) ? (s_hi * buf_rhi[i]) : 0.0;
        buf_glo[i] = (buf_rhi[i] < 0.0) ? (s_lo * (-buf_rhi[i])) : 0.0;
        buf_ghi[i] = (buf_rlo[i] < 0.0) ? (s_hi * (-buf_rlo[i])) : 0.0;
    }

    res.lb_err_f = ws.compute_graph_error_lb(graph, buf_flo, buf_fhi, layer_cake_K);
    res.lb_err_g = ws.compute_graph_error_lb(graph, buf_glo, buf_ghi, layer_cake_K);
    res.ub_total = res.ub_ica - res.lb_err_f - res.lb_err_g;
    res.used_step3 = true;
    return res;
}

// Convert hypercube-face box [lo, hi] to enclosing spherical cap (u_c, rho) and bound it
inline BoxEvalResult bound_direction_box(
    const Matrix& X,
    const std::vector<double>& row_norm_sq,
    const Graph& graph,
    double lambda,
    const std::vector<double>& lo,
    const std::vector<double>& hi,
    double prune_threshold,
    GraphBoundWorkspace& ws,
    int layer_cake_K,
    std::vector<double>& buf_rlo,
    std::vector<double>& buf_rhi,
    std::vector<double>& buf_flo,
    std::vector<double>& buf_fhi,
    std::vector<double>& buf_glo,
    std::vector<double>& buf_ghi
) {
    const int d = X.cols;
    std::vector<double> u_c(d);
    double m_norm_sq = 0.0;
    double h_norm_sq = 0.0;
    for (int j = 0; j < d; ++j) {
        double mj = 0.5 * (lo[j] + hi[j]);
        double hj = 0.5 * (hi[j] - lo[j]);
        u_c[j] = mj;
        m_norm_sq += mj * mj;
        h_norm_sq += hj * hj;
    }
    double m_norm = std::sqrt(m_norm_sq);
    double h_norm = std::sqrt(h_norm_sq);
    for (int j = 0; j < d; ++j) u_c[j] /= m_norm;

    // Exact cone half-angle sin(alpha_max) = ||h||_2 / ||m||_2 => chord rho = sqrt(2*(1 - cos(alpha_max)))
    double rho = 2.0;
    if (h_norm < m_norm) {
        double ratio = h_norm / m_norm;
        double cos_a = std::sqrt(std::max(0.0, 1.0 - ratio * ratio));
        rho = std::sqrt(std::max(0.0, 2.0 * (1.0 - cos_a)));
    }
    // Run Step 3 lazily when pure ICA UB is within 15% of prune threshold (or box is tiny)
    double trigger = (rho < 0.03) ? -1.0 : 1.15;
    return bound_unit_ball(
        X, row_norm_sq, graph, lambda, u_c, rho, prune_threshold, trigger, ws, layer_cake_K,
        buf_rlo, buf_rhi, buf_flo, buf_fhi, buf_glo, buf_ghi
    );
}

struct ComponentResult {
    int comp_idx = 0;
    int sub_dim = 0;
    DirectionEval best;
    std::vector<double> u_white; // unit direction lifted back to d_pca whitened space
    std::vector<double> a_white; // scaled direction in d_pca whitened space (||X_white * a_white||_1 = n)
    std::vector<double> a_orig;  // restored direction in original d_orig standardized space
    Matrix lift_matrix;          // d_pca x sub_dim orthonormal basis of current subspace
    std::vector<Box1D> cert_leaves; // exact disjoint leaf partition covering all sub_dim faces of S^{sub_dim-1}
    double glb = 0.0;
    double gub = 0.0;
    double rel_gap_pct = 0.0;
    uint64_t boxes_evaluated = 0;
    uint64_t boxes_pruned_step2 = 0;
    uint64_t boxes_pruned_step3 = 0;
    double elapsed_sec = 0.0;
    std::string status;
};

struct SolverConfig {
    double target_rel_gap = 0.02;  // 2% certified global optimality gap target
    double min_box_width = 1e-4;   // stop subdividing below this box width
    double time_limit_sec = 60.0;  // per-component (or joint) wall-clock cap
    uint64_t max_boxes = 20000000;
    int layer_cake_K = 24;
    int batch_size = 512;
    bool verbose = true;
};

// Solve a single component in R^d to provable global optimality via parallel Spatial B&B on S^{d-1}
inline ComponentResult solve_single_component_sbb(
    const Matrix& X,
    const Graph& graph,
    double lambda,
    const SolverConfig& cfg
) {
    auto t_start = std::chrono::steady_clock::now();
    int n = X.rows;
    int d = X.cols;

    ComponentResult res;
    res.sub_dim = d;

    if (d == 1) {
        std::vector<double> u1 = {1.0};
        res.best = evaluate_feasible_direction(X, graph, lambda, u1);
        res.glb = res.best.obj;
        GraphBoundWorkspace ws(n);
        double lb_f = ws.compute_graph_error_lb(graph, res.best.f, res.best.f, cfg.layer_cake_K * 2);
        double lb_g = ws.compute_graph_error_lb(graph, res.best.g, res.best.g, cfg.layer_cake_K * 2);
        res.gub = res.best.ica_term - lb_f - lb_g;
        if (res.gub < res.glb) res.gub = res.glb;
        Box1D leaf;
        leaf.face = 0;
        leaf.lo = {1.0};
        leaf.hi = {1.0};
        leaf.ub_ica = res.best.ica_term;
        leaf.lb_err_f = lb_f;
        leaf.lb_err_g = lb_g;
        leaf.ub = res.gub;
        leaf.used_step3 = true;
        res.cert_leaves.push_back(std::move(leaf));
        res.rel_gap_pct = (res.glb > 0.0) ? 100.0 * (res.gub - res.glb) / res.glb : 0.0;
        res.boxes_evaluated = 1;
        res.status = "EXACT_1D";
        auto t_end = std::chrono::steady_clock::now();
        res.elapsed_sec = std::chrono::duration<double>(t_end - t_start).count();
        return res;
    }

    // Phase 0: Fast initial feasible incumbent
    DirectionEval best = find_initial_incumbent(X, graph, lambda);
    double glb = best.obj;

    // Initialize d hypercube faces covering the hemisphere of S^{d-1}
    std::vector<Box1D> init_boxes;
    int init_splits = (d <= 3) ? 4 : ((d == 4) ? 3 : 2);
    for (int f = 0; f < d; ++f) {
        Box1D root;
        root.face = f;
        root.lo.assign(d, -1.0);
        root.hi.assign(d, 1.0);
        root.lo[f] = 1.0;
        root.hi[f] = 1.0;

        std::vector<Box1D> cur = {root};
        for (int dim = 0; dim < d; ++dim) {
            if (dim == f) continue;
            std::vector<Box1D> nxt;
            nxt.reserve(cur.size() * init_splits);
            double step = 2.0 / init_splits;
            for (const auto& b : cur) {
                for (int s = 0; s < init_splits; ++s) {
                    Box1D nb = b;
                    nb.lo[dim] = -1.0 + s * step;
                    nb.hi[dim] = -1.0 + (s + 1) * step;
                    nxt.push_back(std::move(nb));
                }
            }
            cur.swap(nxt);
        }
        init_boxes.insert(init_boxes.end(), cur.begin(), cur.end());
    }

    std::priority_queue<Box1D> pq;
    std::vector<Box1D> cert_leaves;
    double max_pruned_ub = glb;
    uint64_t total_eval = 0;
    uint64_t pruned_s2 = 0;
    uint64_t pruned_s3 = 0;

    // Thread-local workspaces
    int max_threads = 1;
    #ifdef _OPENMP
    max_threads = omp_get_max_threads();
    #endif
    std::vector<GraphBoundWorkspace> workspaces(max_threads);
    std::vector<std::vector<double>> b_rlo(max_threads, std::vector<double>(n));
    std::vector<std::vector<double>> b_rhi(max_threads, std::vector<double>(n));
    std::vector<std::vector<double>> b_flo(max_threads, std::vector<double>(n));
    std::vector<std::vector<double>> b_fhi(max_threads, std::vector<double>(n));
    std::vector<std::vector<double>> b_glo(max_threads, std::vector<double>(n));
    std::vector<std::vector<double>> b_ghi(max_threads, std::vector<double>(n));
    for (int t = 0; t < max_threads; ++t) workspaces[t].init(n);

    // Precompute squared row norms of X for exact unit-sphere ball bounds
    std::vector<double> row_norm_sq(n, 0.0);
    for (int i = 0; i < n; ++i) {
        const double* rp = X.row_ptr(i);
        double s = 0.0;
        for (int j = 0; j < d; ++j) s += rp[j] * rp[j];
        row_norm_sq[i] = s;
    }

    // Evaluate initial grid in parallel
    std::vector<BoxEvalResult> init_evals(init_boxes.size());
    double init_thresh = glb * (1.0 + cfg.target_rel_gap);
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < static_cast<int>(init_boxes.size()); ++i) {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        init_evals[i] = bound_direction_box(
            X, row_norm_sq, graph, lambda, init_boxes[i].lo, init_boxes[i].hi,
            init_thresh, workspaces[tid], cfg.layer_cake_K,
            b_rlo[tid], b_rhi[tid], b_flo[tid], b_fhi[tid], b_glo[tid], b_ghi[tid]
        );
    }
    total_eval += init_boxes.size();
    for (size_t i = 0; i < init_boxes.size(); ++i) {
        init_boxes[i].ub = init_evals[i].ub_total;
        init_boxes[i].ub_ica = init_evals[i].ub_ica;
        init_boxes[i].lb_err_f = init_evals[i].lb_err_f;
        init_boxes[i].lb_err_g = init_evals[i].lb_err_g;
        init_boxes[i].used_step3 = init_evals[i].used_step3;
        if (init_evals[i].ub_total <= init_thresh) {
            if (init_evals[i].ub_total > max_pruned_ub) max_pruned_ub = init_evals[i].ub_total;
            if (init_evals[i].pruned_by_step2) ++pruned_s2;
            else ++pruned_s3;
            cert_leaves.push_back(std::move(init_boxes[i]));
        } else {
            pq.push(std::move(init_boxes[i]));
        }
    }

    std::string status = "CERTIFIED_OPTIMAL";
    double max_terminal_ub = glb;

    // Main Batch-Parallel Best-First Spatial Branch-and-Bound Loop
    while (!pq.empty()) {
        double cur_gub = std::max({pq.top().ub, max_pruned_ub, max_terminal_ub, glb});
        double cur_gap = (glb > 0.0) ? (cur_gub - glb) / glb : 1.0;
        if (cur_gap <= cfg.target_rel_gap) {
            status = "CERTIFIED_OPTIMAL";
            break;
        }
        auto now = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - t_start).count();
        if (elapsed >= cfg.time_limit_sec) {
            status = "TIME_LIMIT";
            break;
        }
        if (total_eval >= cfg.max_boxes) {
            status = "BOX_LIMIT";
            break;
        }

        // Pop batch of highest-UB boxes
        std::vector<Box1D> batch;
        batch.reserve(cfg.batch_size);
        double cur_thresh = glb * (1.0 + cfg.target_rel_gap);
        while (!pq.empty() && static_cast<int>(batch.size()) < cfg.batch_size) {
            Box1D b = pq.top();
            pq.pop();
            if (b.ub <= cur_thresh) {
                if (b.ub > max_pruned_ub) max_pruned_ub = b.ub;
                cert_leaves.push_back(std::move(b));
                continue;
            }
            if (b.max_width() <= cfg.min_box_width) {
                // Box is tiny; cannot tighten spatial error further
                if (b.ub > max_terminal_ub) max_terminal_ub = b.ub;
                cert_leaves.push_back(std::move(b));
                continue;
            }
            batch.push_back(std::move(b));
        }
        if (batch.empty()) {
            if (pq.empty()) status = (max_terminal_ub > cur_thresh) ? "CONVERGED_GRAPH_GAP" : "CERTIFIED_OPTIMAL";
            break;
        }

        // Split each box into 2 children along widest dimension
        std::vector<Box1D> children;
        children.reserve(batch.size() * 2);
        for (const auto& b : batch) {
            int dim = b.widest_dim();
            double mid = 0.5 * (b.lo[dim] + b.hi[dim]);
            Box1D c1 = b, c2 = b;
            c1.hi[dim] = mid;
            c2.lo[dim] = mid;
            children.push_back(std::move(c1));
            children.push_back(std::move(c2));
        }

        std::vector<BoxEvalResult> evals(children.size());
        std::vector<DirectionEval> local_best(max_threads);
        std::vector<uint8_t> has_local_best(max_threads, 0);

        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < static_cast<int>(children.size()); ++i) {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            evals[i] = bound_direction_box(
                X, row_norm_sq, graph, lambda, children[i].lo, children[i].hi,
                cur_thresh, workspaces[tid], cfg.layer_cake_K,
                b_rlo[tid], b_rhi[tid], b_flo[tid], b_fhi[tid], b_glo[tid], b_ghi[tid]
            );
            // Opportunistically evaluate center as feasible candidate if promising
            if (!evals[i].pruned_by_step2 && evals[i].center_ica > glb && evals[i].ub_total > cur_thresh) {
                std::vector<double> mid_u(d);
                for (int j = 0; j < d; ++j) mid_u[j] = 0.5 * (children[i].lo[j] + children[i].hi[j]);
                auto fev = evaluate_feasible_direction(X, graph, lambda, mid_u);
                if (fev.obj > glb && (!has_local_best[tid] || fev.obj > local_best[tid].obj)) {
                    local_best[tid] = std::move(fev);
                    has_local_best[tid] = 1;
                }
            }
        }

        total_eval += children.size();
        for (int t = 0; t < max_threads; ++t) {
            if (has_local_best[t] && local_best[t].obj > glb) {
                best = std::move(local_best[t]);
                glb = best.obj;
            }
        }
        cur_thresh = glb * (1.0 + cfg.target_rel_gap);

        for (size_t i = 0; i < children.size(); ++i) {
            children[i].ub = evals[i].ub_total;
            children[i].ub_ica = evals[i].ub_ica;
            children[i].lb_err_f = evals[i].lb_err_f;
            children[i].lb_err_g = evals[i].lb_err_g;
            children[i].used_step3 = evals[i].used_step3;
            if (evals[i].ub_total <= cur_thresh) {
                if (evals[i].ub_total > max_pruned_ub) max_pruned_ub = evals[i].ub_total;
                if (evals[i].pruned_by_step2) ++pruned_s2;
                else ++pruned_s3;
                cert_leaves.push_back(std::move(children[i]));
            } else {
                pq.push(std::move(children[i]));
            }
        }
    }

    double final_gub = std::max({
        pq.empty() ? glb : pq.top().ub,
        max_pruned_ub,
        max_terminal_ub,
        glb
    });

    // Drain remaining active boxes from pq so cert_leaves forms an EXACT disjoint tiling of all d faces
    while (!pq.empty()) {
        cert_leaves.push_back(pq.top());
        pq.pop();
    }

    auto t_end = std::chrono::steady_clock::now();
    res.best = std::move(best);
    res.cert_leaves = std::move(cert_leaves);
    res.glb = glb;
    res.gub = final_gub;
    res.rel_gap_pct = (glb > 0.0) ? 100.0 * (final_gub - glb) / glb : 0.0;
    res.boxes_evaluated = total_eval;
    res.boxes_pruned_step2 = pruned_s2;
    res.boxes_pruned_step3 = pruned_s3;
    res.elapsed_sec = std::chrono::duration<double>(t_end - t_start).count();
    res.status = status;
    return res;
}

// ============================================================================
// Full Provably Sequentially Optimal Multi-Component Solver
// Extracts all d components via Spatial B&B + Corrected Orthogonal Deflation (X * Q[:, 1:])
// ============================================================================
inline std::vector<ComponentResult> solve_sequential_optimal(
    const WhiteningResult& white,
    const Graph& graph,
    double lambda,
    const SolverConfig& cfg
) {
    int d = white.X_white.cols;
    Matrix X_cur = white.X_white;

    // Accumulated lift matrix L (d x d_cur) mapping current deflated coords -> whitened R^d
    Matrix lift(d, d, 0.0);
    for (int i = 0; i < d; ++i) lift(i, i) = 1.0;

    std::vector<ComponentResult> results;
    results.reserve(d);

    for (int comp = 0; comp < d; ++comp) {
        if (cfg.verbose) {
            std::cout << "  [Sequential] Component " << (comp + 1) << "/" << d
                      << " (subspace dim=" << X_cur.cols << ")..." << std::flush;
        }
        ComponentResult cr = solve_single_component_sbb(X_cur, graph, lambda, cfg);
        cr.comp_idx = comp;
        cr.lift_matrix = lift;

        // Lift unit direction back to d_pca whitened space and original d_orig space
        cr.u_white = matvec(lift, cr.best.u_unit);
        double un = vec_norm2(cr.u_white);
        for (double& x : cr.u_white) x /= un;
        cr.a_white = matvec(lift, cr.best.a);
        cr.a_orig = matvec(white.recovery_W, cr.a_white);

        if (cfg.verbose) {
            std::cout << " status=" << cr.status
                      << " GLB=" << std::fixed << std::setprecision(2) << cr.glb
                      << " GUB=" << cr.gub
                      << " gap=" << std::setprecision(3) << cr.rel_gap_pct << "%"
                      << " boxes=" << cr.boxes_evaluated
                      << " (s2_prune=" << cr.boxes_pruned_step2 << ", s3_prune=" << cr.boxes_pruned_step3 << ")"
                      << " time=" << std::setprecision(2) << cr.elapsed_sec << "s\n";
        }

        // Deflate X_cur onto orthogonal complement of cr.best.u_unit
        if (X_cur.cols > 1) {
            auto [X_next, Q_sub] = deflate_orthogonal(X_cur, cr.best.u_unit);
            lift = matmul(lift, Q_sub);
            X_cur = std::move(X_next);
        }
        results.push_back(std::move(cr));
    }
    return results;
}

} // namespace ica
