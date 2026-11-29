#pragma once

#include "graph_bound.hpp"
#include "linalg.hpp"
#include "sequential_solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ica {

constexpr double PI = 3.14159265358979323846;

// ============================================================================
// Rigorous Interval Arithmetic for Givens Rotation Matrices in SO(d)
// ============================================================================
struct Interval {
    double lo = 0.0;
    double hi = 0.0;

    Interval() = default;
    Interval(double v) : lo(v), hi(v) {}
    Interval(double l, double h) : lo(l), hi(h) {}
};

inline Interval iv_add(const Interval& a, const Interval& b) {
    constexpr double eps = 1e-13;
    double l = a.lo + b.lo;
    double h = a.hi + b.hi;
    return {l - eps * (std::abs(l) + 1.0), h + eps * (std::abs(h) + 1.0)};
}

inline Interval iv_sub(const Interval& a, const Interval& b) {
    constexpr double eps = 1e-13;
    double l = a.lo - b.hi;
    double h = a.hi - b.lo;
    return {l - eps * (std::abs(l) + 1.0), h + eps * (std::abs(h) + 1.0)};
}

inline Interval iv_mul(const Interval& a, const Interval& b) {
    double p1 = a.lo * b.lo;
    double p2 = a.lo * b.hi;
    double p3 = a.hi * b.lo;
    double p4 = a.hi * b.hi;
    double l = std::min({p1, p2, p3, p4});
    double h = std::max({p1, p2, p3, p4});
    constexpr double eps = 1e-13;
    return {l - eps * (std::abs(l) + 1.0), h + eps * (std::abs(h) + 1.0)};
}

inline Interval iv_cos(double lo, double hi) {
    if (hi - lo >= 2.0 * PI) return {-1.0, 1.0};
    double c1 = std::cos(lo), c2 = std::cos(hi);
    double mn = std::min(c1, c2);
    double mx = std::max(c1, c2);
    // Check if 2*k*pi in [lo, hi] -> max = +1
    if (std::ceil(lo / (2.0 * PI) - 1e-15) <= std::floor(hi / (2.0 * PI) + 1e-15)) mx = 1.0;
    // Check if (2*k+1)*pi in [lo, hi] -> min = -1
    if (std::ceil((lo - PI) / (2.0 * PI) - 1e-15) <= std::floor((hi - PI) / (2.0 * PI) + 1e-15)) mn = -1.0;
    mn = std::max(-1.0, mn - 1e-13);
    mx = std::min(1.0, mx + 1e-13);
    return {mn, mx};
}

inline Interval iv_sin(double lo, double hi) {
    return iv_cos(lo - 0.5 * PI, hi - 0.5 * PI);
}

// List of Givens rotation pairs (i, j) in exact surjective factorization of O(d) / {col sign flips}:
//   R(theta) = prod_{i=0..d-2} prod_{j=i+1..d-1} G_{i,j}(theta_{i,j})
// Number of angles M = d*(d-1)/2.
//
// Lossless Value-Ordered Symmetry Reduction (proven by induction on d):
//   1. Because sum_k F(u_k) is invariant under column permutations, we may assume WLOG that
//      the optimal frame satisfies F(u_0) >= F(u_1) >= ... >= F(u_{d-1}).
//      This yields the exact Monotone-Chain Upper Bound:
//        F(u_k) <= min_{j <= k} UB(u_j),  so  sum_k F(u_k) <= sum_k min_{j <= k} UB(u_j).
//   2. Because F(-u_k) = F(u_k) is invariant under independent column sign flips, we may force
//      the leading coordinate of each reduced column block to be >= 0 (u_{0,0} >= 0, W1_{0,0} >= 0,
//      ..., and last 2x2 angle in [-pi/2, pi/2] via simultaneous sign flip of last two columns).
//      Therefore theta in [-pi/2, pi/2]^M is 100% surjective onto all value-ordered frames!
struct GivensSpec {
    int d = 0;
    int num_angles = 0;
    std::vector<std::pair<int, int>> pairs;
    std::vector<double> init_lo;
    std::vector<double> init_hi;
    std::vector<double> branch_weights;

    explicit GivensSpec(int dim) : d(dim) {
        for (int i = 0; i < d - 1; ++i) {
            double w = std::pow(16.0, static_cast<double>(d - 2 - i));
            for (int j = i + 1; j < d; ++j) {
                pairs.emplace_back(i, j);
                init_lo.push_back(-0.5 * PI);
                init_hi.push_back(0.5 * PI);
                branch_weights.push_back(w);
            }
        }
        num_angles = static_cast<int>(pairs.size());
    }

    // Exact floating-point rotation matrix R(theta) in SO(d)
    Matrix build_rotation(const std::vector<double>& theta) const {
        Matrix R(d, d, 0.0);
        for (int i = 0; i < d; ++i) R(i, i) = 1.0;
        for (int m = 0; m < num_angles; ++m) {
            int p = pairs[m].first;
            int q = pairs[m].second;
            double c = std::cos(theta[m]);
            double s = std::sin(theta[m]);
            // Right-multiply R = R * G_{p,q}(theta): updates columns p and q
            for (int r = 0; r < d; ++r) {
                double rp = R(r, p);
                double rq = R(r, q);
                R(r, p) = c * rp + s * rq;
                R(r, q) = -s * rp + c * rq;
            }
        }
        return R;
    }

    // Exact centered geodesic ball enclosure for every column k of R(theta), theta in [lo, hi]:
    // Computes col_centers[k] = R(theta_mid) e_k and exact radius col_rhos[k] such that
    //   ||R(theta) e_k - col_centers[k]||_2 <= col_rhos[k]  for ALL theta in [lo, hi].
    // Proof: ||(G_{p,q}(a) - G_{p,q}(b)) w||_2 = 2|sin((a-b)/2)| * sqrt(w_p^2 + w_q^2),
    // and orthogonality of Givens factors propagates Euclidean norms with ZERO wrapping effect!
    void compute_column_balls(
        const std::vector<double>& lo,
        const std::vector<double>& hi,
        std::vector<std::vector<double>>& col_centers,
        std::vector<double>& col_rhos
    ) const {
        double mid[16], two_sin_half_delta[16];
        for (int m = 0; m < num_angles; ++m) {
            mid[m] = 0.5 * (lo[m] + hi[m]);
            double delta = 0.5 * (hi[m] - lo[m]);
            two_sin_half_delta[m] = (delta >= PI) ? 2.0 : 2.0 * std::sin(0.5 * delta);
        }
        for (int k = 0; k < d; ++k) {
            auto& v = col_centers[k];
            v.assign(d, 0.0);
            v[k] = 1.0;
            double rho = 0.0;
            for (int m = num_angles - 1; m >= 0; --m) {
                int p = pairs[m].first;
                int q = pairs[m].second;
                double vp = v[p], vq = v[q];
                double plane_norm = std::hypot(vp, vq);
                if (plane_norm > 0.0) {
                    rho += two_sin_half_delta[m] * plane_norm;
                    double c = std::cos(mid[m]);
                    double s = std::sin(mid[m]);
                    v[p] = c * vp - s * vq;
                    v[q] = s * vp + c * vq;
                }
            }
            double nrm = vec_norm2(v);
            double drift = std::abs(nrm - 1.0);
            for (int r = 0; r < d; ++r) v[r] /= nrm;
            col_rhos[k] = std::min(2.0, rho + drift + 1e-12);
        }
    }
};

struct JointEval {
    std::vector<double> theta;
    Matrix R; // d x d orthonormal columns
    std::vector<DirectionEval> cols;
    double total_obj = -1e30;
};

inline JointEval evaluate_joint_frame(
    const Matrix& X,
    const Graph& graph,
    double lambda,
    const Matrix& R,
    const std::vector<double>& theta = {}
) {
    int d = X.cols;
    JointEval je;
    je.theta = theta;
    je.R = R;
    je.cols.resize(d);
    je.total_obj = 0.0;
    for (int k = 0; k < d; ++k) {
        std::vector<double> col(d);
        for (int r = 0; r < d; ++r) col[r] = R(r, k);
        je.cols[k] = evaluate_feasible_direction(X, graph, lambda, col);
        je.total_obj += je.cols[k].obj;
    }
    return je;
}

inline double evaluate_joint_pure_ica(const Matrix& X, double lambda, const Matrix& R) {
    int d = X.cols;
    double sum = 0.0;
    std::vector<double> col(d);
    for (int k = 0; k < d; ++k) {
        for (int r = 0; r < d; ++r) col[r] = R(r, k);
        sum += evaluate_pure_ica(X, lambda, col);
    }
    return sum;
}

// Fast multi-start + local angle refinement for joint incumbent
inline JointEval find_joint_incumbent(
    const Matrix& X,
    const Graph& graph,
    double lambda,
    const GivensSpec& spec,
    const Matrix* seed_R = nullptr,
    int num_random = 3000,
    uint64_t seed = 1337
) {
    int M = spec.num_angles;
    std::mt19937_64 rng(seed);

    std::vector<std::vector<double>> thetas;
    thetas.reserve(num_random + 1);
    for (int s = 0; s < num_random; ++s) {
        std::vector<double> th(M);
        for (int m = 0; m < M; ++m) {
            std::uniform_real_distribution<double> u(spec.init_lo[m], spec.init_hi[m]);
            th[m] = u(rng);
        }
        thetas.push_back(std::move(th));
    }

    std::vector<std::pair<double, int>> scored(thetas.size());
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < static_cast<int>(thetas.size()); ++i) {
        Matrix R = spec.build_rotation(thetas[i]);
        scored[i] = {evaluate_joint_pure_ica(X, lambda, R), i};
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    int top_k = std::min(20, static_cast<int>(scored.size()));
    std::vector<JointEval> evals(top_k + (seed_R ? 1 : 0));
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < top_k; ++i) {
        const auto& th = thetas[scored[i].second];
        evals[i] = evaluate_joint_frame(X, graph, lambda, spec.build_rotation(th), th);
    }
    if (seed_R) {
        evals[top_k] = evaluate_joint_frame(X, graph, lambda, *seed_R, {});
    }

    std::sort(evals.begin(), evals.end(), [](const auto& a, const auto& b) { return a.total_obj > b.total_obj; });

    // Local Givens-angle coordinate search on top 4 frames (including seeded frame via incremental right-rotations!)
    int refine_cnt = std::min(4, static_cast<int>(evals.size()));
    #pragma omp parallel for schedule(dynamic)
    for (int r = 0; r < refine_cnt; ++r) {
        JointEval best = evals[r];
        double step = 0.2;
        while (step > 1e-4) {
            bool improved = false;
            for (int m = 0; m < M; ++m) {
                int p = spec.pairs[m].first;
                int q = spec.pairs[m].second;
                for (double sgn : {-1.0, 1.0}) {
                    double ang = sgn * step;
                    double c = std::cos(ang), s = std::sin(ang);
                    Matrix R_try = best.R;
                    for (int row = 0; row < spec.d; ++row) {
                        double rp = R_try(row, p);
                        double rq = R_try(row, q);
                        R_try(row, p) = c * rp + s * rq;
                        R_try(row, q) = -s * rp + c * rq;
                    }
                    auto ev = evaluate_joint_frame(X, graph, lambda, R_try, {});
                    if (ev.total_obj > best.total_obj + 1e-9) {
                        best = std::move(ev);
                        improved = true;
                    }
                }
            }
            if (!improved) step *= 0.5;
        }
        evals[r] = std::move(best);
    }

    JointEval best = evals[0];
    for (int i = 1; i < refine_cnt; ++i) {
        if (evals[i].total_obj > best.total_obj) best = evals[i];
    }
    return best;
}

struct AngleBox {
    std::vector<double> lo;
    std::vector<double> hi;
    double ub = std::numeric_limits<double>::infinity();
    bool used_step3 = false;

    bool operator<(const AngleBox& o) const { return ub < o.ub; }

    double max_width() const {
        double w = 0.0;
        for (size_t i = 0; i < lo.size(); ++i) w = std::max(w, hi[i] - lo[i]);
        return w;
    }

    // Cascade branching: refine block 0 (u_0) to <= cascade_tol BEFORE touching block 1 (u_1),
    // and block 1 before block 2, so Monotone-Chain pruning eliminates entire higher-order fibers!
    // Once all blocks are <= cascade_tol, split the globally widest angle for uniform convergence.
    int cascade_branch_dim(const GivensSpec& spec, double cascade_tol = 0.08) const {
        for (int blk = 0; blk < spec.d - 1; ++blk) {
            int best_m = -1;
            double best_w = -1.0;
            for (int m = 0; m < spec.num_angles; ++m) {
                if (spec.pairs[m].first == blk) {
                    double w = hi[m] - lo[m];
                    if (w > best_w) { best_w = w; best_m = m; }
                }
            }
            if (best_w > cascade_tol) return best_m;
        }
        int best_m = 0;
        double best_w = -1.0;
        for (int m = 0; m < spec.num_angles; ++m) {
            double w = hi[m] - lo[m];
            if (w > best_w) { best_w = w; best_m = m; }
        }
        return best_m;
    }
};

struct JointSolverResult {
    int d = 0;
    JointEval best;
    std::vector<std::vector<double>> a_orig_cols;
    std::vector<AngleBox> cert_leaves;
    bool cert_complete = false;
    double single_comp_cap_used = std::numeric_limits<double>::infinity();
    double glb = 0.0;
    double gub = 0.0;
    double rel_gap_pct = 0.0;
    uint64_t boxes_evaluated = 0;
    uint64_t boxes_pruned_sym = 0;
    uint64_t boxes_pruned_step2 = 0;
    uint64_t boxes_pruned_step3 = 0;
    double elapsed_sec = 0.0;
    std::string status;
};

// ============================================================================
// Provably Jointly Optimal Solver over SO(d) via Parallel Spatial Branch-and-Bound
// Maximizes sum_{k=0}^{d-1} F(R e_k) over all orthonormal frames R in O(d).
// Uses lossless value-ordered Givens factorization (F(u_0) >= ... >= F(u_{d-1}))
// + Monotone-Chain Upper Bound + Exact Centered Geodesic Column Balls.
// ============================================================================
inline JointSolverResult solve_joint_optimal(
    const WhiteningResult& white,
    const Graph& graph,
    double lambda,
    const SolverConfig& cfg,
    const Matrix* seed_R = nullptr,
    double single_comp_global_ub = std::numeric_limits<double>::infinity()
) {
    auto t_start = std::chrono::steady_clock::now();
    const Matrix& X = white.X_white;
    int n = X.rows;
    int d = X.cols;

    JointSolverResult res;
    res.d = d;

    GivensSpec spec(d);
    int M = spec.num_angles;

    // Phase 0: Fast initial joint incumbent (seeded with sequential frame if provided)
    JointEval best = find_joint_incumbent(X, graph, lambda, spec, seed_R);
    double glb = best.total_obj;

    if (cfg.verbose) {
        std::cout << "  [Joint SO(" << d << "), " << M << " angles] Initial GLB="
                  << std::fixed << std::setprecision(2) << glb << std::flush;
    }

    // Build initial angle grid: only split block-0 angles (controlling u_0) upfront so
    // Monotone-Chain pruning eliminates irrelevant regions of S^{d-1} before ever splitting
    // higher-order fiber angles!
    AngleBox root;
    root.lo = spec.init_lo;
    root.hi = spec.init_hi;
    std::vector<AngleBox> init_boxes = {root};
    int block0_splits = (d <= 2) ? 16 : ((d == 3) ? 8 : 5);
    for (int m = 0; m < M; ++m) {
        if (spec.pairs[m].first != 0) continue;
        std::vector<AngleBox> nxt;
        nxt.reserve(init_boxes.size() * block0_splits);
        for (const auto& b : init_boxes) {
            double step = (b.hi[m] - b.lo[m]) / block0_splits;
            for (int s = 0; s < block0_splits; ++s) {
                AngleBox nb = b;
                nb.lo[m] = b.lo[m] + s * step;
                nb.hi[m] = b.lo[m] + (s + 1) * step;
                nxt.push_back(std::move(nb));
            }
        }
        init_boxes.swap(nxt);
    }

    // Precompute squared row norms of X for exact unit-sphere ball bounds
    std::vector<double> row_norm_sq(n, 0.0);
    for (int i = 0; i < n; ++i) {
        const double* rp = X.row_ptr(i);
        double s = 0.0;
        for (int j = 0; j < d; ++j) s += rp[j] * rp[j];
        row_norm_sq[i] = s;
    }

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
    std::vector<std::vector<std::vector<double>>> b_centers(
        max_threads, std::vector<std::vector<double>>(d, std::vector<double>(d))
    );
    std::vector<std::vector<double>> b_rhos(max_threads, std::vector<double>(d));
    for (int t = 0; t < max_threads; ++t) workspaces[t].init(n);

    // Helper to bound a single angle box using exact centered geodesic column balls
    // + Monotone-Chain Upper Bound (F(u_0) >= F(u_1) >= ... >= F(u_{d-1})) + lazy Step 3
    auto eval_angle_box = [&](const AngleBox& b, double thresh, int tid,
                              bool& pruned_s2, bool& used_s3, double& center_ica_sum) -> double {
        spec.compute_column_balls(b.lo, b.hi, b_centers[tid], b_rhos[tid]);

        // Step 2: Fast pure-ICA upper bound with exact Monotone-Chain capping
        double chain_cap = single_comp_global_ub;
        double sum_ica_ub = 0.0;
        double max_rho = 0.0;
        center_ica_sum = 0.0;

        for (int k = 0; k < d; ++k) {
            max_rho = std::max(max_rho, b_rhos[tid][k]);
            double raw_ub = single_comp_global_ub;
            if (b_rhos[tid][k] < 1.5) {
                auto ev2 = bound_unit_ball(
                    X, row_norm_sq, graph, lambda, b_centers[tid][k], b_rhos[tid][k],
                    std::numeric_limits<double>::infinity(), -1.0, workspaces[tid], cfg.layer_cake_K,
                    b_rlo[tid], b_rhi[tid], b_flo[tid], b_fhi[tid], b_glo[tid], b_ghi[tid]
                );
                raw_ub = ev2.ub_ica;
                center_ica_sum += ev2.center_ica;
            }
            chain_cap = std::min(chain_cap, raw_ub);
            sum_ica_ub += chain_cap;
        }

        if (sum_ica_ub <= thresh) {
            pruned_s2 = true;
            used_s3 = false;
            return sum_ica_ub;
        }

        // Lazy Step 3: skip expensive Layer-Cake GW dual when pure ICA UB is still far above threshold
        pruned_s2 = false;
        if (max_rho > 0.03 && sum_ica_ub > thresh * 1.12) {
            used_s3 = false;
            return sum_ica_ub;
        }

        // Step 3: Tighten with Layer-Cake Multi-Hop GW NW-PCST graph lower bounds + Monotone Chain
        used_s3 = true;
        double chain_cap3 = single_comp_global_ub;
        double sum_total_ub = 0.0;
        for (int k = 0; k < d; ++k) {
            double raw_ub3 = single_comp_global_ub;
            if (b_rhos[tid][k] < 1.5) {
                auto ev3 = bound_unit_ball(
                    X, row_norm_sq, graph, lambda, b_centers[tid][k], b_rhos[tid][k],
                    -1.0, -1.0, workspaces[tid], cfg.layer_cake_K,
                    b_rlo[tid], b_rhi[tid], b_flo[tid], b_fhi[tid], b_glo[tid], b_ghi[tid]
                );
                raw_ub3 = ev3.ub_total;
            }
            chain_cap3 = std::min(chain_cap3, raw_ub3);
            sum_total_ub += chain_cap3;
            // Early exit: even if remaining columns all achieve chain_cap3, total <= thresh!
            if (sum_total_ub + (d - 1 - k) * chain_cap3 <= thresh) {
                return sum_total_ub + (d - 1 - k) * chain_cap3;
            }
        }
        return sum_total_ub;
    };

    std::priority_queue<AngleBox> pq;
    std::vector<AngleBox> cert_leaves;
    bool track_cert = true;
    constexpr size_t MAX_CERT_LEAVES = 150000;
    auto record_leaf = [&](AngleBox&& leaf) {
        if (!track_cert) return;
        if (cert_leaves.size() >= MAX_CERT_LEAVES) {
            cert_leaves.clear();
            track_cert = false;
            return;
        }
        cert_leaves.push_back(std::move(leaf));
    };

    double max_pruned_ub = glb;
    double max_terminal_ub = glb;
    uint64_t total_eval = 0;
    uint64_t pruned_sym = 0;
    uint64_t pruned_s2 = 0;
    uint64_t pruned_s3 = 0;

    // Evaluate initial grid
    double cur_thresh = glb * (1.0 + cfg.target_rel_gap);
    std::vector<double> init_ubs(init_boxes.size());
    std::vector<uint8_t> init_ps2(init_boxes.size(), 0);
    std::vector<uint8_t> init_us3(init_boxes.size(), 0);
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < static_cast<int>(init_boxes.size()); ++i) {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        bool ps2 = false, us3 = false;
        double c_ica = 0.0;
        init_ubs[i] = eval_angle_box(init_boxes[i], cur_thresh, tid, ps2, us3, c_ica);
        init_ps2[i] = ps2 ? 1 : 0;
        init_us3[i] = us3 ? 1 : 0;
    }
    total_eval += init_boxes.size();
    for (size_t i = 0; i < init_boxes.size(); ++i) {
        init_boxes[i].ub = init_ubs[i];
        init_boxes[i].used_step3 = (init_us3[i] != 0);
        if (init_ubs[i] <= cur_thresh) {
            if (init_ubs[i] > max_pruned_ub) max_pruned_ub = init_ubs[i];
            if (init_ps2[i]) ++pruned_s2;
            else ++pruned_s3;
            record_leaf(std::move(init_boxes[i]));
        } else {
            pq.push(std::move(init_boxes[i]));
        }
    }

    std::string status = "CERTIFIED_OPTIMAL";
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

        cur_thresh = glb * (1.0 + cfg.target_rel_gap);
        std::vector<AngleBox> batch;
        batch.reserve(cfg.batch_size);
        while (!pq.empty() && static_cast<int>(batch.size()) < cfg.batch_size) {
            AngleBox b = pq.top();
            pq.pop();
            if (b.ub <= cur_thresh) {
                if (b.ub > max_pruned_ub) max_pruned_ub = b.ub;
                record_leaf(std::move(b));
                continue;
            }
            if (b.max_width() <= cfg.min_box_width) {
                if (b.ub > max_terminal_ub) max_terminal_ub = b.ub;
                record_leaf(std::move(b));
                continue;
            }
            batch.push_back(std::move(b));
        }
        if (batch.empty()) {
            if (pq.empty()) status = (max_terminal_ub > cur_thresh) ? "CONVERGED_GRAPH_GAP" : "CERTIFIED_OPTIMAL";
            break;
        }

        std::vector<AngleBox> children;
        children.reserve(batch.size() * 2);
        for (const auto& b : batch) {
            int dim = b.cascade_branch_dim(spec, 0.08);
            double mid = 0.5 * (b.lo[dim] + b.hi[dim]);
            AngleBox c1 = b, c2 = b;
            c1.hi[dim] = mid;
            c2.lo[dim] = mid;
            children.push_back(std::move(c1));
            children.push_back(std::move(c2));
        }

        std::vector<double> ubs(children.size());
        std::vector<uint8_t> ps2_flags(children.size(), 0);
        std::vector<uint8_t> us3_flags(children.size(), 0);
        std::vector<JointEval> local_best(max_threads);
        std::vector<uint8_t> has_local_best(max_threads, 0);

        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < static_cast<int>(children.size()); ++i) {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            bool ps2 = false, us3 = false;
            double c_ica = 0.0;
            ubs[i] = eval_angle_box(children[i], cur_thresh, tid, ps2, us3, c_ica);
            ps2_flags[i] = ps2 ? 1 : 0;
            us3_flags[i] = us3 ? 1 : 0;

            if (!ps2 && c_ica > glb && ubs[i] > cur_thresh) {
                std::vector<double> mid_th(M);
                for (int m = 0; m < M; ++m) mid_th[m] = 0.5 * (children[i].lo[m] + children[i].hi[m]);
                auto je = evaluate_joint_frame(X, graph, lambda, spec.build_rotation(mid_th), mid_th);
                if (je.total_obj > glb && (!has_local_best[tid] || je.total_obj > local_best[tid].total_obj)) {
                    local_best[tid] = std::move(je);
                    has_local_best[tid] = 1;
                }
            }
        }

        total_eval += children.size();
        for (int t = 0; t < max_threads; ++t) {
            if (has_local_best[t] && local_best[t].total_obj > glb) {
                best = std::move(local_best[t]);
                glb = best.total_obj;
            }
        }
        cur_thresh = glb * (1.0 + cfg.target_rel_gap);

        for (size_t i = 0; i < children.size(); ++i) {
            children[i].ub = ubs[i];
            children[i].used_step3 = (us3_flags[i] != 0);
            if (ubs[i] <= cur_thresh) {
                if (ubs[i] > max_pruned_ub) max_pruned_ub = ubs[i];
                if (ps2_flags[i]) ++pruned_s2;
                else ++pruned_s3;
                record_leaf(std::move(children[i]));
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

    while (!pq.empty()) {
        AngleBox b = pq.top();
        pq.pop();
        record_leaf(std::move(b));
    }

    auto t_end = std::chrono::steady_clock::now();
    res.best = std::move(best);
    res.cert_leaves = std::move(cert_leaves);
    res.cert_complete = track_cert;
    res.single_comp_cap_used = single_comp_global_ub;
    res.a_orig_cols.resize(d);
    for (int k = 0; k < d; ++k) {
        res.a_orig_cols[k] = matvec(white.recovery_W, res.best.cols[k].a);
    }
    res.glb = glb;
    res.gub = final_gub;
    res.rel_gap_pct = (glb > 0.0) ? 100.0 * (final_gub - glb) / glb : 0.0;
    res.boxes_evaluated = total_eval;
    res.boxes_pruned_sym = pruned_sym;
    res.boxes_pruned_step2 = pruned_s2;
    res.boxes_pruned_step3 = pruned_s3;
    res.elapsed_sec = std::chrono::duration<double>(t_end - t_start).count();
    res.status = status;

    if (cfg.verbose) {
        std::cout << " -> status=" << res.status
                  << " GLB=" << std::fixed << std::setprecision(2) << res.glb
                  << " GUB=" << res.gub
                  << " gap=" << std::setprecision(3) << res.rel_gap_pct << "%"
                  << " boxes=" << res.boxes_evaluated
                  << " (sym=" << res.boxes_pruned_sym
                  << ", s2=" << res.boxes_pruned_step2
                  << ", s3=" << res.boxes_pruned_step3 << ")"
                  << " time=" << std::setprecision(2) << res.elapsed_sec << "s\n";
    }
    return res;
}

} // namespace ica
