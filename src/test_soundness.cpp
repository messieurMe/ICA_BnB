#include "exact_miqp_backend.hpp"
#include "graph_bound.hpp"
#include "joint_solver.hpp"
#include "linalg.hpp"
#include "sequential_solver.hpp"

#include <cmath>
#include <iostream>
#include <random>

using namespace ica;

int main() {
    std::cout << "=== Mathematical Soundness Verification Suite ===\n";

    // 1. Load a2_test_05 for realistic matrix + graph stress testing
    auto ds = load_matrix("data/synthetic/a2_test_05.mtx");
    Graph graph = load_graph("data/synthetic/a2_test_05.graph", ds.name_to_idx);
    WhiteningResult white = pca_whiten(ds.raw_X, 4);
    const Matrix& X = white.X_white;
    int n = X.rows, d = X.cols;
    double lambda = 10.0 * n;

    std::vector<double> row_norm_sq(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int j = 0; j < d; ++j) s += X(i, j) * X(i, j);
        row_norm_sq[i] = s;
    }

    std::mt19937_64 rng(2026);
    std::normal_distribution<double> ndist(0.0, 1.0);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    // Test 1: Layer-Cake Multi-Hop GW Dual Lower Bound <= Feasible PAV Upper Bound
    // across 200 random directions (both point intervals and widened boxes)
    GraphBoundWorkspace ws(n);
    int fail_graph = 0;
    double sum_ratio = 0.0;
    for (int trial = 0; trial < 200; ++trial) {
        std::vector<double> dir(d);
        for (int j = 0; j < d; ++j) dir[j] = ndist(rng);
        auto ev = evaluate_feasible_direction(X, graph, lambda, dir);

        if (!verify_connected_superlevel(graph, ev.q) || !verify_connected_superlevel(graph, ev.t)) {
            ++fail_graph;
        }
        double lb_f = ws.compute_graph_error_lb(graph, ev.f, ev.f, 24);
        double lb_g = ws.compute_graph_error_lb(graph, ev.g, ev.g, 24);
        if (lb_f > ev.err_f + 1e-6 || lb_g > ev.err_g + 1e-6) {
            std::cerr << "FAIL graph dual: lb_f=" << lb_f << " err_f=" << ev.err_f
                      << " lb_g=" << lb_g << " err_g=" << ev.err_g << "\n";
            ++fail_graph;
        }
        if (ev.err_f + ev.err_g > 1e-6) {
            sum_ratio += (lb_f + lb_g) / (ev.err_f + ev.err_g);
        }
    }
    std::cout << "[Test 1] Graph PAV connectivity & Layer-Cake GW dual LB <= UB (200 trials): "
              << (fail_graph == 0 ? "PASS" : "FAIL")
              << " (avg dual tightness = " << (100.0 * sum_ratio / 200.0) << "%)\n";

    // Test 2: Unit-sphere ball bound >= F(u) for 2000 random points inside 50 random boxes
    int fail_ball = 0;
    std::vector<double> rlo(n), rhi(n), flo(n), fhi(n), glo(n), ghi(n);
    for (int b = 0; b < 50; ++b) {
        int face = b % d;
        std::vector<double> lo(d), hi(d);
        for (int j = 0; j < d; ++j) {
            if (j == face) { lo[j] = hi[j] = 1.0; }
            else {
                double c = -0.8 + 1.6 * u01(rng);
                double w = 0.02 + 0.25 * u01(rng);
                lo[j] = std::max(-1.0, c - w);
                hi[j] = std::min(1.0, c + w);
            }
        }
        auto bv = bound_direction_box(
            X, row_norm_sq, graph, lambda, lo, hi, -1.0, ws, 24, rlo, rhi, flo, fhi, glo, ghi
        );
        for (int s = 0; s < 40; ++s) {
            std::vector<double> u(d);
            for (int j = 0; j < d; ++j) u[j] = lo[j] + (hi[j] - lo[j]) * u01(rng);
            auto ev = evaluate_feasible_direction(X, graph, lambda, u);
            if (ev.ica_term > bv.ub_ica + 1e-6 || ev.obj > bv.ub_total + 1e-6) {
                std::cerr << "FAIL ball bound: ev.ica=" << ev.ica_term << " ub_ica=" << bv.ub_ica
                          << " ev.obj=" << ev.obj << " ub_total=" << bv.ub_total << "\n";
                ++fail_ball;
            }
        }
    }
    std::cout << "[Test 2] Spherical cap Step-2 & Step-3 UB >= true F(u) (2000 samples): "
              << (fail_ball == 0 ? "PASS" : "FAIL") << "\n";

    // Test 3: Givens Geodesic Column-Ball Enclosure ||R(theta) e_k - u_c||_2 <= rho_k
    // AND exact center match with build_rotation(mid) across d=3 and d=4
    int fail_givens = 0;
    for (int dim : {3, 4}) {
        GivensSpec spec(dim);
        int M = spec.num_angles;
        std::vector<std::vector<double>> centers(dim, std::vector<double>(dim));
        std::vector<double> rhos(dim);
        for (int b = 0; b < 50; ++b) {
            std::vector<double> lo(M), hi(M), mid(M);
            for (int m = 0; m < M; ++m) {
                double c = -0.5 * PI + PI * u01(rng);
                double w = 0.01 + 0.4 * u01(rng);
                lo[m] = std::max(-0.5 * PI, c - w);
                hi[m] = std::min(0.5 * PI, c + w);
                mid[m] = 0.5 * (lo[m] + hi[m]);
            }
            spec.compute_column_balls(lo, hi, centers, rhos);
            Matrix R_mid = spec.build_rotation(mid);
            for (int k = 0; k < dim; ++k) {
                double cdiff = 0.0;
                for (int r = 0; r < dim; ++r) cdiff = std::max(cdiff, std::abs(R_mid(r, k) - centers[k][r]));
                if (cdiff > 1e-12) ++fail_givens;
            }
            for (int s = 0; s < 50; ++s) {
                std::vector<double> th(M);
                for (int m = 0; m < M; ++m) th[m] = lo[m] + (hi[m] - lo[m]) * u01(rng);
                Matrix R = spec.build_rotation(th);
                for (int k = 0; k < dim; ++k) {
                    double dist2 = 0.0;
                    for (int r = 0; r < dim; ++r) {
                        double df = R(r, k) - centers[k][r];
                        dist2 += df * df;
                    }
                    if (std::sqrt(dist2) > rhos[k] + 1e-12) {
                        std::cerr << "FAIL Givens ball: dist=" << std::sqrt(dist2) << " rho=" << rhos[k] << "\n";
                        ++fail_givens;
                    }
                }
            }
        }
    }
    std::cout << "[Test 3] Givens SO(3)/SO(4) center identity & geodesic ball enclosure (5000 samples): "
              << (fail_givens == 0 ? "PASS" : "FAIL") << "\n";

    // Test 4: Surjectivity of value-ordered Givens domain [-pi/2, pi/2]^M onto O(d)/{col sign flips}
    // Verify 500 random orthogonal matrices in O(3) and O(4) can be exactly reconstructed up to column sign flips!
    int fail_surj = 0;
    for (int dim : {3, 4}) {
        GivensSpec spec(dim);
        int M = spec.num_angles;
        for (int t = 0; t < 250; ++t) {
            // Generate random orthogonal matrix via Gram-Schmidt
            Matrix Q(dim, dim, 0.0);
            for (int k = 0; k < dim; ++k) {
                std::vector<double> v(dim);
                for (int r = 0; r < dim; ++r) v[r] = ndist(rng);
                for (int j = 0; j < k; ++j) {
                    double dot = 0.0;
                    for (int r = 0; r < dim; ++r) dot += v[r] * Q(r, j);
                    for (int r = 0; r < dim; ++r) v[r] -= dot * Q(r, j);
                }
                double nrm = vec_norm2(v);
                for (int r = 0; r < dim; ++r) Q(r, k) = v[r] / nrm;
            }
            // Extract Givens angles in [-pi/2, pi/2]^M inductively using ONLY column sign flips
            Matrix W = Q;
            std::vector<double> theta(M, 0.0);
            int idx = 0;
            for (int i = 0; i < dim - 1; ++i) {
                if (W(i, i) < 0.0) {
                    for (int r = 0; r < dim; ++r) W(r, i) = -W(r, i);
                }
                // Column i of W has zeros in rows < i and W(i, i) >= 0.
                // Factor out G_{i, i+1} ... G_{i, dim-1}
                double r_rem = 1.0;
                int blk_len = dim - 1 - i;
                for (int offset = blk_len - 1; offset >= 1; --offset) {
                    int row = i + 1 + offset;
                    double u_val = W(row, i);
                    double ang = (r_rem > 1e-14) ? std::asin(std::clamp(u_val / r_rem, -1.0, 1.0)) : 0.0;
                    theta[idx + offset] = ang;
                    r_rem *= std::cos(ang);
                }
                theta[idx] = std::atan2(W(i + 1, i), W(i, i)); // in [-pi/2, pi/2] since W(i,i) >= 0!

                // Left-multiply W by G_{i, dim-1}^T ... G_{i, i+1}^T
                for (int offset = 0; offset < blk_len; ++offset) {
                    int p = i, q = i + 1 + offset;
                    double c = std::cos(theta[idx + offset]);
                    double s = std::sin(theta[idx + offset]);
                    for (int col = 0; col < dim; ++col) {
                        double wp = W(p, col), wq = W(q, col);
                        W(p, col) = c * wp + s * wq;
                        W(q, col) = -s * wp + c * wq;
                    }
                }
                idx += blk_len;
            }
            // Verify all angles in [-pi/2, pi/2] and every column matches Q up to sign!
            for (double ang : theta) {
                if (ang < -0.5 * PI - 1e-12 || ang > 0.5 * PI + 1e-12) ++fail_surj;
            }
            Matrix R = spec.build_rotation(theta);
            for (int k = 0; k < dim; ++k) {
                double dot = 0.0;
                for (int r = 0; r < dim; ++r) dot += R(r, k) * Q(r, k);
                if (std::abs(std::abs(dot) - 1.0) > 1e-10) {
                    ++fail_surj;
                }
            }
        }
    }
    std::cout << "[Test 4] Exact surjectivity of [-pi/2, pi/2]^M onto O(3), O(4) / {col signs} (500 matrices): "
              << (fail_surj == 0 ? "PASS" : "FAIL") << "\n";

    // Test 5: Exact Step-4 Backend contraction, vertex-separator cuts, and factory
    int fail_backend = 0;
    {
        auto backend = make_exact_graph_backend();
        if (backend->name().empty()) ++fail_backend;
        std::vector<double> dir(d, 1.0);
        auto ev = evaluate_feasible_direction(X, graph, lambda, dir);
        auto inst = build_contracted_layer_bin(graph, ev.f, ev.f, 0.5, 0.8);
        if (inst.num_nodes > 0) {
            std::vector<uint8_t> seed_u8(inst.num_nodes, 0);
            for (int i = 0; i < inst.num_nodes; ++i) seed_u8[i] = static_cast<uint8_t>(inst.greedy_seed[i]);
            auto seed_cuts = find_disconnected_separators(inst.adj, seed_u8);
            if (!seed_cuts.empty()) ++fail_backend; // greedy seed must be connected!
        }
        // Synthetic disconnected path graph 0-1-2-3-4 with active={0, 4} -> separator must contain {1} or {3}
        std::vector<std::vector<int>> path_adj = {{1}, {0, 2}, {1, 3}, {2, 4}, {3}};
        std::vector<uint8_t> act = {1, 0, 0, 0, 1};
        auto cuts = find_disconnected_separators(path_adj, act);
        if (cuts.size() != 1 || cuts[0].sep.size() != 1) ++fail_backend;
    }
    std::cout << "[Test 5] Step-4 Backend contraction, connected warm-start & vertex-separator cuts: "
              << (fail_backend == 0 ? "PASS" : "FAIL") << "\n";

    // Test 6: Disconnected graph Tree-PAV & C(G) verifier, edge dedup, and high-d (d=7, d=20) safety
    int fail_edge_cases = 0;
    {
        // (a) Disconnected graph:
        //   Component A: isolated outlier vertex 0 with f[0] = 5.0
        //   Component B: connected chain 1-2-3-4 with f = [4.0, 4.0, 4.0, 4.0] (sum f^2 = 64 > 25!)
        //   Component C: isolated zero vertex 5 with f[5] = 0.0
        Graph dg;
        dg.n = 6;
        dg.edges = {{1, 2}, {2, 3}, {3, 4}};
        dg.adj = {{}, {2}, {1, 3}, {2, 4}, {3}, {}};
        std::vector<double> f_disc = {5.0, 4.0, 4.0, 4.0, 4.0, 0.0};
        auto res_d = compute_feasible_q(dg, f_disc);
        // Optimal connected q must pick Component B (error = 25.0) rather than outlier vertex 0 (error = 64.0)!
        if (std::abs(res_d.error - 25.0) > 1e-9) ++fail_edge_cases;
        if (res_d.q[0] > 1e-9 || res_d.q[5] > 1e-9) ++fail_edge_cases;
        if (std::abs(res_d.q[1] - 4.0) > 1e-9 || std::abs(res_d.q[4] - 4.0) > 1e-9) ++fail_edge_cases;
        // Must pass superlevel connectivity despite isolated vertices 0 and 5 having q == 0!
        if (!verify_connected_superlevel(dg, res_d.q)) ++fail_edge_cases;

        // (b) High-d Givens (d=7 -> 21 angles > old [16] stack cap) & bound_unit_ball (d=20 > 16)
        GivensSpec spec7(7);
        std::vector<double> lo7(spec7.num_angles, -0.1), hi7(spec7.num_angles, 0.1);
        std::vector<std::vector<double>> c7(7, std::vector<double>(7));
        std::vector<double> r7(7);
        spec7.compute_column_balls(lo7, hi7, c7, r7);
        Matrix R7_corner = spec7.build_rotation(hi7);
        for (int k = 0; k < 7; ++k) {
            double dist2 = 0.0;
            for (int r = 0; r < 7; ++r) {
                double diff = R7_corner(r, k) - c7[k][r];
                dist2 += diff * diff;
            }
            if (std::sqrt(dist2) > r7[k] + 1e-9) ++fail_edge_cases;
        }
        Matrix X20(20, 20, 0.0);
        for (int i = 0; i < 20; ++i) X20(i, i) = 1.0;
        std::vector<double> rnsq20(20, 1.0), uc20(20, 0.0);
        uc20[0] = 1.0;
        Graph g20; g20.n = 20; g20.adj.resize(20);
        for (int i = 0; i + 1 < 20; ++i) { g20.edges.emplace_back(i, i + 1); g20.adj[i].push_back(i + 1); g20.adj[i + 1].push_back(i); }
        GraphBoundWorkspace ws20; ws20.init(20);
        std::vector<double> b1(20), b2(20), b3(20), b4(20), b5(20), b6(20);
        auto ev20 = bound_unit_ball(X20, rnsq20, g20, 200.0, uc20, 0.05, 1e30, 2.0, ws20, 8, b1, b2, b3, b4, b5, b6);
        if (!std::isfinite(ev20.ub_ica) || ev20.ub_ica < ev20.center_ica - 1e-6) ++fail_edge_cases;
    }
    std::cout << "[Test 6] Disconnected-graph Tree-PAV & C(G) verifier + d=7/d=20 buffer safety: "
              << (fail_edge_cases == 0 ? "PASS" : "FAIL") << "\n";

    int total_fail = fail_graph + fail_ball + fail_givens + fail_surj + fail_backend + fail_edge_cases;
    std::cout << "=== SUMMARY: " << (total_fail == 0 ? "ALL SOUNDNESS TESTS PASSED" : "FAILED") << " ===\n";
    return total_fail == 0 ? 0 : 1;
}
