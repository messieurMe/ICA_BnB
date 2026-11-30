#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ica {

struct Graph {
    int n = 0;
    std::vector<std::pair<int, int>> edges; // undirected deduplicated edges (u, v)
    std::vector<std::vector<int>> adj;      // adjacency list (undirected, deduplicated)
};

inline Graph load_graph(const std::string& path, const std::unordered_map<std::string, int>& name_to_idx) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open graph file: " + path);
    Graph g;
    g.n = static_cast<int>(name_to_idx.size());
    g.adj.assign(g.n, {});

    std::unordered_set<uint64_t> seen;
    std::string su, sv;
    while (in >> su >> sv) {
        auto iu = name_to_idx.find(su);
        auto iv = name_to_idx.find(sv);
        if (iu == name_to_idx.end() || iv == name_to_idx.end()) {
            throw std::runtime_error("Unknown vertex in graph: " + su + " or " + sv);
        }
        int u = iu->second;
        int v = iv->second;
        if (u == v) continue;
        int lo = std::min(u, v), hi = std::max(u, v);
        uint64_t key = (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
        if (!seen.insert(key).second) continue;
        g.edges.emplace_back(lo, hi);
        g.adj[lo].push_back(hi);
        g.adj[hi].push_back(lo);
    }
    return g;
}

// ============================================================================
// EXACT FEASIBILITY VERIFIER for C(G):
// Checks that for every threshold tau, {v : q[v] >= tau} is connected in G.
// Equivalent to: sorting vertices by q descending, every vertex v_k (k >= 1)
// has at least one neighbor in {v_0, ..., v_{k-1}} (accounting for ties).
// ============================================================================
inline bool verify_connected_superlevel(const Graph& g, const std::vector<double>& q, double tol = 1e-9) {
    int n = g.n;
    if (static_cast<int>(q.size()) != n) return false;
    for (double x : q) {
        if (x < -tol || std::isnan(x) || std::isinf(x)) return false;
    }
    std::vector<int> ord(n);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return q[a] > q[b]; });

    // DSU over added vertices in decreasing-value blocks (ties added together)
    std::vector<int> par(n, -1);
    auto find = [&](int x) {
        int r = x;
        while (par[r] != r) r = par[r];
        while (par[x] != r) { int nxt = par[x]; par[x] = r; x = nxt; }
        return r;
    };

    int comps = 0;
    int i = 0;
    // C(G) requires {v : q[v] >= tau} to be connected for all tau > 0 (ignore zero-valued tail).
    while (i < n && q[ord[i]] > tol) {
        int j = i;
        while (j + 1 < n && q[ord[j + 1]] > tol && std::abs(q[ord[j + 1]] - q[ord[i]]) <= tol) ++j;
        for (int k = i; k <= j; ++k) {
            int u = ord[k];
            par[u] = u;
            ++comps;
            for (int nb : g.adj[u]) {
                if (par[nb] != -1) {
                    int ru = find(u), rv = find(nb);
                    if (ru != rv) {
                        par[ru] = rv;
                        --comps;
                    }
                }
            }
        }
        if (comps != 1) return false;
        i = j + 1;
    }
    return true;
}

// ============================================================================
// FEASIBLE UPPER BOUND on E_G(f) = min_{q in C(G)} ||f - q||_2^2
// Builds a Maximum Spanning Tree (trying both min(f_u,f_v) and f_u+f_v weights),
// roots at argmax(f), and solves EXACT tree isotonic regression (PAV) in O(n log n).
// Returns {min_error, feasible_q}.
// ============================================================================
struct FeasibleTreeResult {
    double error = 0.0;
    std::vector<double> q;
};

inline FeasibleTreeResult mst_tree_pav_single(const Graph& g, const std::vector<double>& f, bool use_min_weight) {
    int n = g.n;
    struct WEdge {
        double w1, w2;
        int u, v;
    };
    std::vector<WEdge> wedges;
    wedges.reserve(g.edges.size());
    for (const auto& [u, v] : g.edges) {
        double mn = std::min(f[u], f[v]);
        double sm = f[u] + f[v];
        if (use_min_weight) wedges.push_back({mn, sm, u, v});
        else wedges.push_back({sm, mn, u, v});
    }
    std::sort(wedges.begin(), wedges.end(), [](const WEdge& a, const WEdge& b) {
        if (a.w1 != b.w1) return a.w1 > b.w1;
        return a.w2 > b.w2;
    });

    std::vector<int> dsu(n);
    std::iota(dsu.begin(), dsu.end(), 0);
    auto find = [&](int x) {
        int r = x;
        while (dsu[r] != r) r = dsu[r];
        while (dsu[x] != r) { int nxt = dsu[x]; dsu[x] = r; x = nxt; }
        return r;
    };

    std::vector<std::vector<int>> tadj(n);
    for (const auto& e : wedges) {
        int ru = find(e.u), rv = find(e.v);
        if (ru != rv) {
            dsu[ru] = rv;
            tadj[e.u].push_back(e.v);
            tadj[e.v].push_back(e.u);
        }
    }

    // Group connected components of the Maximum Spanning Forest and find each component's argmax(f).
    // Any q in C(G) must have its positive support inside ONE connected component of G, so we
    // solve exact Tree-PAV on every component with max(f) > 0 and pick the minimum-error component.
    std::vector<int> comp_root(n, -1);
    std::vector<int> active_roots;
    for (int i = 0; i < n; ++i) {
        int r = find(i);
        if (comp_root[r] == -1 || f[i] > f[comp_root[r]]) {
            comp_root[r] = i;
        }
    }
    double total_f2 = 0.0;
    for (int i = 0; i < n; ++i) {
        total_f2 += f[i] * f[i];
        if (find(i) == i && comp_root[i] != -1 && f[comp_root[i]] > 1e-12) {
            active_roots.push_back(comp_root[i]);
        }
    }

    FeasibleTreeResult best_res;
    best_res.q.assign(n, 0.0);
    best_res.error = total_f2;
    if (active_roots.empty()) return best_res;

    struct Group {
        double mean;
        double sum;
        int cnt;
        int id; // index into group_nodes
        bool operator<(const Group& o) const { return mean < o.mean; } // max-heap by mean
    };

    std::vector<int> order;
    order.reserve(n);
    std::vector<int> par(n, -1);
    std::vector<std::vector<int>> group_nodes(n);
    std::vector<std::priority_queue<Group>> heaps(n);

    for (int root : active_roots) {
        order.clear();
        std::vector<int> st = {root};
        par[root] = -1;
        while (!st.empty()) {
            int u = st.back();
            st.pop_back();
            order.push_back(u);
            for (int v : tadj[u]) {
                if (v != par[u]) {
                    par[v] = u;
                    st.push_back(v);
                }
            }
        }

        // Exact O(|C| log |C|) Tree Pool Adjacent Violators (PAV) using small-to-large max-heaps.
        for (int idx = static_cast<int>(order.size()) - 1; idx >= 0; --idx) {
            int u = order[idx];
            double s_val = f[u];
            int cnt = 1;
            group_nodes[u].clear();
            group_nodes[u].push_back(u);
            int cur_id = u;

            auto& h = heaps[u];
            while (!h.empty() && h.top().mean > s_val / cnt) {
                Group top = h.top();
                h.pop();
                s_val += top.sum;
                cnt += top.cnt;
                if (group_nodes[cur_id].size() < group_nodes[top.id].size()) {
                    std::swap(cur_id, top.id);
                }
                auto& dst = group_nodes[cur_id];
                auto& src = group_nodes[top.id];
                dst.insert(dst.end(), src.begin(), src.end());
                src.clear();
            }
            h.push({s_val / cnt, s_val, cnt, cur_id});

            int p = par[u];
            if (p != -1) {
                if (heaps[p].size() < h.size()) {
                    std::swap(heaps[p], h);
                }
                while (!h.empty()) {
                    heaps[p].push(h.top());
                    h.pop();
                }
            }
        }

        // Compute error reduction on this component vs q == 0:
        //   err(C) = total_f2 - sum_{v in C} (f_v^2 - (f_v - q_v)^2)
        double comp_f2 = 0.0;
        double comp_err = 0.0;
        std::vector<std::pair<int, double>> comp_assign;
        comp_assign.reserve(order.size());
        auto& rh = heaps[root];
        while (!rh.empty()) {
            Group grp = rh.top();
            rh.pop();
            double val = std::max(0.0, grp.mean);
            for (int v : group_nodes[grp.id]) {
                comp_f2 += f[v] * f[v];
                double d = f[v] - val;
                comp_err += d * d;
                if (val > 0.0) comp_assign.emplace_back(v, val);
            }
            group_nodes[grp.id].clear();
        }
        double total_err = (total_f2 - comp_f2) + comp_err;
        if (total_err < best_res.error) {
            best_res.error = total_err;
            best_res.q.assign(n, 0.0);
            for (const auto& [v, val] : comp_assign) best_res.q[v] = val;
        }
    }
    return best_res;
}

inline FeasibleTreeResult compute_feasible_q(const Graph& g, const std::vector<double>& f) {
    auto r1 = mst_tree_pav_single(g, f, true);
    auto r2 = mst_tree_pav_single(g, f, false);
    return (r1.error <= r2.error) ? std::move(r1) : std::move(r2);
}

// ============================================================================
// 100% RIGOROUS LOWER BOUND on min_{f in [f_lo, f_hi], q in C(G)} ||f - q||_2^2
//
// Theorem (Layer-Cake Identity + Node-Weighted PCST Weak Duality):
//   For any partition 0 = tau_0 < tau_1 < ... < tau_K:
//     ||f - q||_2^2 >= 2 * sum_{j=0}^{K-1} (tau_{j+1} - tau_j) * LB_GW(p_j, c_j)
//   where:
//     p_j(v) = max(0, f_lo[v] - tau_{j+1})  [prize/penalty if v not in U_tau]
//     c_j(v) = max(0, tau_j - f_hi[v])      [cost if v in U_tau]
//   and LB_GW is computed by Multi-Hop Goemans-Williamson Primal-Dual Moat Packing.
//
// All invariants strictly preserved:
//   - Laminar cluster family F; every cluster C satisfies sum_{C'<=C} y_{C'} <= sum_{k in C} D_k
//   - Every non-H vertex w satisfies sum_{C : w in boundary(C)} y_C <= c(w)
//   - No active cluster has an edge directly to another cluster outside W
//   - Dual LB = (sum y_C) - max_{terminal k} (sum_{C ni k} y_C) <= OPT_PCST
// ============================================================================
struct GraphBoundWorkspace {
    int n = 0;
    std::vector<int> v_stamp;
    std::vector<int> v_comp;      // cluster id of vertex (-1 if unabsorbed W)
    std::vector<int> absorbed_stamp;
    std::vector<double> rem_c;

    // DSU over clusters
    std::vector<int> c_par;
    std::vector<double> rem_D;
    std::vector<double> max_leaf_y;
    std::vector<uint8_t> has_terminal;
    std::vector<std::vector<int>> c_boundary;

    // Per-round touched W tracking
    std::vector<int> w_round_stamp;
    std::vector<int> w_last_cluster;
    std::vector<int> w_deg;

    int cur_bin_stamp = 0;
    int cur_round_stamp = 0;

    explicit GraphBoundWorkspace(int n_nodes = 0) { init(n_nodes); }

    void init(int n_nodes) {
        n = n_nodes;
        v_stamp.assign(n, 0);
        v_comp.assign(n, -1);
        absorbed_stamp.assign(n, 0);
        rem_c.assign(n, 0.0);
        w_round_stamp.assign(n, 0);
        w_last_cluster.assign(n, -1);
        w_deg.assign(n, 0);
        cur_bin_stamp = 0;
        cur_round_stamp = 0;
    }

    int find_c(int x) {
        int r = x;
        while (c_par[r] != r) r = c_par[r];
        while (c_par[x] != r) { int nxt = c_par[x]; c_par[x] = r; x = nxt; }
        return r;
    }

    int union_c(int a, int b) {
        a = find_c(a);
        b = find_c(b);
        if (a == b) return a;
        if (c_boundary[a].size() < c_boundary[b].size()) std::swap(a, b);
        c_par[b] = a;
        rem_D[a] += rem_D[b];
        max_leaf_y[a] = std::max(max_leaf_y[a], max_leaf_y[b]);
        has_terminal[a] = has_terminal[a] | has_terminal[b];
        c_boundary[a].insert(c_boundary[a].end(), c_boundary[b].begin(), c_boundary[b].end());
        c_boundary[b].clear();
        return a;
    }

    // Multi-hop Goemans-Williamson NW-PCST Dual Lower Bound for a single threshold bin [tau_lo, tau_hi]
    double gw_pcst_dual_lb(
        const Graph& g,
        const std::vector<double>& f_lo,
        const std::vector<double>& f_hi,
        const std::vector<int>& pos_lo_nodes, // vertices with f_lo[v] > 0
        double tau_lo,
        double tau_hi,
        int max_rounds = 48
    ) {
        ++cur_bin_stamp;
        const int BS = cur_bin_stamp;

        c_par.clear();
        rem_D.clear();
        max_leaf_y.clear();
        has_terminal.clear();
        c_boundary.clear();

        std::vector<int> bfs_q;
        std::vector<int> active_roots;

        // 1. Discover connected components of H = {v : f_hi[v] >= tau_lo} containing at least one v with f_lo[v] > tau_hi
        for (int seed : pos_lo_nodes) {
            if (f_lo[seed] <= tau_hi) continue;
            if (v_stamp[seed] == BS) continue;

            int cid = static_cast<int>(c_par.size());
            c_par.push_back(cid);
            rem_D.push_back(0.0);
            max_leaf_y.push_back(0.0);
            has_terminal.push_back(1);
            c_boundary.emplace_back();

            bfs_q.clear();
            bfs_q.push_back(seed);
            v_stamp[seed] = BS;
            v_comp[seed] = cid;
            absorbed_stamp[seed] = BS;

            double D = 0.0;
            size_t head = 0;
            while (head < bfs_q.size()) {
                int u = bfs_q[head++];
                if (f_lo[u] > tau_hi) D += (f_lo[u] - tau_hi);
                for (int nb : g.adj[u]) {
                    if (f_hi[nb] >= tau_lo) {
                        if (v_stamp[nb] != BS) {
                            v_stamp[nb] = BS;
                            v_comp[nb] = cid;
                            absorbed_stamp[nb] = BS;
                            bfs_q.push_back(nb);
                        }
                    } else {
                        if (v_stamp[nb] != BS) {
                            v_stamp[nb] = BS;
                            v_comp[nb] = -1;
                            rem_c[nb] = tau_lo - f_hi[nb]; // strictly > 0
                        }
                        c_boundary[cid].push_back(nb);
                    }
                }
            }
            rem_D[cid] = D;
            if (D > 1e-12) active_roots.push_back(cid);
        }

        if (active_roots.size() <= 1) return 0.0;

        double y_total = 0.0;
        double unpaid_c = 0.0; // Exact slack accounting for vertices absorbed with 0 < rem_c <= 1e-12
        std::vector<int> touched_w;
        std::vector<int> next_active;
        std::vector<int> dedup_b;

        for (int round = 0; round < max_rounds; ++round) {
            // Collect unique active DSU roots
            next_active.clear();
            for (int r : active_roots) {
                int rr = find_c(r);
                if (rem_D[rr] > 1e-12) next_active.push_back(rr);
            }
            std::sort(next_active.begin(), next_active.end());
            next_active.erase(std::unique(next_active.begin(), next_active.end()), next_active.end());
            active_roots.swap(next_active);

            if (active_roots.size() <= 1) break;

            ++cur_round_stamp;
            const int RS = cur_round_stamp;
            touched_w.clear();

            double delta = std::numeric_limits<double>::infinity();
            for (int r : active_roots) {
                if (rem_D[r] < delta) delta = rem_D[r];
                dedup_b.clear();
                for (int w : c_boundary[r]) {
                    if (absorbed_stamp[w] == BS) continue; // already absorbed
                    if (w_round_stamp[w] != RS) {
                        w_round_stamp[w] = RS;
                        w_last_cluster[w] = r;
                        w_deg[w] = 1;
                        touched_w.push_back(w);
                        dedup_b.push_back(w);
                    } else if (w_last_cluster[w] != r) {
                        w_last_cluster[w] = r;
                        w_deg[w] += 1;
                        dedup_b.push_back(w);
                    }
                }
                c_boundary[r].swap(dedup_b);
            }

            for (int w : touched_w) {
                double step_w = rem_c[w] / static_cast<double>(w_deg[w]);
                if (step_w < delta) delta = step_w;
            }

            if (!(delta > 1e-15) || !std::isfinite(delta)) break;

            // Advance all active moats by delta
            for (int r : active_roots) {
                y_total += delta;
                max_leaf_y[r] += delta;
                rem_D[r] -= delta;
                if (rem_D[r] < 1e-12) rem_D[r] = 0.0;
            }

            // Deduct from touched W vertices and absorb tight ones
            for (int w : touched_w) {
                rem_c[w] -= delta * static_cast<double>(w_deg[w]);
                if (rem_c[w] <= 1e-12 && absorbed_stamp[w] != BS) {
                    if (rem_c[w] > 0.0) unpaid_c += rem_c[w];
                    rem_c[w] = 0.0;
                    absorbed_stamp[w] = BS;

                    // Find any adjacent existing cluster to anchor merge
                    int merged = -1;
                    for (int nb : g.adj[w]) {
                        if (v_stamp[nb] == BS && v_comp[nb] != -1) {
                            int rnb = find_c(v_comp[nb]);
                            if (merged == -1) merged = rnb;
                            else merged = union_c(merged, rnb);
                        }
                    }
                    if (merged == -1) continue; // shouldn't happen since w_deg[w] >= 1
                    v_comp[w] = merged;

                    // BFS absorb any unvisited H-vertices reachable from w (they have c = 0)
                    bfs_q.clear();
                    bfs_q.push_back(w);
                    size_t head = 0;
                    while (head < bfs_q.size()) {
                        int u = bfs_q[head++];
                        for (int nb : g.adj[u]) {
                            if (absorbed_stamp[nb] == BS) {
                                if (v_stamp[nb] == BS && v_comp[nb] != -1) {
                                    merged = union_c(merged, v_comp[nb]);
                                    v_comp[w] = merged;
                                }
                                continue;
                            }
                            if (f_hi[nb] >= tau_lo) {
                                // Unvisited H-vertex (free pass-through, D=0 since all D>0 H-comps were already seeded)
                                v_stamp[nb] = BS;
                                v_comp[nb] = merged;
                                absorbed_stamp[nb] = BS;
                                bfs_q.push_back(nb);
                            } else {
                                if (v_stamp[nb] != BS) {
                                    v_stamp[nb] = BS;
                                    v_comp[nb] = -1;
                                    rem_c[nb] = tau_lo - f_hi[nb];
                                }
                                c_boundary[merged].push_back(nb);
                            }
                        }
                    }
                    if (rem_D[merged] > 1e-12) active_roots.push_back(merged);
                }
            }
        }

        double max_root_leaf_y = 0.0;
        int num_c = static_cast<int>(c_par.size());
        for (int c = 0; c < num_c; ++c) {
            if (c_par[c] == c && has_terminal[c]) {
                if (max_leaf_y[c] > max_root_leaf_y) max_root_leaf_y = max_leaf_y[c];
            }
        }
        double lb = y_total - max_root_leaf_y - unpaid_c;
        if (lb <= 0.0) return 0.0;
        // Tiny downward safety factor against IEEE-754 accumulation error
        return lb * (1.0 - 1e-11);
    }

    // Full Layer-Cake Integral Lower Bound on min_{f in [f_lo, f_hi], q in C(G)} ||f - q||_2^2
    double compute_graph_error_lb(
        const Graph& g,
        const std::vector<double>& f_lo,
        const std::vector<double>& f_hi,
        int K = 24
    ) {
        std::vector<int> pos_lo_nodes;
        pos_lo_nodes.reserve(n / 2);
        double fmax = 0.0;
        for (int i = 0; i < n; ++i) {
            if (f_lo[i] > 1e-12) {
                pos_lo_nodes.push_back(i);
                if (f_lo[i] > fmax) fmax = f_lo[i];
            }
        }
        if (pos_lo_nodes.size() <= 1 || fmax <= 1e-12) return 0.0;

        // Non-uniform quantile-inspired grid concentrates resolution where most signal mass sits
        // while still covering [0, fmax] exactly with 0 = tau_0 < tau_1 < ... < tau_K = fmax.
        double total = 0.0;
        double prev_tau = 0.0;
        for (int j = 1; j <= K; ++j) {
            double t = static_cast<double>(j) / K;
            // Quadratic spacing puts finer bins at lower/mid thresholds where more peaks separate
            double cur_tau = fmax * (0.4 * t + 0.6 * t * t);
            double width = cur_tau - prev_tau;
            if (width > 1e-15) {
                double lb_bin = gw_pcst_dual_lb(g, f_lo, f_hi, pos_lo_nodes, prev_tau, cur_tau);
                total += width * lb_bin;
            }
            prev_tau = cur_tau;
        }
        return 2.0 * total;
    }
};

} // namespace ica
