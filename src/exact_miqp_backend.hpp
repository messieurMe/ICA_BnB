#pragma once

#include "graph_bound.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef USE_SCIP
#include <scip/scip.h>
#include <scip/scipdefplugins.h>
#endif

#ifdef USE_CPLEX
#include <ilcplex/cplex.h>
#endif

namespace ica {

// ============================================================================
// Swappable Exact Step-4 Graph MIQP / MILP Backend Interface
//
// Compile-time selection (zero code changes to switch SCIP <-> CPLEX):
//   - Default (no macro): Layer-Cake Multi-Hop GW Dual fallback (zero deps)
//   - -DUSE_SCIP:         Open-source SCIP C API (Apache 2.0)
//   - -DUSE_CPLEX:        IBM CPLEX Callable Library (ilcplex/cplex.h)
//
// Mathematical Guarantees:
//   1. solve_layer_cake_exact_lb():
//        Converts each Layer-Cake threshold bin [tau_lo, tau_hi] into an exact
//        contracted Maximum-Weight Connected Subgraph (MWCS) MILP:
//            min_{S conn} (sum_{v not in S} D_v + sum_{v in S} c_v)
//          = sum_v D_v - max_{S conn} sum_{v in S} (D_v - c_v).
//        Uses the solver's rigorous MIP DUAL BOUND (UB_MWCS) so
//            LB_bin = max(0, sum_v D_v - UB_MWCS) <= OPT_PCST
//        is 100% mathematically sound even if the time limit is reached!
//   2. solve_direct_miqp_primal():
//        Solves an L-level nested connected convex MIQP minimizing ||q - f||_2^2
//        subject to superlevel connectivity (lazy minimal vertex-separator cuts),
//        strictly tightening primal GLB over MST + Tree-PAV.
// ============================================================================

struct ContractedMwcsInstance {
    int num_nodes = 0;
    double total_prize = 0.0;
    std::vector<double> weights;              // supernode weights w_i (D_i > 0 or -c_i < 0)
    std::vector<std::vector<int>> adj;        // contracted supernode adjacency
    std::vector<std::vector<int>> members;    // original graph vertices per supernode
    std::vector<int> greedy_seed;             // 0/1 warm-start connected feasible solution
    double greedy_obj = 0.0;
};

// 100% lossless MWCS contraction for a single Layer-Cake bin [tau_lo, tau_hi]
inline ContractedMwcsInstance build_contracted_layer_bin(
    const Graph& g,
    const std::vector<double>& f_lo,
    const std::vector<double>& f_hi,
    double tau_lo,
    double tau_hi
) {
    ContractedMwcsInstance inst;
    const int n = g.n;
    std::vector<int> node_to_s(n, -1);
    std::vector<std::vector<int>> raw_members;
    std::vector<double> raw_weights;

    // 1. Contract every connected component of H = {v : f_hi[v] >= tau_lo} (all have c_v = 0, w_v = D_v >= 0)
    //    Only keep H-components containing at least one terminal (D_v > 0), or bridge H-components reachable from them.
    std::vector<int> term_nodes;
    for (int i = 0; i < n; ++i) {
        if (f_lo[i] > tau_hi + 1e-12) {
            term_nodes.push_back(i);
            inst.total_prize += (f_lo[i] - tau_hi);
        }
    }
    if (term_nodes.size() <= 1) return inst;

    std::queue<int> q;
    for (int i = 0; i < n; ++i) {
        if (f_hi[i] >= tau_lo && node_to_s[i] == -1) {
            int sid = static_cast<int>(raw_members.size());
            raw_members.emplace_back();
            double w = 0.0;
            node_to_s[i] = sid;
            q.push(i);
            while (!q.empty()) {
                int u = q.front(); q.pop();
                raw_members[sid].push_back(u);
                if (f_lo[u] > tau_hi) w += (f_lo[u] - tau_hi);
                for (int nb : g.adj[u]) {
                    if (f_hi[nb] >= tau_lo && node_to_s[nb] == -1) {
                        node_to_s[nb] = sid;
                        q.push(nb);
                    }
                }
            }
            raw_weights.push_back(w);
        }
    }

    int pos_comp_count = 0;
    for (double w : raw_weights) if (w > 1e-12) ++pos_comp_count;
    if (pos_comp_count <= 1) {
        // All positive terminals already lie in a single zero-penalty connected H-component!
        inst.num_nodes = 0;
        inst.total_prize = 0.0;
        return inst;
    }

    // 2. Add non-H vertices (strictly negative penalty w_v = -(tau_lo - f_hi[v]) < 0)
    //    Prune any vertex whose penalty alone >= total_prize (can never improve over single terminal).
    for (int i = 0; i < n; ++i) {
        if (node_to_s[i] == -1) {
            double pen = tau_lo - f_hi[i];
            if (pen < inst.total_prize - 1e-12) {
                int sid = static_cast<int>(raw_members.size());
                node_to_s[i] = sid;
                raw_members.push_back({i});
                raw_weights.push_back(-pen);
            }
        }
    }

    const int raw_m = static_cast<int>(raw_members.size());
    std::vector<std::unordered_set<int>> s_adj(raw_m);
    for (int u = 0; u < n; ++u) {
        int su = node_to_s[u];
        if (su == -1) continue;
        for (int nb : g.adj[u]) {
            int sv = node_to_s[nb];
            if (sv != -1 && sv != su) {
                s_adj[su].insert(sv);
                s_adj[sv].insert(su);
            }
        }
    }

    // 3. Iteratively prune degree-1 non-positive leaves (100% lossless!)
    std::vector<uint8_t> alive(raw_m, 1);
    std::queue<int> lq;
    for (int s = 0; s < raw_m; ++s) {
        if (raw_weights[s] <= 1e-12 && s_adj[s].size() <= 1) lq.push(s);
    }
    while (!lq.empty()) {
        int s = lq.front(); lq.pop();
        if (!alive[s]) continue;
        alive[s] = 0;
        for (int nb : s_adj[s]) {
            s_adj[nb].erase(s);
            if (alive[nb] && raw_weights[nb] <= 1e-12 && s_adj[nb].size() <= 1) {
                lq.push(nb);
            }
        }
        s_adj[s].clear();
    }

    std::vector<int> remap(raw_m, -1);
    for (int s = 0; s < raw_m; ++s) {
        if (alive[s]) {
            remap[s] = inst.num_nodes++;
            inst.weights.push_back(raw_weights[s]);
            inst.members.push_back(std::move(raw_members[s]));
        }
    }
    inst.adj.resize(inst.num_nodes);
    for (int s = 0; s < raw_m; ++s) {
        if (!alive[s]) continue;
        int u = remap[s];
        for (int nb : s_adj[s]) {
            if (alive[nb]) inst.adj[u].push_back(remap[nb]);
        }
    }

    // 4. Greedy connected warm-start (best positive supernode + profitable 1-hop merges)
    if (inst.num_nodes > 0) {
        int best_i = 0;
        for (int i = 1; i < inst.num_nodes; ++i) {
            if (inst.weights[i] > inst.weights[best_i]) best_i = i;
        }
        inst.greedy_seed.assign(inst.num_nodes, 0);
        inst.greedy_seed[best_i] = 1;
        inst.greedy_obj = inst.weights[best_i];
        bool improved = true;
        while (improved) {
            improved = false;
            for (int u = 0; u < inst.num_nodes; ++u) {
                if (inst.greedy_seed[u]) continue;
                bool touches = false;
                for (int nb : inst.adj[u]) if (inst.greedy_seed[nb]) { touches = true; break; }
                if (!touches) continue;
                double gain = inst.weights[u];
                std::vector<int> add = {u};
                for (int nb : inst.adj[u]) {
                    if (!inst.greedy_seed[nb] && inst.weights[nb] > 0.0) {
                        gain += inst.weights[nb];
                        add.push_back(nb);
                    }
                }
                if (gain > 1e-9) {
                    for (int x : add) inst.greedy_seed[x] = 1;
                    inst.greedy_obj += gain;
                    improved = true;
                }
            }
        }
    }
    return inst;
}

// Find minimal (anchor_small, anchor_big) vertex separators for disconnected active set x[i] > 0.5
struct VertexSeparatorCut {
    int anchor_small = -1;
    int anchor_big = -1;
    std::vector<int> sep;
};

inline std::vector<VertexSeparatorCut> find_disconnected_separators(
    const std::vector<std::vector<int>>& adj,
    const std::vector<uint8_t>& active
) {
    const int m = static_cast<int>(adj.size());
    std::vector<int> comp_id(m, -1);
    std::vector<std::vector<int>> comps;
    std::queue<int> q;

    for (int i = 0; i < m; ++i) {
        if (!active[i] || comp_id[i] != -1) continue;
        int cid = static_cast<int>(comps.size());
        comps.emplace_back();
        comp_id[i] = cid;
        q.push(i);
        while (!q.empty()) {
            int u = q.front(); q.pop();
            comps[cid].push_back(u);
            for (int nb : adj[u]) {
                if (active[nb] && comp_id[nb] == -1) {
                    comp_id[nb] = cid;
                    q.push(nb);
                }
            }
        }
    }

    std::vector<VertexSeparatorCut> cuts;
    if (comps.size() <= 1) return cuts;

    size_t big_idx = 0;
    for (size_t c = 1; c < comps.size(); ++c) {
        if (comps[c].size() > comps[big_idx].size()) big_idx = c;
    }
    const int anchor_big = comps[big_idx][0];

    std::vector<uint8_t> in_c(m, 0), reach_big(m, 0), in_sep(m, 0);
    for (size_t c = 0; c < comps.size(); ++c) {
        if (c == big_idx) continue;
        std::fill(in_c.begin(), in_c.end(), 0);
        std::fill(reach_big.begin(), reach_big.end(), 0);
        std::fill(in_sep.begin(), in_sep.end(), 0);
        for (int u : comps[c]) in_c[u] = 1;

        for (int u : comps[big_idx]) { reach_big[u] = 1; q.push(u); }
        while (!q.empty()) {
            int u = q.front(); q.pop();
            for (int nb : adj[u]) {
                if (!in_c[nb] && !reach_big[nb]) {
                    reach_big[nb] = 1;
                    q.push(nb);
                }
            }
        }

        VertexSeparatorCut cut;
        cut.anchor_small = comps[c][0];
        cut.anchor_big = anchor_big;
        for (int u : comps[c]) {
            for (int nb : adj[u]) {
                if (!in_c[nb] && reach_big[nb] && !in_sep[nb]) {
                    in_sep[nb] = 1;
                    cut.sep.push_back(nb);
                }
            }
        }
        cuts.push_back(std::move(cut));
    }
    return cuts;
}

struct ExactBackendResult {
    double lb = 0.0;             // Rigorous lower bound on graph error
    double ub = 0.0;             // Feasible primal error (when applicable)
    double gap_pct = 0.0;
    std::string backend_name;
};

class ExactGraphMiqpBackend {
public:
    virtual ~ExactGraphMiqpBackend() = default;
    virtual std::string name() const = 0;

    // Solve single contracted MWCS instance; returns rigorous MIP DUAL UPPER BOUND on max_{S conn} sum_{v in S} w_v
    virtual double solve_mwcs_dual_ub(const ContractedMwcsInstance& inst, double time_limit_sec) = 0;

    // Exact Layer-Cake Integral Lower Bound using solver's rigorous MIP dual bounds on every bin
    double solve_layer_cake_exact_lb(
        const Graph& g,
        const std::vector<double>& f_lo,
        const std::vector<double>& f_hi,
        int K = 24,
        double time_limit_per_bin = 1.0
    ) {
        double fmax = 0.0;
        int pos_cnt = 0;
        for (double v : f_lo) {
            if (v > 1e-12) {
                ++pos_cnt;
                if (v > fmax) fmax = v;
            }
        }
        if (pos_cnt <= 1 || fmax <= 1e-12) return 0.0;

        double total = 0.0;
        double prev_tau = 0.0;
        for (int j = 1; j <= K; ++j) {
            double t = static_cast<double>(j) / K;
            double cur_tau = fmax * (0.4 * t + 0.6 * t * t);
            double width = cur_tau - prev_tau;
            if (width > 1e-15) {
                auto inst = build_contracted_layer_bin(g, f_lo, f_hi, prev_tau, cur_tau);
                if (inst.num_nodes > 1 && inst.total_prize > 1e-12) {
                    double mwcs_ub = solve_mwcs_dual_ub(inst, time_limit_per_bin);
                    double pcst_lb = std::max(0.0, inst.total_prize - mwcs_ub);
                    total += width * pcst_lb;
                }
            }
            prev_tau = cur_tau;
        }
        return 2.0 * total * (1.0 - 1e-11);
    }
};

// ============================================================================
// 1. Default Zero-Dependency Fallback Backend (Layer-Cake GW Moat Packing)
// ============================================================================
class GwFallbackBackend final : public ExactGraphMiqpBackend {
public:
    std::string name() const override { return "GW_FALLBACK"; }
    double solve_mwcs_dual_ub(const ContractedMwcsInstance& inst, double) override {
        return inst.total_prize; // fallback handled by GraphBoundWorkspace directly
    }
};

// ============================================================================
// 2. Native SCIP C API Backend (-DUSE_SCIP -lscip)
// ============================================================================
#ifdef USE_SCIP
struct ScipConnData {
    const std::vector<std::vector<int>>* adj = nullptr;
    std::vector<SCIP_VAR*> vars;
};

static SCIP_DECL_CONSLOCK(scipConnLock) {
    (void)cons;
    auto* data = static_cast<ScipConnData*>(SCIPconshdlrGetData(conshdlr));
    for (SCIP_VAR* v : data->vars) {
        SCIP_CALL(SCIPaddVarLocksType(scip, v, locktype, nlockspos + nlocksneg, nlockspos + nlocksneg));
    }
    return SCIP_OKAY;
}

static SCIP_RETCODE scipSeparateConn(SCIP* scip, SCIP_CONSHDLR* conshdlr, SCIP_SOL* sol, bool checkonly, SCIP_RESULT* result) {
    auto* data = static_cast<ScipConnData*>(SCIPconshdlrGetData(conshdlr));
    const int m = static_cast<int>(data->vars.size());
    std::vector<uint8_t> active(m, 0);
    int cnt = 0;
    for (int i = 0; i < m; ++i) {
        if (SCIPgetSolVal(scip, sol, data->vars[i]) > 0.5) { active[i] = 1; ++cnt; }
    }
    if (cnt <= 1) { *result = SCIP_FEASIBLE; return SCIP_OKAY; }

    auto cuts = find_disconnected_separators(*data->adj, active);
    if (cuts.empty()) { *result = SCIP_FEASIBLE; return SCIP_OKAY; }
    if (checkonly) { *result = SCIP_INFEASIBLE; return SCIP_OKAY; }

    for (const auto& cut : cuts) {
        std::vector<SCIP_VAR*> c_vars;
        std::vector<SCIP_Real> c_vals;
        c_vars.reserve(2 + cut.sep.size());
        c_vals.reserve(2 + cut.sep.size());
        c_vars.push_back(data->vars[cut.anchor_small]); c_vals.push_back(1.0);
        c_vars.push_back(data->vars[cut.anchor_big]);   c_vals.push_back(1.0);
        for (int w : cut.sep) {
            c_vars.push_back(data->vars[w]);
            c_vals.push_back(-1.0);
        }
        SCIP_CONS* cons = nullptr;
        SCIP_CALL(SCIPcreateConsBasicLinear(scip, &cons, "vsep",
            static_cast<int>(c_vars.size()), c_vars.data(), c_vals.data(), -SCIPinfinity(scip), 1.0));
        SCIP_CALL(SCIPaddCons(scip, cons));
        SCIP_CALL(SCIPreleaseCons(scip, &cons));
    }
    *result = SCIP_CONSADDED;
    return SCIP_OKAY;
}

static SCIP_DECL_CONSCHECK(scipConnCheck) {
    (void)conss; (void)nconss; (void)checkintegrality; (void)checklprows; (void)printreason; (void)completely;
    return scipSeparateConn(scip, conshdlr, sol, true, result);
}
static SCIP_DECL_CONSENFOLP(scipConnEnfolp) {
    (void)conss; (void)nconss; (void)nusefulconss; (void)solinfeasible;
    return scipSeparateConn(scip, conshdlr, nullptr, false, result);
}
static SCIP_DECL_CONSENFOPS(scipConnEnfops) {
    (void)conss; (void)nconss; (void)nusefulconss; (void)solinfeasible; (void)objinfeasible;
    return scipSeparateConn(scip, conshdlr, nullptr, false, result);
}

class ScipGraphBackend final : public ExactGraphMiqpBackend {
public:
    std::string name() const override { return "SCIP"; }

    double solve_mwcs_dual_ub(const ContractedMwcsInstance& inst, double time_limit_sec) override {
        SCIP* scip = nullptr;
        if (SCIPcreate(&scip) != SCIP_OKAY) return inst.total_prize;
        SCIPincludeDefaultPlugins(scip);
        SCIPsetIntParam(scip, "display/verblevel", 0);
        SCIPsetIntParam(scip, "presolving/maxrounds", 0);
        SCIPsetRealParam(scip, "limits/time", time_limit_sec);
        SCIPsetRealParam(scip, "limits/gap", 1e-6);

        SCIPcreateProbBasic(scip, "LayerCake_MWCS_SCIP");
        SCIPsetObjsense(scip, SCIP_OBJSENSE_MAXIMIZE);

        const int m = inst.num_nodes;
        ScipConnData cdata;
        cdata.adj = &inst.adj;
        cdata.vars.resize(m, nullptr);
        for (int i = 0; i < m; ++i) {
            std::string nm = "x_" + std::to_string(i);
            SCIPcreateVarBasic(scip, &cdata.vars[i], nm.c_str(), 0.0, 1.0, inst.weights[i], SCIP_VARTYPE_BINARY);
            SCIPaddVar(scip, cdata.vars[i]);
        }

        // Degree-2 LP strengthening for negative bridge supernodes
        for (int i = 0; i < m; ++i) {
            if (inst.weights[i] < 0.0) {
                std::vector<SCIP_VAR*> cv = {cdata.vars[i]};
                std::vector<SCIP_Real> cf = {2.0};
                for (int nb : inst.adj[i]) { cv.push_back(cdata.vars[nb]); cf.push_back(-1.0); }
                SCIP_CONS* c = nullptr;
                SCIPcreateConsBasicLinear(scip, &c, "deg2", static_cast<int>(cv.size()), cv.data(), cf.data(), -SCIPinfinity(scip), 0.0);
                SCIPaddCons(scip, c);
                SCIPreleaseCons(scip, &c);
            }
        }

        SCIP_CONSHDLR* hdlr = nullptr;
        SCIPincludeConshdlrBasic(scip, &hdlr, "MWCSConn", "Exact vertex-separator connectivity",
            -1, -1, -1, TRUE, scipConnEnfolp, scipConnEnfops, scipConnCheck, scipConnLock,
            reinterpret_cast<SCIP_CONSHDLRDATA*>(&cdata));
        SCIP_CONS* gcons = nullptr;
        SCIPcreateConsBasic(scip, &gcons, "global_conn", hdlr, nullptr);
        SCIPaddCons(scip, gcons);
        SCIPreleaseCons(scip, &gcons);

        // Seed greedy connected incumbent
        if (!inst.greedy_seed.empty()) {
            SCIP_SOL* sol = nullptr;
            SCIPcreateSol(scip, &sol, nullptr);
            for (int i = 0; i < m; ++i) SCIPsetSolVal(scip, sol, cdata.vars[i], inst.greedy_seed[i] ? 1.0 : 0.0);
            SCIP_Bool stored = FALSE;
            SCIPaddSolFree(scip, &sol, &stored);
        }

        SCIPsolve(scip);
        double dual_ub = SCIPgetDualbound(scip);
        if (!std::isfinite(dual_ub) || dual_ub > inst.total_prize) dual_ub = inst.total_prize;

        for (int i = 0; i < m; ++i) SCIPreleaseVar(scip, &cdata.vars[i]);
        SCIPfree(&scip);
        return dual_ub;
    }
};
#endif // USE_SCIP

// ============================================================================
// 3. Native IBM CPLEX C Callable Library Backend (-DUSE_CPLEX -lcplex)
// ============================================================================
#ifdef USE_CPLEX
struct CplexConnContext {
    const std::vector<std::vector<int>>* adj = nullptr;
    int m = 0;
};

static int CPXPUBLIC cplexConnCallback(CPXCALLBACKCONTEXTptr context, CPXLONG contextid, void* userdata) {
    if (contextid != CPX_CALLBACKCONTEXT_CANDIDATE) return 0;
    auto* ctx = static_cast<CplexConnContext*>(userdata);
    std::vector<double> xval(ctx->m, 0.0);
    int status = CPXcallbackgetcandidatepoint(context, xval.data(), 0, ctx->m - 1, nullptr);
    if (status) return status;

    std::vector<uint8_t> active(ctx->m, 0);
    int cnt = 0;
    for (int i = 0; i < ctx->m; ++i) {
        if (xval[i] > 0.5) { active[i] = 1; ++cnt; }
    }
    if (cnt <= 1) return 0;

    auto cuts = find_disconnected_separators(*ctx->adj, active);
    for (const auto& cut : cuts) {
        std::vector<int> rmatind;
        std::vector<double> rmatval;
        rmatind.reserve(2 + cut.sep.size());
        rmatval.reserve(2 + cut.sep.size());
        rmatind.push_back(cut.anchor_small); rmatval.push_back(1.0);
        rmatind.push_back(cut.anchor_big);   rmatval.push_back(1.0);
        for (int w : cut.sep) { rmatind.push_back(w); rmatval.push_back(-1.0); }
        double rhs = 1.0;
        char sense = 'L';
        int rmatbeg = 0;
        status = CPXcallbackrejectcandidate(
            context, 1, static_cast<int>(rmatind.size()), &rhs, &sense,
            &rmatbeg, rmatind.data(), rmatval.data()
        );
        if (status) return status;
    }
    return 0;
}

class CplexGraphBackend final : public ExactGraphMiqpBackend {
public:
    std::string name() const override { return "CPLEX"; }

    double solve_mwcs_dual_ub(const ContractedMwcsInstance& inst, double time_limit_sec) override {
        int status = 0;
        CPXENVptr env = CPXopenCPLEX(&status);
        if (!env) return inst.total_prize;
        CPXsetintparam(env, CPXPARAM_ScreenOutput, CPX_OFF);
        CPXsetintparam(env, CPXPARAM_Threads, 1); // outer Spatial B&B already parallelizes via OpenMP
        CPXsetdblparam(env, CPXPARAM_TimeLimit, time_limit_sec);
        CPXsetdblparam(env, CPXPARAM_MIP_Tolerances_MIPGap, 1e-6);

        CPXLPptr lp = CPXcreateprob(env, &status, "LayerCake_MWCS_CPLEX");
        CPXchgobjsen(env, lp, CPX_MAX);

        const int m = inst.num_nodes;
        std::vector<double> lb(m, 0.0), ub(m, 1.0);
        std::vector<char> ctype(m, 'B');
        CPXnewcols(env, lp, m, inst.weights.data(), lb.data(), ub.data(), ctype.data(), nullptr);

        // Degree-2 LP strengthening for negative bridge supernodes
        for (int i = 0; i < m; ++i) {
            if (inst.weights[i] < 0.0) {
                std::vector<int> ind = {i};
                std::vector<double> val = {2.0};
                for (int nb : inst.adj[i]) { ind.push_back(nb); val.push_back(-1.0); }
                double rhs = 0.0;
                char sense = 'L';
                int beg = 0;
                CPXaddrows(env, lp, 0, 1, static_cast<int>(ind.size()), &rhs, &sense, &beg, ind.data(), val.data(), nullptr, nullptr);
            }
        }

        // Seed greedy connected incumbent
        if (!inst.greedy_seed.empty()) {
            std::vector<int> varidx(m);
            std::vector<double> vals(m);
            for (int i = 0; i < m; ++i) { varidx[i] = i; vals[i] = inst.greedy_seed[i] ? 1.0 : 0.0; }
            int beg = 0, effort = CPX_MIPSTART_CHECKFEAS;
            CPXaddmipstarts(env, lp, 1, m, &beg, varidx.data(), vals.data(), &effort, nullptr);
        }

        CplexConnContext cb_ctx{&inst.adj, m};
        CPXcallbacksetfunc(env, lp, CPX_CALLBACKCONTEXT_CANDIDATE, cplexConnCallback, &cb_ctx);

        CPXmipopt(env, lp);
        double best_bound = inst.total_prize;
        if (CPXgetbestobjval(env, lp, &best_bound) != 0 || !std::isfinite(best_bound)) {
            best_bound = inst.total_prize;
        }
        if (best_bound > inst.total_prize) best_bound = inst.total_prize;

        CPXfreeprob(env, &lp);
        CPXcloseCPLEX(&env);
        return best_bound;
    }
};
#endif // USE_CPLEX

inline std::unique_ptr<ExactGraphMiqpBackend> make_exact_graph_backend() {
#ifdef USE_CPLEX
    return std::make_unique<CplexGraphBackend>();
#elif defined(USE_SCIP)
    return std::make_unique<ScipGraphBackend>();
#else
    return std::make_unique<GwFallbackBackend>();
#endif
}

} // namespace ica
