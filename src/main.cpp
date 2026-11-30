#include "graph_bound.hpp"
#include "joint_solver.hpp"
#include "linalg.hpp"
#include "sequential_solver.hpp"

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

void write_json_array(std::ostream& out, const std::vector<double>& v) {
    out << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) out << ", ";
        out << std::setprecision(15) << v[i];
    }
    out << "]";
}

void write_json_matrix(std::ostream& out, const ica::Matrix& M) {
    out << "[";
    for (int r = 0; r < M.rows; ++r) {
        if (r) out << ", ";
        out << "[";
        for (int c = 0; c < M.cols; ++c) {
            if (c) out << ", ";
            out << std::setprecision(15) << M(r, c);
        }
        out << "]";
    }
    out << "]";
}

void save_sequential_cert_json(
    const std::string& path,
    const std::string& dataset_name,
    const ica::WhiteningResult& white,
    double lambda,
    int layer_cake_K,
    const std::vector<ica::ComponentResult>& comps
) {
    std::ofstream out(path);
    out << "{\n";
    out << "  \"mode\": \"sequential_certificate\",\n";
    out << "  \"dataset\": \"" << dataset_name << "\",\n";
    out << "  \"d_pca\": " << white.X_white.cols << ",\n";
    out << "  \"lambda\": " << std::setprecision(15) << lambda << ",\n";
    out << "  \"layer_cake_K\": " << layer_cake_K << ",\n";
    out << "  \"recovery_W\": "; write_json_matrix(out, white.recovery_W); out << ",\n";
    out << "  \"components\": [\n";
    for (size_t i = 0; i < comps.size(); ++i) {
        const auto& c = comps[i];
        out << "    {\n";
        out << "      \"index\": " << c.comp_idx << ",\n";
        out << "      \"sub_dim\": " << c.sub_dim << ",\n";
        out << "      \"status\": \"" << c.status << "\",\n";
        out << "      \"glb\": " << std::setprecision(15) << c.glb << ",\n";
        out << "      \"gub\": " << std::setprecision(15) << c.gub << ",\n";
        out << "      \"u_white\": "; write_json_array(out, c.u_white); out << ",\n";
        out << "      \"lift_matrix\": "; write_json_matrix(out, c.lift_matrix); out << ",\n";
        out << "      \"num_leaves\": " << c.cert_leaves.size() << ",\n";
        out << "      \"leaves\": [\n";
        for (size_t l = 0; l < c.cert_leaves.size(); ++l) {
            const auto& lf = c.cert_leaves[l];
            out << "        {\"f\": " << lf.face
                << ", \"lo\": "; write_json_array(out, lf.lo);
            out << ", \"hi\": "; write_json_array(out, lf.hi);
            out << ", \"ub\": " << std::setprecision(15) << lf.ub
                << ", \"ub_ica\": " << std::setprecision(15) << lf.ub_ica
                << ", \"s3\": " << (lf.used_step3 ? "true" : "false") << "}"
                << (l + 1 < c.cert_leaves.size() ? "," : "") << "\n";
        }
        out << "      ]\n";
        out << "    }" << (i + 1 < comps.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
}

void save_joint_cert_json(
    const std::string& path,
    const std::string& dataset_name,
    const ica::WhiteningResult& white,
    double lambda,
    int layer_cake_K,
    const ica::JointSolverResult& jres
) {
    std::ofstream out(path);
    out << "{\n";
    out << "  \"mode\": \"joint_certificate\",\n";
    out << "  \"dataset\": \"" << dataset_name << "\",\n";
    out << "  \"d_pca\": " << white.X_white.cols << ",\n";
    out << "  \"lambda\": " << std::setprecision(15) << lambda << ",\n";
    out << "  \"layer_cake_K\": " << layer_cake_K << ",\n";
    out << "  \"status\": \"" << jres.status << "\",\n";
    out << "  \"cert_complete\": " << (jres.cert_complete ? "true" : "false") << ",\n";
    out << "  \"glb\": " << std::setprecision(15) << jres.glb << ",\n";
    out << "  \"gub\": " << std::setprecision(15) << jres.gub << ",\n";
    out << "  \"single_comp_cap\": " << std::setprecision(15)
        << (std::isfinite(jres.single_comp_cap_used) ? jres.single_comp_cap_used : -1.0) << ",\n";
    out << "  \"recovery_W\": "; write_json_matrix(out, white.recovery_W); out << ",\n";
    out << "  \"num_leaves\": " << jres.cert_leaves.size() << ",\n";
    out << "  \"leaves\": [\n";
    for (size_t l = 0; l < jres.cert_leaves.size(); ++l) {
        const auto& lf = jres.cert_leaves[l];
        out << "    {\"lo\": "; write_json_array(out, lf.lo);
        out << ", \"hi\": "; write_json_array(out, lf.hi);
        out << ", \"ub\": " << std::setprecision(15) << lf.ub
            << ", \"s3\": " << (lf.used_step3 ? "true" : "false") << "}"
            << (l + 1 < jres.cert_leaves.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
}

void save_sequential_json(
    const std::string& path,
    const std::string& dataset_name,
    const ica::Dataset& ds,
    const ica::WhiteningResult& white,
    const ica::Graph& g,
    double lambda,
    const std::vector<ica::ComponentResult>& comps
) {
    std::ofstream out(path);
    out << "{\n";
    out << "  \"mode\": \"sequential\",\n";
    out << "  \"dataset\": \"" << dataset_name << "\",\n";
    out << "  \"n\": " << ds.raw_X.rows << ",\n";
    out << "  \"d_orig\": " << ds.raw_X.cols << ",\n";
    out << "  \"d_pca\": " << white.X_white.cols << ",\n";
    out << "  \"edges\": " << g.edges.size() << ",\n";
    out << "  \"explained_var_pct\": " << std::setprecision(6) << white.explained_var_pct << ",\n";
    out << "  \"lambda\": " << std::setprecision(12) << lambda << ",\n";
    out << "  \"components\": [\n";
    for (size_t i = 0; i < comps.size(); ++i) {
        const auto& c = comps[i];
        bool ok_q = ica::verify_connected_superlevel(g, c.best.q);
        bool ok_t = ica::verify_connected_superlevel(g, c.best.t);
        out << "    {\n";
        out << "      \"index\": " << c.comp_idx << ",\n";
        out << "      \"sub_dim\": " << c.sub_dim << ",\n";
        out << "      \"status\": \"" << c.status << "\",\n";
        out << "      \"glb\": " << std::setprecision(12) << c.glb << ",\n";
        out << "      \"gub\": " << std::setprecision(12) << c.gub << ",\n";
        out << "      \"rel_gap_pct\": " << std::setprecision(6) << c.rel_gap_pct << ",\n";
        out << "      \"ica_term\": " << std::setprecision(12) << c.best.ica_term << ",\n";
        out << "      \"err_f\": " << std::setprecision(12) << c.best.err_f << ",\n";
        out << "      \"err_g\": " << std::setprecision(12) << c.best.err_g << ",\n";
        out << "      \"q_connected\": " << (ok_q ? "true" : "false") << ",\n";
        out << "      \"t_connected\": " << (ok_t ? "true" : "false") << ",\n";
        out << "      \"boxes_evaluated\": " << c.boxes_evaluated << ",\n";
        out << "      \"elapsed_sec\": " << std::setprecision(6) << c.elapsed_sec << ",\n";
        out << "      \"u_white\": "; write_json_array(out, c.u_white); out << ",\n";
        out << "      \"a_white\": "; write_json_array(out, c.a_white); out << ",\n";
        out << "      \"a_orig\": "; write_json_array(out, c.a_orig); out << ",\n";
        out << "      \"q\": "; write_json_array(out, c.best.q); out << ",\n";
        out << "      \"t\": "; write_json_array(out, c.best.t); out << "\n";
        out << "    }" << (i + 1 < comps.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
}

void save_joint_json(
    const std::string& path,
    const std::string& dataset_name,
    const ica::Dataset& ds,
    const ica::WhiteningResult& white,
    const ica::Graph& g,
    double lambda,
    const ica::JointSolverResult& jres
) {
    std::ofstream out(path);
    out << "{\n";
    out << "  \"mode\": \"joint\",\n";
    out << "  \"dataset\": \"" << dataset_name << "\",\n";
    out << "  \"n\": " << ds.raw_X.rows << ",\n";
    out << "  \"d_orig\": " << ds.raw_X.cols << ",\n";
    out << "  \"d_pca\": " << white.X_white.cols << ",\n";
    out << "  \"edges\": " << g.edges.size() << ",\n";
    out << "  \"explained_var_pct\": " << std::setprecision(6) << white.explained_var_pct << ",\n";
    out << "  \"lambda\": " << std::setprecision(12) << lambda << ",\n";
    out << "  \"status\": \"" << jres.status << "\",\n";
    out << "  \"glb\": " << std::setprecision(12) << jres.glb << ",\n";
    out << "  \"gub\": " << std::setprecision(12) << jres.gub << ",\n";
    out << "  \"rel_gap_pct\": " << std::setprecision(6) << jres.rel_gap_pct << ",\n";
    out << "  \"boxes_evaluated\": " << jres.boxes_evaluated << ",\n";
    out << "  \"elapsed_sec\": " << std::setprecision(6) << jres.elapsed_sec << ",\n";
    out << "  \"components\": [\n";
    for (int k = 0; k < jres.d; ++k) {
        const auto& c = jres.best.cols[k];
        bool ok_q = ica::verify_connected_superlevel(g, c.q);
        bool ok_t = ica::verify_connected_superlevel(g, c.t);
        out << "    {\n";
        out << "      \"index\": " << k << ",\n";
        out << "      \"obj\": " << std::setprecision(12) << c.obj << ",\n";
        out << "      \"ica_term\": " << std::setprecision(12) << c.ica_term << ",\n";
        out << "      \"err_f\": " << std::setprecision(12) << c.err_f << ",\n";
        out << "      \"err_g\": " << std::setprecision(12) << c.err_g << ",\n";
        out << "      \"q_connected\": " << (ok_q ? "true" : "false") << ",\n";
        out << "      \"t_connected\": " << (ok_t ? "true" : "false") << ",\n";
        out << "      \"u_white\": "; write_json_array(out, c.u_unit); out << ",\n";
        out << "      \"a_white\": "; write_json_array(out, c.a); out << ",\n";
        out << "      \"a_orig\": "; write_json_array(out, jres.a_orig_cols[k]); out << ",\n";
        out << "      \"q\": "; write_json_array(out, c.q); out << ",\n";
        out << "      \"t\": "; write_json_array(out, c.t); out << "\n";
        out << "    }" << (k + 1 < jres.d ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0]
                  << " <dataset_name> <mtx_path> <graph_path> [d_pca=4] [mode=both|seq|joint]"
                  << " [target_gap=0.02] [time_limit_sec=60] [out_prefix=results/out]"
                  << " [lambda_mult=10.0] [row_center=0|1]\n";
        return 1;
    }
    std::string ds_name = argv[1];
    std::string mtx_path = argv[2];
    std::string graph_path = argv[3];
    int d_pca = (argc > 4) ? std::atoi(argv[4]) : 4;
    std::string mode = (argc > 5) ? argv[5] : "both";
    double target_gap = (argc > 6) ? std::atof(argv[6]) : 0.02;
    double time_limit = (argc > 7) ? std::atof(argv[7]) : 60.0;
    std::string out_prefix = (argc > 8) ? argv[8] : ("results/" + ds_name + "_d" + std::to_string(d_pca));
    double lambda_mult = (argc > 9) ? std::atof(argv[9]) : 10.0;
    bool row_center = (argc > 10) ? (std::atoi(argv[10]) != 0) : false;

    if (d_pca < 1) {
        std::cerr << "Error: d_pca must be >= 1 (got " << d_pca << ")\n";
        return 1;
    }
    if (mode != "both" && mode != "seq" && mode != "joint") {
        std::cerr << "Error: mode must be one of both|seq|joint (got '" << mode << "')\n";
        return 1;
    }
    if (!(target_gap >= 0.0) || !(time_limit > 0.0) || !(lambda_mult > 0.0)) {
        std::cerr << "Error: target_gap >= 0, time_limit > 0, and lambda_mult > 0 are required.\n";
        return 1;
    }

    int threads = 1;
    #ifdef _OPENMP
    threads = omp_get_max_threads();
    #endif

    std::cout << "====================================================================\n";
    std::cout << "ICA-BnB: Exact Spatial B&B Solver | dataset=" << ds_name
              << " | d_pca=" << d_pca << " | mode=" << mode
              << " | threads=" << threads << "\n";
    std::cout << "====================================================================\n";

    auto ds = ica::load_matrix(mtx_path);
    auto graph = ica::load_graph(graph_path, ds.name_to_idx);
    if (d_pca > ds.raw_X.cols) {
        std::cout << "Note: clamping d_pca from " << d_pca << " to d_orig=" << ds.raw_X.cols << "\n";
        d_pca = ds.raw_X.cols;
    }
    auto white = ica::pca_whiten(ds.raw_X, d_pca, row_center);
    double lambda = lambda_mult * static_cast<double>(ds.raw_X.rows);

    std::cout << "Loaded: n=" << ds.raw_X.rows << ", d_orig=" << ds.raw_X.cols
              << ", edges=" << graph.edges.size()
              << ", d_pca=" << white.X_white.cols
              << " (explained variance: " << std::fixed << std::setprecision(2)
              << white.explained_var_pct << "%), lambda=" << lambda
              << ", row_center=" << (row_center ? "true" : "false") << "\n";

    ica::SolverConfig cfg;
    cfg.target_rel_gap = target_gap;
    cfg.time_limit_sec = time_limit;
    cfg.layer_cake_K = 24;
    cfg.batch_size = std::max(128, threads * 8);
    cfg.verbose = true;

    ica::Matrix seq_R(d_pca, d_pca, 0.0);
    bool have_seq = false;
    double comp1_gub = std::numeric_limits<double>::infinity();

    // 1. FIRST: Provably Sequentially Optimal Solution
    if (mode == "both" || mode == "seq") {
        std::cout << "\n--- PHASE 1: Provably Sequentially Optimal Solver ---\n";
        auto seq_res = ica::solve_sequential_optimal(white, graph, lambda, cfg);
        double total_seq_glb = 0.0, total_seq_gub = 0.0;
        for (int k = 0; k < d_pca; ++k) {
            total_seq_glb += seq_res[k].glb;
            total_seq_gub += seq_res[k].gub;
            for (int r = 0; r < d_pca; ++r) seq_R(r, k) = seq_res[k].u_white[r];
        }
        comp1_gub = seq_res[0].gub;
        have_seq = true;
        std::cout << "  => Sequential Total Obj: GLB=" << std::fixed << std::setprecision(2)
                  << total_seq_glb << " (sum of per-step GUBs=" << total_seq_gub << ")\n";
        save_sequential_json(out_prefix + "_seq.json", ds_name, ds, white, graph, lambda, seq_res);
        save_sequential_cert_json(out_prefix + "_seq_cert.json", ds_name, white, lambda, cfg.layer_cake_K, seq_res);
        std::cout << "  => Saved " << out_prefix << "_seq.json (+ _seq_cert.json)\n";
    }

    // 2. SECOND: Provably Jointly Optimal Solution over SO(d)
    if (mode == "both" || mode == "joint") {
        std::cout << "\n--- PHASE 2: Provably Jointly Optimal Solver over SO(" << d_pca << ") ---\n";
        auto jres = ica::solve_joint_optimal(
            white, graph, lambda, cfg,
            have_seq ? &seq_R : nullptr,
            comp1_gub
        );
        save_joint_json(out_prefix + "_joint.json", ds_name, ds, white, graph, lambda, jres);
        if (jres.cert_complete) {
            save_joint_cert_json(out_prefix + "_joint_cert.json", ds_name, white, lambda, cfg.layer_cake_K, jres);
            std::cout << "  => Saved " << out_prefix << "_joint.json (+ _joint_cert.json, "
                      << jres.cert_leaves.size() << " leaves)\n";
        } else {
            std::cout << "  => Saved " << out_prefix << "_joint.json (cert omitted: >150k leaves)\n";
        }
    }

    return 0;
}
