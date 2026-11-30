#pragma once

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ica {

struct Matrix {
    int rows = 0;
    int cols = 0;
    std::vector<double> data; // row-major

    Matrix() = default;
    Matrix(int r, int c, double val = 0.0) : rows(r), cols(c), data(static_cast<size_t>(r) * c, val) {}

    inline double& operator()(int r, int c) { return data[static_cast<size_t>(r) * cols + c]; }
    inline double operator()(int r, int c) const { return data[static_cast<size_t>(r) * cols + c]; }
    inline const double* row_ptr(int r) const { return &data[static_cast<size_t>(r) * cols]; }
    inline double* row_ptr(int r) { return &data[static_cast<size_t>(r) * cols]; }
};

struct Dataset {
    Matrix raw_X;
    std::vector<std::string> gene_names;
    std::unordered_map<std::string, int> name_to_idx;
};

inline Dataset load_matrix(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open matrix file: " + path);
    Dataset ds;
    std::string line;
    std::vector<std::vector<double>> rows;
    int d = -1;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string name;
        if (!(iss >> name)) continue;
        std::vector<double> vals;
        double x;
        while (iss >> x) vals.push_back(x);
        if (vals.empty()) continue;
        if (d == -1) d = static_cast<int>(vals.size());
        else if (static_cast<int>(vals.size()) != d) {
            throw std::runtime_error("Inconsistent column count at row " + std::to_string(rows.size()));
        }
        ds.name_to_idx[name] = static_cast<int>(rows.size());
        ds.gene_names.push_back(name);
        rows.push_back(std::move(vals));
    }
    int n = static_cast<int>(rows.size());
    ds.raw_X = Matrix(n, d);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < d; ++j) {
            ds.raw_X(i, j) = rows[i][j];
        }
    }
    return ds;
}

inline Matrix matmul(const Matrix& A, const Matrix& B) {
    if (A.cols != B.rows) throw std::runtime_error("matmul dimension mismatch");
    Matrix C(A.rows, B.cols, 0.0);
    for (int i = 0; i < A.rows; ++i) {
        for (int k = 0; k < A.cols; ++k) {
            double aik = A(i, k);
            for (int j = 0; j < B.cols; ++j) {
                C(i, j) += aik * B(k, j);
            }
        }
    }
    return C;
}

inline std::vector<double> matvec(const Matrix& A, const std::vector<double>& v) {
    if (A.cols != static_cast<int>(v.size())) throw std::runtime_error("matvec dimension mismatch");
    std::vector<double> res(A.rows, 0.0);
    for (int i = 0; i < A.rows; ++i) {
        const double* rp = A.row_ptr(i);
        double s = 0.0;
        for (int j = 0; j < A.cols; ++j) s += rp[j] * v[j];
        res[i] = s;
    }
    return res;
}

inline double vec_norm2(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return std::sqrt(s);
}

inline double vec_dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

// Classic Jacobi symmetric eigendecomposition for small d x d matrices (d <= 64).
// Returns eigenvalues sorted descending and corresponding orthonormal eigenvectors as columns of V.
inline std::pair<std::vector<double>, Matrix> symmetric_eigen_desc(Matrix A) {
    int n = A.rows;
    Matrix V(n, n, 0.0);
    for (int i = 0; i < n; ++i) V(i, i) = 1.0;

    for (int iter = 0; iter < 200 * n * n; ++iter) {
        int p = 0, q = 1;
        double max_off = 0.0;
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                double aij = std::abs(A(i, j));
                if (aij > max_off) {
                    max_off = aij;
                    p = i;
                    q = j;
                }
            }
        }
        if (max_off < 1e-14) break;
        double app = A(p, p), aqq = A(q, q), apq = A(p, q);
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;

        A(p, p) = app - t * apq;
        A(q, q) = aqq + t * apq;
        A(p, q) = A(q, p) = 0.0;
        for (int k = 0; k < n; ++k) {
            if (k == p || k == q) continue;
            double akp = A(k, p), akq = A(k, q);
            A(k, p) = A(p, k) = c * akp - s * akq;
            A(k, q) = A(q, k) = s * akp + c * akq;
        }
        for (int k = 0; k < n; ++k) {
            double vkp = V(k, p), vkq = V(k, q);
            V(k, p) = c * vkp - s * vkq;
            V(k, q) = s * vkp + c * vkq;
        }
    }

    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](int i, int j) { return A(i, i) > A(j, j); });

    std::vector<double> evals(n);
    Matrix V_sorted(n, n);
    for (int j = 0; j < n; ++j) {
        evals[j] = A(idx[j], idx[j]);
        for (int i = 0; i < n; ++i) {
            V_sorted(i, j) = V(i, idx[j]);
        }
    }
    return {evals, V_sorted};
}

struct WhiteningResult {
    Matrix X_white;          // n x d_pca, zero-mean columns, (1/n) X^T X = I
    Matrix X_std;            // n x d_orig, standardized columns
    Matrix recovery_W;       // d_orig x d_pca, such that X_std * recovery_W == X_white
    std::vector<double> all_evals;
    double explained_var_pct = 0.0;
};

// Matches legacy/analysis/DataAnalysis.java::whitening by default (column standardization):
// 0) optional gene-wise (row) mean-centering when row_center=true (recommended for uncentered
//    raw expression matrices such as log2(TPM+1) or RMA intensities)
// 1) standardize columns of X across genes
// 2) PCA top d_pca eigenvectors of (1/n) X_std^T X_std
// 3) standardize columns of projected matrix so (1/n) X_white^T X_white = I
inline WhiteningResult pca_whiten(const Matrix& raw_X, int d_pca, bool row_center = false) {
    int n = raw_X.rows;
    int d0 = raw_X.cols;
    if (d_pca < 1) throw std::invalid_argument("d_pca must be >= 1");
    if (d_pca > d0) d_pca = d0;

    Matrix work = raw_X;
    if (row_center) {
        for (int i = 0; i < n; ++i) {
            double rmean = 0.0;
            for (int j = 0; j < d0; ++j) rmean += work(i, j);
            rmean /= d0;
            for (int j = 0; j < d0; ++j) work(i, j) -= rmean;
        }
    }

    WhiteningResult res;
    res.X_std = Matrix(n, d0);
    for (int j = 0; j < d0; ++j) {
        double mean = 0.0;
        for (int i = 0; i < n; ++i) mean += work(i, j);
        mean /= n;
        double var = 0.0;
        for (int i = 0; i < n; ++i) {
            double diff = work(i, j) - mean;
            res.X_std(i, j) = diff;
            var += diff * diff;
        }
        double sd = std::sqrt(var / n);
        if (sd < 1e-15) sd = 1.0;
        for (int i = 0; i < n; ++i) res.X_std(i, j) /= sd;
    }

    Matrix cov(d0, d0, 0.0);
    for (int i = 0; i < n; ++i) {
        const double* r = res.X_std.row_ptr(i);
        for (int c1 = 0; c1 < d0; ++c1) {
            for (int c2 = c1; c2 < d0; ++c2) {
                cov(c1, c2) += r[c1] * r[c2];
            }
        }
    }
    for (int c1 = 0; c1 < d0; ++c1) {
        for (int c2 = c1; c2 < d0; ++c2) {
            cov(c1, c2) /= n;
            cov(c2, c1) = cov(c1, c2);
        }
    }

    auto [evals, evecs] = symmetric_eigen_desc(cov);
    res.all_evals = evals;
    double tot = 0.0, kept = 0.0;
    for (int j = 0; j < d0; ++j) {
        double ev = std::max(0.0, evals[j]);
        tot += ev;
        if (j < d_pca) kept += ev;
    }
    res.explained_var_pct = (tot > 0.0) ? (100.0 * kept / tot) : 100.0;

    Matrix V_top(d0, d_pca);
    for (int i = 0; i < d0; ++i)
        for (int j = 0; j < d_pca; ++j)
            V_top(i, j) = evecs(i, j);

    Matrix Xp = matmul(res.X_std, V_top);
    res.X_white = Matrix(n, d_pca);
    res.recovery_W = Matrix(d0, d_pca);
    for (int j = 0; j < d_pca; ++j) {
        double mean = 0.0;
        for (int i = 0; i < n; ++i) mean += Xp(i, j);
        mean /= n;
        double var = 0.0;
        for (int i = 0; i < n; ++i) {
            double diff = Xp(i, j) - mean;
            res.X_white(i, j) = diff;
            var += diff * diff;
        }
        double sd = std::sqrt(var / n);
        if (sd < 1e-15) sd = 1.0;
        for (int i = 0; i < n; ++i) res.X_white(i, j) /= sd;
        for (int i = 0; i < d0; ++i) res.recovery_W(i, j) = V_top(i, j) / sd;
    }
    return res;
}

// Build an orthonormal d x d matrix Q whose column 0 is +/- dir/||dir||_2,
// via Householder reflection (exact, symmetric, O(d^2)).
// Columns 1..d-1 of Q form an orthonormal basis of dir^\perp.
inline Matrix build_deflation_basis(const std::vector<double>& dir) {
    int d = static_cast<int>(dir.size());
    double nrm = vec_norm2(dir);
    std::vector<double> u(d);
    for (int i = 0; i < d; ++i) u[i] = dir[i] / nrm;

    // Householder reflection H mapping e_0 -> +/- u:
    // choose sign to avoid cancellation: v = u - s * e_0 where s = -sign(u[0])
    double s = (u[0] >= 0.0) ? -1.0 : 1.0;
    std::vector<double> v = u;
    v[0] -= s;
    double v2 = vec_dot(v, v);
    Matrix Q(d, d, 0.0);
    for (int i = 0; i < d; ++i) Q(i, i) = 1.0;
    if (v2 > 1e-30) {
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j)
                Q(i, j) -= 2.0 * v[i] * v[j] / v2;
    }
    // Flip column 0 if needed so col 0 == +u
    double dot0 = 0.0;
    for (int i = 0; i < d; ++i) dot0 += Q(i, 0) * u[i];
    if (dot0 < 0.0) {
        for (int i = 0; i < d; ++i) Q(i, 0) = -Q(i, 0);
    }
    return Q;
}

// Corrected orthogonal deflation:
// Given X (n x d) and unit direction u in R^d, returns:
//   - X_next = X * Q[:, 1:]  (n x (d-1))  [FIXES the Q vs Q^T bug in RealMain.kt!]
//   - Q_sub  = Q[:, 1:]      (d x (d-1))  so any vector b in R^{d-1} lifts back to Q_sub * b in R^d
inline std::pair<Matrix, Matrix> deflate_orthogonal(const Matrix& X, const std::vector<double>& dir) {
    int d = X.cols;
    Matrix Q = build_deflation_basis(dir);
    Matrix Q_sub(d, d - 1);
    for (int i = 0; i < d; ++i)
        for (int j = 0; j < d - 1; ++j)
            Q_sub(i, j) = Q(i, j + 1);
    Matrix X_next = matmul(X, Q_sub);
    return {X_next, Q_sub};
}

} // namespace ica
