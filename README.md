# ICA-BnB: Exact Spatial Branch-and-Bound for Graph-Regularized ICA

> **Quick 2-Minute Overview:** See [`README_short.md`](README_short.md).  
> **Full Typeset Mathematical Write-Up (LaTeX):** See [`docs/report.tex`](docs/report.tex) (compiles cleanly with `pdflatex` or [Overleaf](https://www.overleaf.com), or run `make pdf` if `pdflatex` is installed). This README uses plain Unicode notation so it renders cleanly in every IDE and Markdown viewer without MathJax/LaTeX glitches.

**ICA-BnB** (successor to `ICA_MIQP`) is a self-contained, zero-CPLEX **C++20 + OpenMP** exact solver for **graph-regularized Independent Component Analysis** in Active Module Identification, accompanied by a **zero-shared-code proof-certificate verifier**, a **swappable SCIP 10 / IBM CPLEX Step-4 refiner**, and a **head-to-head benchmark against exact BioNet, NetClust, and FastICA**.

It computes **both**:
1. **Phase 1 — Provably Sequentially Optimal** active modules over the unit sphere `S^(d-1)` with exact orthogonal Householder deflation (`X_next = X * Q[:, 1:]`), certifying global optimality on each component in sequence.
2. **Phase 2 — Provably Jointly Optimal** orthogonal decompositions over the orthogonal group `O(d)` (equivalently the rotation group `SO(d)`, since `F(-u) = F(u)`) via surjective Givens coordinates, maximizing `sum_{k=0}^{d-1} F(R e_k)` simultaneously.

---

## 1. Problem Formulation

Given:
- A gene expression matrix `X_raw ∈ ℝ^(n × d_0)` (`n` genes, `d_0` samples), column-standardized (with optional gene-wise row centering via `row_center=1` for uncentered raw expression matrices such as `log2(TPM+1)`) and PCA-whitened to `X ∈ ℝ^(n × d)` (`(1/n) X^T X = I_d`, with exact linear recovery matrix `W_rec ∈ ℝ^(d_0 × d)` back to the original `d_0`-dimensional sample space),
- An undirected molecular interaction graph (interactome) `G = (V, E)` with `|V| = n` (connected or disconnected).

Each unit direction `u ∈ S^(d-1)` uniquely defines:
- `L1`-normalized unmixing vector `a(u) = (n / ||X u||_1) * u` (so `||X a||_1 = n`). Because `(1/n) X^T X = I_d` implies `||X u||_2 = sqrt(n)` is constant on `S^(d-1)`, maximizing `||a(u)||_2^2 = (n / ||X u||_1)^2` is equivalent to minimizing `||X u||_1 / ||X u||_2` — the classic super-Gaussian `L2/L1` sparsity projection-pursuit contrast, tailored to sparse active modules.
- Signed gene loading profiles `p = X a = f - g`, where `f = max(p, 0)` (up-regulated tail) and `g = max(-p, 0)` (down-regulated tail),
- Continuous **connected superlevel profiles** `q, t ∈ C(G)` (a **non-convex** positively homogeneous cone), where every **non-empty** superlevel set `{v ∈ V : q_v ≥ τ}` (`τ > 0`) induces a connected subgraph of `G`.

The single-component objective (with regularization parameter `λ > n`, default `λ = 10n`, ensuring `F(u) > 0` for all `u ∈ S^(d-1)` and every graph `G`) is:

```text
F(u) = λ * ||a(u)||_2^2  -  min_{q ∈ C(G)} ||f(u) - q||_2^2  -  min_{t ∈ C(G)} ||g(u) - t||_2^2
```

- **Sequential Problem:** Iteratively maximize `F_k(w) := F(L_k w)` over `w ∈ S^(d-k-1)` inside the deflated orthonormal basis `L_k ∈ ℝ^(d × (d-k))` orthogonal to `u_0*, ..., u_{k-1}*`.
- **Joint Problem:** Simultaneously find an orthogonal frame `R = [u_0, ..., u_{d-1}] ∈ O(d)` maximizing `sum_{k=0}^{d-1} F(R e_k)` (identical to maximizing over `SO(d)` since `F(-u) = F(u)`).

---

## 2. How Can an NP-Hard Problem Be Certified in Seconds?

> **Core Intuition (Before the Math):** First, a fast heuristic finds a strong **real, connected** solution upfront (using the graph) — this sets our *"score to beat"* (`GLB`). Next, we partition the low-dimensional space of candidate ICA directions into boxes and eliminate provably suboptimal regions using a **two-stage filter**:
> 1. *Cheap graph-free ceiling first:* Even assuming zero graph-connectivity penalty, what is the highest pure-ICA score possible anywhere inside this box? If that optimistic ceiling is already below our score to beat, discard the entire box immediately (eliminating most of the search space in microseconds).
> 2. *Guaranteed graph-connectivity penalty second:* Only on boxes that survive, compute a provable minimum graph error every direction in that box must pay (via a fast dual algorithm, no MIP solver) and subtract it from the ceiling; discard the box if it now drops below our score to beat.
>
> Surviving boxes are split into smaller boxes (making bounds tighter and evaluating box centers to raise our score to beat when possible) until even the single most optimistic remaining box anywhere in the space is within **2%** of our best real connected solution. At that point, we have a mathematical proof that no hidden direction anywhere can beat our answer by more than 2%.

The classical monolithic MIQP formulation of ICA-Graph (with `n` sign-split binaries `α_i ∈ {0,1}` and `4|E| + 2n` rooted-arborescence binaries for connectivity) has `> 50,000` binary variables on GSE29406 and times out after days in commercial solvers. **We do not refute P ≠ NP** — instead, we exploit **low intrinsic PCA dimension (`d`)** and **weak-duality decoupling**:

1. **Branch in `O(d²)` Angle Space, Never on `O(n + |E|)` Graph Binaries (Zaslavsky's Geometry):**
   `n` hyperplanes `{u : x_i · u = 0}` in `ℝ^d` induce at most `O(n^(d-1))` sign chambers — so pure `L1`-ICA (and our Step 1–3 relaxed B&B up to the ~1.4%–2.0% primal-dual relaxation floor) scales polynomially in `n` for fixed `d` (while exact `ε → 0` graph-projection tightening in Step 4 remains NP-hard in `n` even at `d = 1`). We branch exclusively over hypercube faces covering `S^(d-1)` (sequential, `d - 1` free coordinates) or surjective value-ordered Givens coordinates `[-π/2, π/2]^M` where `M = d(d-1)/2` (joint, eliminating all `d!` column permutations and `2^d` sign flips losslessly).
2. **Exact Spherical-Cap & Geodesic-Ball Bounds with Second-Order `O(ρ²)` Pure-ICA Convergence (Step 2, microseconds):**
   For any unit vector `u ∈ S^(d-1)` inside a spherical cap `||u - u_c||_2 = r ≤ ρ` (`||u_c||_2 = 1`), writing `u_⊥ := u - (u · u_c) u_c` (`||u_⊥||_2 ≤ ρ`) gives the exact identity:
   ```text
   v · u = v_∥ * (1 - r² / 2) + v_⊥ · u_⊥     (r ≤ ρ)
   ```
   This yields `O(ρ)` per-gene interval enclosures `[f_lo(B), f_hi(B)]`, `[g_lo(B), g_hi(B)]` (with `O(ρ²)` relaxation excess and outward floating-point rounding pads). Aggregating all sign-definite rows into a single vector `c = sum_{r_lo ≥ 0} x_i - sum_{r_hi ≤ 0} x_i` and lower-bounding `c · u` over the cap gives `L1_lo(B)` and a microsecond pure-ICA upper bound `UB_ICA(B) = λ * (n / L1_lo(B))²` whose gap near a smooth interior maximizer `u* = ±c/||c||_2` shrinks as `O(ρ²)` (since `||c_⊥(u_c)||_2 = O(ρ)`). For Joint `O(d)`, exact centered geodesic column balls `||(G_{p,q}(a) - G_{p,q}(b)) w||_2 = 2 |sin((a-b)/2)| * sqrt(w_p² + w_q²)` eliminate interval wrapping, and on the value-ordered sector `{θ ∈ B : F(u_0(θ)) ≥ ... ≥ F(u_{d-1}(θ))}`, the **Monotone-Chain bound** (`sum_k F(u_k) ≤ sum_k min_{0 ≤ j ≤ k} UB_j(B)`) prunes higher-order `SO(d-1)` fibers before subdividing them.
3. **Zero-MIP Layer-Cake + Unrooted Multi-Hop Goemans-Williamson Moat-Packing Dual (Step 3, ~1 ms):**
   Whenever a box survives Step 2, we lower-bound the intractable NP-hard graph error `min_{u ∈ B, q ∈ C(G)} ||f(u) - q||_2^2` via the exact Layer-Cake integral identity over `K` thresholds `0 = τ_0 < τ_1 < ... < τ_K`:
   ```text
   ||f - q||_2^2  ≥  2 * sum_{j=0}^{K-1} (τ_{j+1} - τ_j) * LB_GW( (f_lo - τ_{j+1})+, (τ_j - f_hi)+ )
   ```
   Each threshold slice is an unrooted **Node-Weighted Prize-Collecting Steiner Tree (NW-PCST)** problem. Growing disjoint dual moats `y_C` around active prize-positive components packed into vertex penalties `(τ_j - f_hi)+` and subtracting the heaviest laminar moat chain (`LB_GW = sum_C y_C - max_{v ∈ V} sum_{C ∋ v} y_C`, required because unrooted connected `S_τ` can sit strictly inside one moat chain) yields a **100% mathematically sound weak-duality lower bound** in `O(K R (n + |E|))` time (`R ≤ 48` rounds) without calling any MIP solver.
4. **Fast Exact-Connectivity Primal (Upper Bound on Graph Error):**
   At each box center, we build a dual-weight Maximum Spanning Forest and run small-to-large **Tree Pool-Adjacent-Violators (Tree-PAV)** isotonic regression in `O(|E| log n + n log² n)` time, returning strictly feasible `q, t ∈ C(G)` (verified on every output by exact superlevel connectivity checks).

---

## 3. Exact Meaning of the ≤ 2% Optimality Guarantee & Honest Caveats

1. **Exact Theorem Certified:**
   - **Sequential (`results/*_seq_cert.json`):** For each component `k` in the PCA-whitened `d`-dimensional subspace `X ∈ ℝ^(n × d)`, our returned feasible solution `(u_k, q_k, t_k)` satisfies:
     ```text
     GLB_k  ≤  max_{w ∈ S^(d-k-1)} F_k(w)  ≤  GUB_k  ≤  (1 + ε) * GLB_k     (ε ≤ 0.02)
     ```
   - **Joint (`results/*_joint_cert.json`):** Over the **entire** orthogonal frame group `O(d)` (equivalently `SO(d)`) in whitened `d`-dimensional PCA space:
     ```text
     GLB_joint  ≤  max_{R ∈ O(d)} sum_{k=0}^{d-1} F(R e_k)  ≤  GUB_joint  ≤  (1 + ε) * GLB_joint     (ε ≤ 0.02 for d = 3)
     ```
2. **Why Does the Zero-MIP Solver Stop Around `1.4%–2.0%`?**
   Even as a spatial box shrinks to a point (`ρ → 0`), Tree-PAV (primal) and Layer-Cake GW moat packing (dual, capturing ~54% of graph error on average) retain a small residual gap on the graph projection term. At `λ = 10n`, graph error is ~2.4% of the ICA term, creating an irreducible **~1.2%–1.5% zero-MIP floor**.
   - **Closing the gap below 1.4%:** Our swappable **Step-4 Exact Refiner** (`scripts/step4_exact_refiner.py` and `src/exact_miqp_backend.hpp`, supporting both **SCIP 10.0** and **IBM CPLEX**) solves exact contracted Layer-Cake MWCS MILPs on the dual side and an exact `L`-level nested 0–1 **MILP reformulation** of the discrete-level convex MIQP (telescoped from `θ_0 = 0`) + 1D shell PAV polish on the primal side, tightening `a2_test_05` Component 3 from **`1.245% -> 0.221%`** and Component 2 from **`1.395% -> 0.780%`**.
3. **Dependence on `λ` (Positivity Threshold `λ > n` & Verified Ablation):**
   Because `||X u||_2^2 = n` on `S^(d-1)` and `C(G)` is positively homogeneous, the sum of the two unscaled graph errors is at most `n`, so `λ > n` guarantees `F(u) > 0` everywhere (preserving sparse super-Gaussian pursuit and well-defined relative gaps). Lowering `λ` to `0.5n–1n` increases the zero-MIP gap (requiring Step-4 SCIP/CPLEX to close) and can allow negative objective values on severely misaligned graphs, **while biological accuracy on GSE29406 stays virtually invariant across a 100× sweep of `λ`** (Section 6).
4. **Dependence on `d_pca` (Step 1–3 Relaxed B&B Polynomial in `n`, Exponential in `d`):**
   Our Step 1–3 relaxed B&B scales cleanly in graph size `n` (certifying a 9,169-gene / 314,235-edge interactome in 18.8s) and certifies sequential optima up to **`d_pca = 5`** (97.1% variance on GSE29406, 27.9s) and full joint `O(3)` in 37.9s, while exact `ε → 0` tightening (Step 4) remains worst-case exponential in `n` (graph projection is NP-hard even at `d = 1`) and angle branching hits the curse of dimensionality for unreduced `d ≥ 8` or joint `O(4)` (6 Givens angles: 23.7% gap at 60s).

---

## 4. Independent Proof-Carrying Verification (Zero Shared Code)

To eliminate any risk of a silent bug in the C++ bounds or space partitioning, the solver exports its complete terminal B&B partition (`results/*_cert.json`). The standalone Python auditor [`scripts/verify_certificate.py`](scripts/verify_certificate.py) shares **zero code** with the C++ solver and independently checks from the raw `.mtx` and `.graph` files:
1. **PCA Whitening & Deflation Validity:** `max |(1/n) X_white^T X_white - I| < 1e-12`, exact top-`d_pca` eigenspace match, and exact orthogonal complement (`L^T L = I`, `L^T u_prev = 0`).
2. **Exact Disjoint Space Tiling (0 holes, 0 overlaps):** Recursive guillotine-hyperplane decomposition + volume conservation over all `d` hypercube faces covering `S^(d-1)` or the full surjective Givens domain `[-π/2, π/2]^M`.
3. **100%-Leaf Bound & Weak-Duality Audit:** Independently recomputes Step-2 bounds on 100% of leaves AND Step-3 Layer-Cake GW moat duals (explicitly asserting every vertex-capacity and cluster-prize inequality on every bin) to `1e-6` relative tolerance.

| Exported Certificate Audited | Leaves Audited (Step-2 + Step-3) | Space Tiling | Violations (`1e-6` tol) | Audit Verdict |
| :--- | :---: | :---: | :---: | :---: |
| `results/a2_test_05_d3_seq_cert.json` | **257 / 257** (164 + 93) | Exact (0 holes / 0 overlaps) | 0 | **100% PASS** (0.41s) |
| `results/a2_test_05_d3_joint_cert.json` | **11,045 / 11,045** (8,482 + 2,563) | Exact `[-π/2, π/2]³` | 0 | **100% PASS** (13.56s) |
| `results/real_test_new_d3_seq_cert.json` | **292 / 292** (175 + 117) | Exact (0 holes / 0 overlaps) | 0 | **100% PASS** (5.36s) |
| `results/real_test_new_d4_seq_cert.json` | **3,552 / 3,552** (2,240 + 1,312) | Exact (0 holes / 0 overlaps) | 0 | **100% PASS** (26.06s) |
| `results/real_test_new_d3_joint_cert.json` | **22,490 / 22,490** (14,376 + 8,114) | Exact `[-π/2, π/2]³` | 0 | **100% PASS** (520.27s) |

---

## 5. Verified Solver & Benchmark Results (32-Core CPU, Zero CPLEX)

### 5.1 Sequential vs. Joint Global Certification
All solutions passed `scripts/verify_and_eval.py` (`max |U^T U - I| <= 1.3e-15`, `L1_err <= 5.5e-11`, exact objective match, `q_connected = True`, `t_connected = True`):

| Dataset | `n` / `E` | `d_pca` (Var%) | Mode | Total Obj (GLB) | Certified Gap | Time | Best Biological ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `a2_test_05` | 250 / 455 | 3 (69.0%) | **Sequential** | `15,484.75` | **≤ 1.50%** (all 3) | **0.17s** | Mod 1–4: `0.796 / 0.824 / 0.824 / 0.819` |
| `a2_test_05` | 250 / 455 | 3 (69.0%) | **Joint SO(3)** | **`15,512.21`** | **1.500% global** | **1.38s** | Mod 1–4: `0.764 / 0.815 / 0.816 / 0.823` |
| `a2_test_05` | 250 / 455 | 4 (77.0%) | **Sequential** | `19,434.59` | **≤ 1.50%** (all 4) | **0.48s** | Mod 1–4: `0.796 / 0.810 / 0.824 / 0.795` |
| `a2_test_05` | 250 / 455 | 4 (77.0%) | **Joint SO(4)** | **`19,576.76`** | 22.78% (45s cap) | 45.0s | Mod 1–4: `0.765 / 0.808 / 0.817 / 0.799` |
| `real_test_new` | 2,535 / 11,720 | 3 (93.1%) | **Sequential** | `176,690.83` | **≤ 2.00%** (all 3) | **1.30s** | **Hypoxia: `0.7480`** |
| `real_test_new` | 2,535 / 11,720 | 3 (93.1%) | **Joint SO(3)** | **`177,515.30`** | **2.000% global** | **37.92s** | **Hypoxia: `0.7573`** |
| `real_test_new` | 2,535 / 11,720 | 4 (95.4%) | **Sequential** | `223,382.33` | **≤ 2.00%** (all 4) | **5.12s** | **Hypoxia: `0.7413`** |
| `real_test_new` | 2,535 / 11,720 | 4 (95.4%) | **Joint SO(4)** | **`224,120.04`** | 23.72% (60s cap) | 60.0s | **Hypoxia: `0.7550`** |
| `real_test_05` | 9,169 / 314,235 | 3 (92.2%) | **Sequential** | `603,773.62` | **≤ 1.98%** (all 3) | **18.84s** | **Hypoxia: `0.6998`** |

On every dataset, **joint `SO(d)` optimization strictly beats provably optimal sequential deflation** (`+27.5` to `+824.5` objective) and improves real GSE29406 Hypoxia AUC (`0.7480 -> 0.7573`).

### 5.2 Head-to-Head vs. Exact BioNet (0.00% MIP Gap in SCIP 10.0), NetClust & FastICA
Reproduced by `make benchmark` ([`scripts/benchmark_bionet.py`](scripts/benchmark_bionet.py) → `results/bionet_benchmark.json`). BioNet implements exact Beta-Uniform Mixture MLE (`fit_bum_model`), `fdrThreshold`, `scoreNodes`, and exact `heinz`/MWCS solved to **0.00% gap** in SCIP 10.0.

**Real GSE29406 Hypoxia** (`data/real/real_test_new.*`, 2×2 factorial design: Control, Acidosis, Hypoxia, Hypoxia+Acidosis × 3 replicates = 12 samples; 93 `HALLMARK_HYPOXIA` genes in graph):

| Method | Supervision | Connected? | Score AUC | Best Connected Module |
| :--- | :--- | :---: | :---: | :--- |
| **BioNet** (`Hypoxia vs Control`, two-sided 3v3, FDR `1e-5` / `1e-4`) | Labels (6 samples) | Yes | `0.7216` | 14/93 in `S=75` (F1 **0.167**, `p = 2.7e-7`) / 43/93 in `S=430` (F1 **0.164**, `p = 1.9e-11`) |
| **BioNet** (`Hypoxia vs Control`, one-sided UP 3v3, FDR `1e-3`) | Labels + UP (6 samples) | Yes | `0.7421` | 47/93 in `S=318` (F1 **0.229**, `p = 7.9e-20`) |
| **BioNet** (`1-way ANOVA`, FDR `1e-7`) | Replicate groups (12) | Yes | `0.7258` | 42/93 in `S=345` (F1 **0.192**, `p = 3.5e-14`) |
| **BioNet** (`2×2 Factorial OLS`, one-sided UP, FDR `1e-5`) | Full 2×2 design + UP (12) | Yes | `0.7505` | **40/93 in `S=159` (F1 0.317, `p = 1.3e-25`)** |
| **BioNet** (`2×2 Factorial limma-mod`, one-sided UP, FDR `1e-5`) | Full 2×2 design + UP (12) | Yes | `0.7538` | 47/93 in `S=277` (F1 **0.254**, `p = 1.6e-22`) |
| **FastICA** (top-100 genes) | Unsupervised | **No** *(81 pieces)* | `0.7448` | 37/93 in `S=100` (F1 0.383 — *disconnected, largest piece = 11*) |
| **Ours — Exact Joint SO(3) (2.0% cert)** | **Unsupervised** | **Yes (1 piece)** | **`0.7573`** | **30/93 in `S=100` (F1 0.311, `p = 2.7e-21`)**; **41/93 in `S=150` (F1 0.337, `p = 6.5e-28`)** |

*Why two-sided BioNet trailed FastICA—and what the fair 2×2 comparison shows:* Standard two-sided BioNet assigns high positive scores to both up- and down-regulated genes (whereas `HALLMARK_HYPOXIA` is an up-regulated gene set and FastICA is signed), and pairwise `C2 vs C0` discards half the samples. When BioNet is given the **full 2×2 factorial design** (`~ Hypoxia + Acidosis + interaction`, 4 parameters, `df = 8`, testing `β_H + 0.5 β_HA` across all 12 samples) and **one-sided UP** p-values, supervised BioNet rises to `AUC 0.7505–0.7538` and `F1 0.317` (properly beating FastICA's `0.7448`). Even against this strongest supervised BioNet, our **100% unsupervised** Joint `SO(3)` solver still matches and slightly exceeds both score AUC (`0.7573` vs `0.7538`) and connected module F1 (`0.337` vs `0.317`) without seeing sample labels, the 2×2 design matrix, or contrast direction. FastICA's disconnected top-100 shatters into **81 separate fragments** (largest component = 11 genes; 75 singletons), reflecting that `HALLMARK_HYPOXIA` itself spans 59 disconnected PPI pieces.

*Biological overlap:* Our unsupervised top-100 captures **12/14 (85.7%)** of BioNet's tight pairwise FDR=`1e-5` hypoxia core (`VEGFA`, `EPAS1`, `EGLN1`, `EGLN3`, `BNIP3L`, `NDRG1`, `IGFBP3`, `PLIN2`, `EGFR`, `FOS`, `RBPJ`, `RRAGD`) while recovering additional canonical hypoxia targets (`P4HA1`, `SERPINE1`, `DDIT4`, `ERO1A`, `PLAUR`, `EP300`, `CREBBP`).

*Evaluation note:* `ICA-BnB` extracts all `2d` connected gene profiles (`q_k, t_k`) **without sample labels**. To benchmark against a single pathway (`HALLMARK_HYPOXIA`), all methods (BioNet FDR thresholds, FastICA components, and our `2d` tails / superlevel sizes) are matched post-hoc against the pathway label.

**Full-Interactome GSE29406 Benchmark** (`data/real/real_test_05.*`, `n=9,169` genes, `|E|=314,235` edges, `231` `HALLMARK_HYPOXIA` + `REACTOME_CELLULAR_RESPONSE_TO_HYPOXIA` genes — `make controls` → `results/reviewer_controls.json`):

| Method | Supervision | Connected? | Score AUC | Best Connected Module |
| :--- | :--- | :---: | :---: | :--- |
| **BioNet** (`Hypoxia vs Control`, two-sided 3v3, FDR `1e-5`) | Labels (6 samples) | Yes | `0.7574` | 55/231 in `S=344` (F1 **0.191**, `p = 1.2e-29`) |
| **BioNet** (`1-way ANOVA`, FDR `1e-9`) | Replicates (12) | Yes | `0.7534` | 39/231 in `S=174` (F1 **0.193**, `p = 1.1e-26`) |
| **BioNet** (`2×2 Factorial OLS`, one-sided UP, FDR `1e-6`) | Full 2×2 + UP (12) | Yes | `0.6741` | 81/231 in `S=320` (F1 **0.294**, `p = 2.0e-61`) |
| **BioNet** (`2×2 Factorial limma-mod`, one-sided UP, FDR `1e-7`) | Full 2×2 + UP (12) | Yes | `0.6794` | 90/231 in `S=366` (F1 **0.302**, `p = 1.0e-67`) |
| **FastICA** (`d=3`, top-150 genes) | Unsupervised | **No** | `0.6821` | 62/231 in `S=150` (F1 0.325, `p = 2.2e-61` — *disconnected*) |
| **Ours — ICA-BnB Seq (`d=3`, `≤ 1.98%` cert, 18.8s)** | **Unsupervised** | **Yes** | **`0.6998`** | **56/231 in `S=100` (F1 0.338, `p = 5.2e-65`)**; **71/231 in `S=150` (F1 0.373, `p = 4.4e-76`)** |

*Why unsigned two-sided BioNet has higher global AUC (`0.757`) yet half the F1 (`0.191` vs. `0.373`):* Unlike `real_test_new` (which contains only 1 proteasome gene), `real_test_05.hyp` brings in **43 Reactome 26S proteasome subunits (`PSMA*/PSMB*/PSMC*/PSMD*`)** that are strongly **down-regulated** in GSE29406 hypoxia. Unsigned two-sided BioNet and ANOVA score up- and down-regulation equally—boosting full-genome AUC (`0.753–0.757`) while flooding their connected modules with unrelated down-regulated genes (`16%` precision, `F1 = 0.191`). Every signed/one-sided method lands at `0.674–0.700` single-tail AUC, where `ICA-BnB` ranks **#1** in both signed AUC (`0.6998`) and connected module recovery (`47.3%–56.0%` precision, `F1 = 0.373`, `p = 4.4e-76`).

**Synthetic 4-Module Overlapping Benchmark** (`data/synthetic/a2_test_05.*`, `n=250`, `|E|=455`, planted sizes `[20, 60, 80, 40]`):

| Method | Supervision | Connected? | Mean AUC (4 Mods) | Per-Module F1 (`M1 / M2 / M3 / M4`) |
| :--- | :--- | :---: | :---: | :--- |
| **NetClust** (best of 3 runs) | Unsupervised | Yes | `0.6715` | `0.385 / 0.465 / 0.607 / 0.531` |
| **BioNet** (3 Supervised Pairwise Contrasts) | Supervised | Yes | `0.7079` | `0.316 / 0.544 / 0.559 / 0.506` |
| **BioNet** (1-way ANOVA) | Supervised | Yes | `0.7182` | `0.189 / 0.575 / 0.599 / 0.449` |
| **FastICA** (no graph) | Unsupervised | **No** | `0.7391` | *disconnected* |
| **Ours — Exact Seq (`d=3`) / Joint SO(3)** | **Unsupervised** | **Yes** | **`0.8156` / `0.8043`** | **`0.500 / 0.644 / 0.730 / 0.625`** |

### 5.3 Methodological Controls: Decoupled Baseline & Hub-Bias Permutation Test (`make controls`)
Reproduced by `make controls` ([`scripts/run_reviewer_controls.py`](scripts/run_reviewer_controls.py) → `results/reviewer_controls.json`):

1. **Decoupled Baseline (`Pure L1-ICA / FastICA + post-hoc MST Tree-PAV`) vs. Coupled `ICA-BnB`:**

| Dataset & Regime | Mean AUC | Connected F1 | Total Graph Err | Angle Shift vs. Pure ICA |
| :--- | :---: | :---: | :---: | :---: |
| `a2_test_05` — FastICA + post-hoc Tree-PAV | `0.8090` | `0.6157` | — | — |
| `a2_test_05` — Pure `L1`-ICA (Joint) + post-hoc Tree-PAV | `0.8034` | `0.6168` | `363.7` | `0.00°` |
| `a2_test_05` — Coupled `ICA-BnB` (`λ = 10n`, Seq / Joint) | `0.8156 / 0.8043` | `0.6247 / 0.6138` | `357.3 / 357.1` | `0.19° / 0.39°` |
| `a2_test_05` — Coupled `ICA-BnB` (`λ = 2n`, Joint) | **`0.8160`** | `0.6198` | `352.6` | `1.13°` (max `1.55°`) |
| `a2_test_05` — Coupled `ICA-BnB` (`λ = 0.5n`, Joint) | `0.8117` | `0.6066` | **`335.3`** | `9.98°` (max `12.44°`) |
| `GSE29406` — FastICA + post-hoc Tree-PAV | `0.7537` | `0.340` (`S=150`) | — | — |
| `GSE29406` — Pure `L1`-ICA (Joint) + post-hoc Tree-PAV | `0.7594` | `0.337` (`S=150`) | `4,439.4` | `0.00°` |
| `GSE29406` — Coupled `ICA-BnB` (`λ = 10n`, Joint) | `0.7573` | `0.337` (`S=150`) | `4,423.4` | `0.34°` (max `0.44°`) |
| `GSE29406` — Coupled `ICA-BnB` (`λ = 1n`, Joint) | `0.7498` | `0.296` (`S=150`) | `4,343.1` | `6.37°` (max `7.80°`) |

*Honest takeaway:* At `λ = 10n`, the graph term shifts `u` by `< 1°`, meaning most of the biological gain over raw FastICA comes from **exact Tree-PAV connected superlevel projection + exact `L2/L1` joint unmixing**. At stronger coupling (`λ = 0.5n–2n`), the graph actively rotates `u` by `1°–12.4°` to reduce network misalignment (improving `a2_test_05` Joint AUC from `0.8034 → 0.8160`).

2. **Hub-Bias Control (Lazareva et al., *Genome Biology* 2021) — 30 Degree-Preserving Rewired PPIs (`GSE29406`):**
   Each permutation performs `6|E|` Maslov–Sneppen double-edge swaps, preserving every gene's **exact PPI degree** while reducing edge overlap with the real PPI to `2.7%` (`313 / 11,720`). All 30 rewired graphs were solved in **Sequential (`d=3`) mode** for a matched Seq-vs.-Seq null distribution:
   - **Total Graph Error (Seq vs. Seq):** Real PPI = **`4,331.7`** vs. Rewired = `4,468.3 ± 109.7` (`z = -1.25`)
   - **Hypoxia ROC-AUC (Seq vs. Seq):** Real PPI = **`0.7480`** vs. Rewired = `0.7302 ± 0.0095` (`z = +1.87`; Joint `SO(3)` on real PPI reaches `0.7573`)
   - **Connected Top-150 F1 (Seq vs. Seq):** Real PPI = **`0.3292`** vs. Rewired = `0.2874 ± 0.0204` (`z = +2.04`; Joint `SO(3)` on real PPI reaches `0.3374`)

   This confirms that `ICA-BnB`'s enrichment is **not** purely a PPI hub-degree artifact—true biological edges outperform degree-matched random networks across graph alignment, AUC, and module F1.

---

## 6. Parameter Sensitivity Ablations & Step-4 Exact Refinement

### 6.1 `λ`-Sensitivity & `d_pca`-Sensitivity (`make ablations` → `results/ablations.json`)

| `λ / n` (`real_test_new`, `d=3` seq) | Graph Err / ICA Term | Hypoxia AUC | Connected Module (`S ≈ 100`) | Max Zero-MIP Gap | Runtime |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.5` | `44.26%` | `0.7404` | 30/93 hits (F1 0.311, `p = 2.7e-21`) | `58.08%` | 50.5s |
| `1.0` | `23.55%` | `0.7437` | 28/93 hits (F1 0.289, `p = 8.4e-19`) | `21.15%` | 50.5s |
| `2.0` | `11.78%` | `0.7480` | 28/93 hits (F1 0.289, `p = 8.4e-19`) | `8.92%` | 50.4s |
| `5.0` | `4.72%` | `0.7436` | 28/93 hits (F1 0.289, `p = 8.4e-19`) | `3.26%` | 37.9s |
| **`10.0`** *(default)* | **`2.36%`** | **`0.7480`** | **28/93 hits (F1 0.292, `p = 4.6e-19`)** | **`2.00%`** | **1.39s** |
| `25.0` | `0.94%` | `0.7475` | 29/93 hits (F1 0.299, `p = 5.8e-20`) | `2.00%` | 1.28s |
| `50.0` | `0.47%` | `0.7480` | 28/93 hits (F1 0.292, `p = 4.6e-19`) | `1.96%` | 1.14s |

| `d_pca` (`real_test_new`, `λ = 10n` seq) | Explained Var% | Hypoxia AUC | Connected Module (`S ≈ 100`) | Max Zero-MIP Gap | Runtime |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `2` | `78.88%` | `0.7501` | 27/93 hits (F1 0.281, `p = 6.5e-18`) | `1.87%` | **0.46s** |
| `3` | `93.14%` | `0.7480` | 28/93 hits (F1 0.292, `p = 4.6e-19`) | `2.00%` | **1.30s** |
| `4` | `95.44%` | `0.7413` | 28/93 hits (F1 0.290, `p = 6.3e-19`) | `2.00%` | **5.12s** |
| **`5`** | **`97.05%`** | **`0.7530`** | **29/93 hits (F1 0.300, `p = 4.2e-20`)** | **`2.00%`** | **27.89s** |

### 6.2 Swappable Step-4 Exact SCIP / CPLEX Tightening (`make step4`)
Verified live with open-source **SCIP 10.0** via [`scripts/step4_exact_refiner.py`](scripts/step4_exact_refiner.py) (`results/step4_a2_d3_scip.json`, `results/step4_real_d3_scip.json`):
- **`a2_test_05` (`d=3`):** Comp 1 (`sub_dim=3`): `1.500% -> 1.380%`; Comp 2 (`sub_dim=2`): **`1.395% -> 0.780%`** (Primal GLB `+8.64`, Dual GUB `-25.08`); Comp 3 (`sub_dim=1`, fixed 1D direction): **`1.245% -> 0.221%`** (Primal GLB `+12.88`, Dual GUB `-28.24`).
- **`real_test_new` (`d=3`, 0.4s/bin cap):** Comp 1 (`sub_dim=3`): `1.997% -> 1.962%`; Comp 2 (`sub_dim=2`): **`1.843% -> 1.546%`**; Comp 3 (`sub_dim=1`): `1.386%` (at 0.4s/bin, full-graph MST + Tree-PAV matches the 400-node restricted MILP primal).

---

## 7. Repository Structure

```text
.
├── Makefile                      # Unified build, test, run, verify, benchmark, controls, pdf & ablation targets
├── requirements.txt              # Python dependencies (numpy, scipy, pyscipopt; optional cplex)
├── docs/
│   └── report.tex                # Publication-grade LaTeX mathematical write-up (pdflatex / Overleaf ready)
├── src/
│   ├── linalg.hpp                # Column standardization (+ optional row centering), Jacobi PCA whitening, Householder deflation
│   ├── graph_bound.hpp           # Multi-component MST + Tree-PAV primal & unrooted Layer-Cake GW moat-packing dual
│   ├── sequential_solver.hpp     # O(rho^2) spherical-cap bounds & parallel Spatial B&B over S^(d-1)
│   ├── joint_solver.hpp          # Value-ordered surjective Givens O(d) solver & Monotone-Chain pruning
│   ├── exact_miqp_backend.hpp    # Reusable C++ Step-4 exact backend header (SCIP / CPLEX C API, tested in test_soundness)
│   ├── main.cpp                  # CLI runner exporting primal JSON + full B&B proof certificates
│   └── test_soundness.cpp        # Automated 6-part mathematical soundness test suite
├── scripts/
│   ├── verify_and_eval.py        # Independent primal feasibility, orthogonality & ROC-AUC checker
│   ├── verify_certificate.py     # Zero-shared-code 100%-leaf global optimality proof auditor
│   ├── benchmark_bionet.py       # Head-to-head exact BioNet (SCIP 0.00% gap) vs NetClust vs FastICA vs Ours
│   ├── run_reviewer_controls.py  # Decoupled baseline, 30-rewire hub-bias control & full-interactome real_test_05 benchmark
│   ├── step4_exact_refiner.py    # Swappable Python Step-4 refiner (--backend scip | --backend cplex)
│   └── run_ablations.py          # lambda & d_pca sensitivity ablation suite
├── data/
│   ├── synthetic/                # a2_test_05 (.mtx, .graph, .ans, .fast_ica, .netclust_{1,2,3}_ans)
│   └── real/                     # GSE29406 real_test_new & full-interactome real_test_05 (.mtx, .graph, .hyp)
└── results/                      # Pre-computed verified primal solutions, proof certificates, benchmarks & controls
```

---

## 8. Quickstart & How to Run

### Prerequisites
- **C++20 compiler with OpenMP** (`g++ >= 11` or `clang++`) — **zero external libraries required** for the core solver and soundness tests.
- **Python 3.10+** for independent verification, BioNet benchmarks, controls, and Step-4 SCIP/CPLEX refinement:
  ```bash
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
  ```

### Build & Run via `make`
```bash
# 1. Build C++20 solver & run all 6 mathematical soundness tests (~10s)
make test

# 2. Run Sequential + Joint SO(3) on synthetic (a2_test_05, ~2s) and real GSE29406 (~40s)
make run-synthetic
make run-real

# 3. Independently verify primal feasibility, ROC-AUC, and sequential proof certificates (~5s)
make verify

# 4. (Optional) Exhaustively audit 100% of joint SO(3) proof leaves (11,045 + 22,490 leaves, ~9 min)
make verify-joint

# 5. Reproduce head-to-head BioNet (exact SCIP) vs FastICA vs NetClust vs Ours (~22s)
make benchmark

# 6. Reproduce decoupled baseline, 30-rewire hub-bias control & full-interactome real_test_05 (~3 min)
make controls

# 7. Reproduce Step-4 exact gap tightening with SCIP 10.0 (or swap to IBM CPLEX via STEP4_BACKEND=cplex)
make step4
# make step4 STEP4_BACKEND=cplex

# 8. Reproduce lambda & d_pca sensitivity ablations
make ablations

# 9. Compile LaTeX technical report to docs/report.pdf (requires pdflatex)
make pdf
```

### Direct CLI Usage & Swapping SCIP ↔ CPLEX
```bash
# Solver CLI signature:
# ./build/ica_bnb <name> <mtx> <graph> [d_pca=4] [mode=both|seq|joint] \
#                 [target_gap=0.02] [time_limit_sec=60] [out_prefix=results/out] \
#                 [lambda_mult=10.0] [row_center=0|1]

./build/ica_bnb real_test_new \
  data/real/real_test_new.mtx data/real/real_test_new.graph \
  3 both 0.02 90 results/real_test_new_d3 10.0 0

# Run Python Step-4 exact refiner with SCIP (open-source) or CPLEX (commercial):
.venv/bin/python scripts/step4_exact_refiner.py \
  results/a2_test_05_d3_seq_cert.json results/a2_test_05_d3_seq.json \
  data/synthetic/a2_test_05.mtx data/synthetic/a2_test_05.graph \
  --backend scip --target-gap 0.005

# Optional: compile & test the C++ Step-4 header (`src/exact_miqp_backend.hpp`) against native SCIP / CPLEX:
make clean && make test BACKEND=scip  SCIP_DIR=/usr/local
make clean && make test BACKEND=cplex CPLEX_DIR=/opt/ibm/ILOG/CPLEX_Studio2211/cplex
```
