# ICA-BnB — Executive Summary

*A 2-minute overview of **ICA-BnB** (Exact Spatial Branch-and-Bound for Graph-Regularized ICA, successor to `ICA_MIQP`). For full mathematical details, ablations, and CLI usage, see [`README.md`](README.md) and the LaTeX write-up in [`docs/report.tex`](docs/report.tex).*

---

## 1. The Problem

Given a multi-sample gene expression matrix and a molecular interaction graph (interactome), we want to **automatically discover multiple independent, connected active modules** without needing sample labels or predefined pairwise contrasts:

- **BioNet / Heinz** finds provably optimal connected modules, but reduces the experiment to a single pairwise contrast (one p-value per gene) and extracts one binary subgraph at a time.
- **NetClust / FastICA** handle multiple samples and multiple modules, but are heuristics with no optimality guarantees (and FastICA ignores graph connectivity).
- **The original `ICA_MIQP` formulation** combined both worlds mathematically, but required branching on >50,000 binary graph variables in CPLEX and timed out after days even on small datasets.

**What we built (`ICA-BnB`):** A self-contained **C++20 + OpenMP** exact solver (no commercial solver required by default) that solves **both** the sequential multi-component problem and the **joint** multi-component problem to **certified ≤ 2% global optimality in seconds**, with an independent proof-tree verifier and swappable SCIP / CPLEX backends.

---

## 2. How the Algorithm Works (High-Level)

Instead of throwing a giant 50,000-binary MIQP at CPLEX, we exploit a simple geometric fact: real multi-condition bulk expression matrices have **many genes (`n = 2,500–9,000`)** but **low intrinsic PCA dimension (`d = 3–5`)**.

1. **Branch in low-dimensional angle space, not on graph variables:**
   We run Spatial Branch-and-Bound directly over directions on the PCA unit sphere (sequential extraction, with fixed orthogonal deflation) or over Givens rotation angles representing all `d` orthogonal components simultaneously (joint extraction, with symmetry reduction removing all column permutations and sign flips).
2. **Prune almost the entire search space in microseconds:**
   For each candidate angular box, we compute a tight pure-ICA upper bound (ignoring the graph penalty). Any region whose best possible ICA score cannot beat our current best connected solution is discarded immediately—without touching the graph.
3. **Bound the NP-hard graph penalty in ~1 ms without an MIP solver:**
   - *Feasible connected solution (primal):* At each box center, a fast Maximum Spanning Tree + tree isotonic regression produces strictly connected superlevel modules in `O(n log n)` time.
   - *Rigorous lower bound on graph error (dual):* On boxes that survive step 2, we slice the continuous graph error into horizontal threshold layers (Layer-Cake decomposition) and pack disjoint dual moats (Goemans–Williamson Prize-Collecting Steiner Tree dual) in `O(n log n)` time. By weak duality, this bound is 100% mathematically sound—no CPLEX needed.
4. **Optional Step-4 exact MIP polish (SCIP 10 / CPLEX):**
   A swappable backend can tighten the few surviving top boxes using exact MILP/MIQP to push gaps below the ~1.4% zero-MIP floor (down to `0.22%`).
5. **Independent proof-carrying audit:**
   The solver exports its entire terminal branch-and-bound partition. A completely separate Python verifier (`scripts/verify_certificate.py`, zero shared code) checks from the raw data that the search space has **0 holes and 0 overlaps** and re-verifies every single leaf bound to `1e-6` tolerance.

---

## 3. Headline Results

### Speed & Certified Global Optimality (Zero CPLEX, 32-Core CPU)

| Dataset | Size (`genes / edges`) | PCA Dim (`Var%`) | Mode | Certified Gap | Runtime | Proof Audit |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| Synthetic (`a2_test_05`) | 250 / 455 | `d=3` (69%) | Sequential / Joint `SO(3)` | **≤ 1.50% / 1.50%** | **0.17s / 1.38s** | 100% leaves PASS |
| Real Hypoxia (`GSE29406`) | 2,535 / 11,720 | `d=3` (93.1%) | Sequential / Joint `SO(3)` | **≤ 2.00% / 2.00%** | **1.30s / 37.9s** | **22,490 / 22,490** PASS |
| Real Hypoxia (`GSE29406`) | 2,535 / 11,720 | `d=5` (97.1%) | Sequential | **≤ 2.00%** | **27.9s** | All 5 components certified |
| Full Interactome (`real_test_05`) | 9,169 / 314,235 | `d=3` (92.2%) | Sequential | **≤ 1.98%** | **18.8s** | Exact connectivity verified |

- **Joint beats sequential everywhere:** Solving all components jointly over `SO(3)` strictly improves the total objective over provably optimal sequential deflation on every dataset (`+824.5` on GSE29406) and improves Hypoxia ROC-AUC (`0.748 → 0.757`).

### Head-to-Head vs. Exact BioNet (0.00% MIP Gap in SCIP), NetClust & FastICA

| Benchmark | Exact BioNet (Supervised) | NetClust (Unsupervised) | FastICA (No Graph) | **Ours: Exact Spatial B&B (Unsupervised)** |
| :--- | :---: | :---: | :---: | :---: |
| **Real GSE29406** (`HALLMARK_HYPOXIA`, 93 genes) | Pairwise two-sided: AUC `0.722`, F1 `0.167`<br>**2×2 factorial one-sided UP** *(all 12 samples)*:<br>**AUC `0.751–0.754`**, F1 `0.317` (`40` hits in `159` genes, `p = 1.3e-25`) | — | AUC `0.745`<br>*(shattered into 81 disconnected pieces)* | **AUC `0.757`** *(cheating 12D oracle = `0.775`)*<br>**F1 `0.337`** (`41` hits in `150` genes, `p = 6.5e-28`) |
| **Synthetic 4-Module** (`a2_test_05`, 4 overlapping modules) | Mean AUC `0.708` (3 contrasts) / `0.718` (ANOVA) | Mean AUC `0.672` | Mean AUC `0.739`<br>*(disconnected)* | **Mean AUC `0.816`** (all 4 modules in 1 run; beats BioNet & NetClust on every module) |

- **Fairness note on BioNet vs. FastICA:** Standard pairwise two-sided BioNet (`AUC 0.722`) mixes up- and down-regulated genes and uses only 6 of the 12 samples. Once BioNet is given the full **2×2 factorial design** (`~ Hypoxia + Acidosis`, all 12 samples) and **one-sided UP** p-values, supervised BioNet rises to `AUC 0.751–0.754` and `F1 0.317` (properly beating FastICA's `0.745`). Our **100% unsupervised** Joint `SO(3)` solver still matches and slightly outperforms this strongest supervised BioNet—without being given sample labels, the 2×2 design matrix, or the UP/DOWN direction—while FastICA's top-100 breaks into 81 disconnected fragments (largest component: 11 genes).

---

## 4. Honest Scope & Limitations

- **Dimension scaling:** Scales cleanly to large graphs (`9,000+` genes, `314,000` edges), but grows exponentially in PCA dimension `d`—ideal for controlled multi-condition bulk datasets where `d ≤ 5` (sequential) or `d = 3` (joint) captures ~90%+ of variance, not yet high-rank single-cell atlases (`d = 15–30`).
- **Why ~1.4–2.0% gap without MIP:** At the default `λ = 10n`, the fast zero-MIP moat dual leaves a ~1.4% floor. Sweeping `λ` across a 100× range (`0.5n` to `50n`) keeps biological accuracy virtually unchanged (`AUC 0.740–0.748`), while smaller `λ` or sub-1% certification requires enabling the swappable Step-4 SCIP/CPLEX refiner (which tightens `a2_test_05` down to `0.22%`).

---

## 5. Try It in 30 Seconds

```bash
make test        # Build C++20 solver & run all 5 soundness checks (~10s, zero external deps)
make verify      # Independently verify primal feasibility, ROC-AUC & proof certificates (~5s)
make benchmark   # Reproduce exact BioNet (SCIP) vs NetClust vs FastICA vs Ours (~13s)
```

**Next:** Read [`README.md`](README.md) for complete tables, configuration, and SCIP/CPLEX swapping, or [`docs/report.tex`](docs/report.tex) for the full typeset LaTeX mathematical formulation and theorems.
