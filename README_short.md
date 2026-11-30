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

> **Core Intuition:** We first find a strong **real, connected** solution upfront (our *"score to beat"*). Then, instead of branching on 50,000+ graph variables, we partition the low-dimensional space of possible ICA directions into boxes and eliminate provably suboptimal regions with a **two-stage filter**:
> 1. *Cheap graph-free ceiling:* Even assuming zero graph penalty, can anything inside this box beat our current best? If not, discard the entire box in microseconds.
> 2. *Guaranteed graph-connectivity penalty:* Only if a box survives, subtract a provable lower bound on the graph error it must pay; discard it if it now falls below our best.
>
> Any surviving box is split into smaller boxes (tightening the bounds and checking box centers for even better connected solutions) until the single most optimistic box anywhere in the space is within **2%** of our best real connected solution — proving no better answer is hiding anywhere else.

Instead of throwing a giant 50,000-binary MIQP at CPLEX, we exploit a simple geometric fact: real multi-condition bulk expression matrices have **many genes (`n = 2,500–9,000`)** but **low intrinsic PCA dimension (`d = 3–5`)**.

1. **Branch in low-dimensional angle space, not on graph variables:**
   We run Spatial Branch-and-Bound directly over directions on the PCA unit sphere (sequential extraction, with fixed orthogonal deflation) or over Givens rotation angles representing all `d` orthogonal components simultaneously (joint extraction, with symmetry reduction removing all column permutations and sign flips).
2. **Prune almost the entire search space in microseconds:**
   For each candidate angular box, we compute a tight pure-ICA upper bound (ignoring the graph penalty). Any region whose best possible ICA score cannot beat our current best connected solution is discarded immediately—without touching the graph.
3. **Bound the NP-hard graph penalty in ~1 ms without an MIP solver:**
   - *Feasible connected solution (primal):* At each box center, a fast Maximum Spanning Forest + tree isotonic regression produces strictly connected superlevel modules in `O(|E| log n + n log² n)` time.
   - *Rigorous lower bound on graph error (dual):* On boxes that survive step 2, we slice the continuous graph error into `K` horizontal threshold layers (Layer-Cake decomposition) and pack disjoint dual moats (unrooted Goemans–Williamson Prize-Collecting Steiner Tree dual) in `O(K R (n + |E|))` time (`R ≤ 48` rounds). By weak duality, this bound is 100% mathematically sound—no CPLEX needed.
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

| Benchmark | Exact BioNet (Supervised) | NetClust (Unsupervised) | FastICA (No Graph) | **Ours: ICA-BnB (Unsupervised Extraction)** |
| :--- | :---: | :---: | :---: | :---: |
| **Real GSE29406** (`real_test_new`, 93 Hypoxia genes) | Pairwise 2-sided: AUC `0.722`, F1 `0.167`<br>**2×2 factorial 1-sided UP** *(all 12 samples)*:<br>**AUC `0.751–0.754`**, F1 `0.317` (`40` hits in `159`, `p = 1.3e-25`) | — | AUC `0.745`<br>*(81 disconnected pieces)* | **AUC `0.757`**<br>**F1 `0.337`** (`41` hits in `150`, `p = 6.5e-28`) |
| **Full Interactome** (`real_test_05`, `9,169` genes, `231` Hypoxia) | Pairwise 2-sided: AUC `0.757`, F1 `0.191`<br>**2×2 factorial 1-sided UP**:<br>AUC `0.674–0.679`, F1 `0.302` (`90` in `366`, `p = 1.0e-67`) | — | AUC `0.682`, F1 `0.325`<br>*(disconnected)* | **AUC `0.700`** (`≤ 1.98%` cert, 18.8s)<br>**F1 `0.373`** (`71` hits in `150`, `p = 4.4e-76`) |
| **Synthetic 4-Module** (`a2_test_05`, 4 overlapping modules) | Mean AUC `0.708` (3 contrasts) / `0.718` (ANOVA) | Mean AUC `0.672` | Mean AUC `0.739`<br>*(disconnected)* | **Mean AUC `0.816`** (all 4 modules in 1 run via its `2d = 6` signed `+/-` tails; beats BioNet & NetClust on every module) |

- **Fairness & methodological controls (`results/reviewer_controls.json`):**
  - *Unsupervised extraction vs. benchmark matching:* All `2d` connected gene profiles (`q_k, t_k`) are extracted without sample labels; for benchmarking against a single ground-truth pathway, all methods (BioNet FDRs, FastICA components, and our `2d` tails) are matched post-hoc.
  - *Decoupled baseline (`Pure L1-ICA / FastICA + post-hoc Tree-PAV`):* At `λ = 10n`, the graph penalty rotates `u` by `< 1°`, so most of the gain over raw FastICA comes from exact Tree-PAV superlevel projection + exact joint `SO(3)` unmixing; at stronger coupling (`λ = 0.5n–2n`), the graph actively rotates `u` by `1°–12.4°` (raising `a2_test_05` Joint AUC from `0.803 → 0.816` while reducing graph error `363.7 → 335.3`).
  - *Hub-bias control (Lazareva et al., Genome Biology 2021):* Across **30 Maslov–Sneppen degree-preserving rewired PPIs** on GSE29406 (`2.7%` edge overlap, identical degree for every gene; all 30 rewires solved in Sequential mode), the real PPI outperforms degree-matched random networks in Sequential mode on graph error (`4,332` vs. `4,468 ± 110`, `z = -1.25`), Hypoxia AUC (`0.748` vs. `0.730 ± 0.010`, `z = +1.87`), and connected top-150 F1 (`0.329` vs. `0.287 ± 0.020`, `z = +2.04`). (Joint `SO(3)` on the real PPI reaches `0.757` AUC / `0.337` F1.)

---

## 4. Honest Scope & Limitations

- **Dimension scaling:** Scales cleanly to large graphs (`9,169` genes, `314,235` edges in 18.8s), but grows exponentially in PCA dimension `d`—ideal for controlled multi-condition bulk datasets where `d ≤ 5` (sequential) or `d = 3` (joint) captures ~90%+ of variance, not yet high-rank single-cell atlases (`d = 15–30`).
- **Why ~1.4–2.0% gap without MIP:** At `λ = 10n`, the fast zero-MIP moat dual leaves a ~1.4% floor. Sweeping `λ` across 100× (`0.5n–50n`) keeps biological accuracy nearly flat (`AUC 0.740–0.748`), while sub-1% certification requires the Python Step-4 SCIP/CPLEX refiner (`a2_test_05` `d=3`: Comp 1 `1.50% → 1.38%`, Comp 2 `1.40% → 0.78%`, Comp 3 [1D] `1.25% → 0.22%`; `real_test_new` `d=3`: Comp 1 `2.00% → 1.96%`, Comp 2 `1.84% → 1.55%`).

---

## 5. Try It in 30 Seconds

```bash
make test        # Build C++20 solver & run all 6 soundness checks (~10s, zero external deps)
make verify      # Independently verify primal feasibility, ROC-AUC & proof certificates (~5s)
make benchmark   # Reproduce exact BioNet (SCIP) vs NetClust vs FastICA vs Ours (~22s)
make controls    # Reproduce decoupled baseline, 30-rewire hub control & real_test_05 benchmark
```

**Next:** Read [`README.md`](README.md) for complete tables, configuration, and SCIP/CPLEX swapping, or [`docs/report.tex`](docs/report.tex) for the full typeset LaTeX mathematical formulation and theorems.
