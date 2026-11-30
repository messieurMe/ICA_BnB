CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -fopenmp -Wall -Wextra
LDFLAGS :=
BUILD_DIR := build

# Automatically use local .venv Python if present, otherwise system python3
PYTHON := $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)

# Optional C++ Step-4 header backend selection (compiled & verified via `make test`;
# full CLI Step-4 exact refinement runs via `make step4 STEP4_BACKEND=scip|cplex`):
#   make                                                                      (default: zero-dep GW dual)
#   make BACKEND=scip  SCIP_DIR=/usr/local                                    (links SCIP C API into test_soundness)
#   make BACKEND=cplex CPLEX_DIR=/opt/ibm/ILOG/CPLEX_Studio2211/cplex         (links CPLEX C API into test_soundness)
BACKEND ?= none
STEP4_BACKEND ?= scip

ifeq ($(BACKEND),scip)
  SCIP_DIR ?= /usr/local
  CXXFLAGS += -DUSE_SCIP -I$(SCIP_DIR)/include
  LDFLAGS  += -L$(SCIP_DIR)/lib -lscip -Wl,-rpath,$(SCIP_DIR)/lib
else ifeq ($(BACKEND),cplex)
  CPLEX_DIR ?= /opt/ibm/ILOG/CPLEX_Studio2211/cplex
  CPLEX_ARCH ?= x86-64_linux
  CXXFLAGS += -DUSE_CPLEX -I$(CPLEX_DIR)/include
  LDFLAGS  += -L$(CPLEX_DIR)/lib/$(CPLEX_ARCH)/static_pic -lcplex -lpthread -lm -ldl
endif

HEADERS := src/linalg.hpp src/graph_bound.hpp src/sequential_solver.hpp src/joint_solver.hpp src/exact_miqp_backend.hpp

.PHONY: all test run-synthetic run-real verify verify-joint benchmark controls step4 ablations pdf clean help

all: $(BUILD_DIR)/ica_bnb $(BUILD_DIR)/test_soundness

$(BUILD_DIR)/ica_bnb: src/main.cpp $(HEADERS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/main.cpp -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_soundness: src/test_soundness.cpp $(HEADERS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/test_soundness.cpp -o $@ $(LDFLAGS)

test: $(BUILD_DIR)/test_soundness
	./$(BUILD_DIR)/test_soundness

run-synthetic: $(BUILD_DIR)/ica_bnb
	@mkdir -p results
	./$(BUILD_DIR)/ica_bnb a2_test_05 \
		data/synthetic/a2_test_05.mtx data/synthetic/a2_test_05.graph \
		3 both 0.015 30 results/a2_test_05_d3

run-real: $(BUILD_DIR)/ica_bnb
	@mkdir -p results
	./$(BUILD_DIR)/ica_bnb real_test_new \
		data/real/real_test_new.mtx data/real/real_test_new.graph \
		3 both 0.02 90 results/real_test_new_d3

verify:
	$(PYTHON) scripts/verify_and_eval.py results/a2_test_05_d3_joint.json \
		data/synthetic/a2_test_05.mtx data/synthetic/a2_test_05.graph data/synthetic/a2_test_05.ans
	$(PYTHON) scripts/verify_and_eval.py results/real_test_new_d3_joint.json \
		data/real/real_test_new.mtx data/real/real_test_new.graph data/real/real_test_new.hyp
	$(PYTHON) scripts/verify_certificate.py results/a2_test_05_d3_seq_cert.json \
		data/synthetic/a2_test_05.mtx data/synthetic/a2_test_05.graph
	$(PYTHON) scripts/verify_certificate.py results/real_test_new_d3_seq_cert.json \
		data/real/real_test_new.mtx data/real/real_test_new.graph

verify-joint:
	$(PYTHON) scripts/verify_certificate.py results/a2_test_05_d3_joint_cert.json \
		data/synthetic/a2_test_05.mtx data/synthetic/a2_test_05.graph \
		--seq-cert results/a2_test_05_d3_seq_cert.json
	$(PYTHON) scripts/verify_certificate.py results/real_test_new_d3_joint_cert.json \
		data/real/real_test_new.mtx data/real/real_test_new.graph \
		--seq-cert results/real_test_new_d3_seq_cert.json

benchmark:
	$(PYTHON) scripts/benchmark_bionet.py

controls: $(BUILD_DIR)/ica_bnb
	$(PYTHON) scripts/run_reviewer_controls.py

step4:
	$(PYTHON) scripts/step4_exact_refiner.py \
		results/a2_test_05_d3_seq_cert.json results/a2_test_05_d3_seq.json \
		data/synthetic/a2_test_05.mtx data/synthetic/a2_test_05.graph \
		--backend $(STEP4_BACKEND) --target-gap 0.005 --out results/step4_a2_d3_$(STEP4_BACKEND).json

ablations: $(BUILD_DIR)/ica_bnb
	$(PYTHON) scripts/run_ablations.py

pdf: docs/report.tex
	cd docs && pdflatex -interaction=nonstopmode report.tex && pdflatex -interaction=nonstopmode report.tex

clean:
	rm -rf $(BUILD_DIR) docs/*.aux docs/*.log docs/*.out docs/*.toc

help:
	@echo "Targets:"
	@echo "  make                  Build C++20 solver & soundness suite (BACKEND=none|scip|cplex)"
	@echo "  make test             Run mathematical soundness test suite (6 invariant proofs)"
	@echo "  make run-synthetic    Run Sequential + Joint SO(3) on a2_test_05 (d=3)"
	@echo "  make run-real         Run Sequential + Joint SO(3) on GSE29406 real_test_new (d=3)"
	@echo "  make verify           Verify primal feasibility, AUC, and sequential proof certificates"
	@echo "  make verify-joint     Exhaustively verify 100% of joint SO(3) proof leaves (~9 min on GSE29406)"
	@echo "  make benchmark        Run head-to-head BioNet (SCIP 0.00% gap) vs FastICA vs NetClust vs Ours"
	@echo "  make controls         Run decoupled baseline, 30-rewire hub-bias control & full-interactome benchmark"
	@echo "  make step4            Run Step-4 exact gap tightening (STEP4_BACKEND=scip|cplex)"
	@echo "  make ablations        Run lambda & d_pca sensitivity ablations on GSE29406"
	@echo "  make pdf              Compile docs/report.tex to docs/report.pdf (requires pdflatex)"
	@echo "  make clean            Remove compiled binaries in build/ and LaTeX auxiliary files"
