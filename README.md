# SUBLEQ Program Synthesis — Optimization Geometry Study

## Quick Start

```bash
# 1. Setup
pip install numpy
pip install torch          # only needed for Tier 2

# 2. Verify everything works
python core.py             # should print nothing (just imports)
python tier1_replication.py --quick --exp 1c
python tier2_transformer.py --quick
python tier3_extensions.py --quick --exp 3c

# 3. Full runs (see below for details)
mkdir -p results
python tier1_replication.py
python tier2_transformer.py --device cuda
python tier3_extensions.py
```

## Project Structure

```
.
├── core.py                  # Shared: SUBLEQ interpreter, evolution, tasks
├── tier1_replication.py     # Tier 1: Replication + ratio + traces
├── tier2_transformer.py     # Tier 2: Transformer comparison (needs PyTorch)
├── tier3_extensions.py      # Tier 3: Composition + prefix + damage curves
├── PROJECT.md               # Full project documentation
├── results/                 # Output JSON files (created by scripts)
│
├── phase8_composition.py     # Phase 8: Mod-multiply composition variants
├── phase8b_n_sweep.py       # Phase 8b: N-scaling sweep (warm-start)
├── visualize.py             # Figure generation and style
├── phase9_a1_diversity.py   # Phase 9: Program diversity analysis
├── phase9_a2_critical_map.py # Phase 9: Critical instruction map
├── phase9_a3_stepping_stones.py # Phase 9: Evolutionary stepping stones
├── phase9_b1_interpreter.py # Phase 9: SUBLEQ interpreter transformer
├── phase9_b2_n10_landscape.py # Phase 9: N=10 landscape deep dive
├── phase9_b3_curriculum.py  # Phase 9: Curriculum evolution
├── phase9_c1_umap.py        # Phase 9: UMAP landscape visualization
├── phase9_c2_information.py # Phase 9: Information-theoretic analysis
├── phase9_c3_encoding.py    # Phase 9: Gray code encoding comparison
│
├── subleq.py                # Phase 1: Original interpreter + 10-digit addition
├── ml_primitives.py         # Phase 1: OISC complexity hierarchy
├── diff_subleq.py           # Phase 2: Differentiable VM
├── phase3.py                # Phase 3: Soft addresses, modular arithmetic
├── phase4b_search.py        # Phase 4: Exhaustive + sampling search
├── phase5_synthesis.py      # Phase 5: Evolution + RNN synthesis
├── phase6_modadd.py         # Phase 6: Modular addition (first attempt)
├── phase6b_fixed.py         # Phase 6b: Fixed warm-start (the breakthrough)
├── phase7_landscape.py      # Phase 7: Landscape analysis
├── analysis.py              # Complexity analysis
└── analysis2.py             # Transformer analysis
```

## What to Run (Priority Order)

### Tier 1 — Nail the claim

These experiments determine whether the compositional warm-start result is
robust or anecdotal. Run first.

**1a: Replication (most important)**

Runs Experiment A (flow-through seed, protect addition head, evolve tail)
20 times with different random seeds. Reports median and variance of
generations to solve.

```bash
# Full (20 seeds × 2000 gens, ~30-60 min on CPU)
python tier1_replication.py --exp 1a

# Quick test (5 seeds × 1000 gens, ~5-10 min)
python tier1_replication.py --exp 1a --quick
```

**What to look for:**
- If 18+/20 seeds solve: result is robust.
- If median < 500 gens: compositional decomposition is efficient.
- If variance is high (some solve in 50, some in 1500): the search has
  multiple attractors and outcome depends on early mutations.
- If <10/20 solve: the result was lucky. Need larger population.

**1b: Ratio hypothesis**

Sweeps N = 3, 5, 7, 10, 13, 20. For each N, runs Experiment A × 5 seeds.
Tests whether difficulty scales with the fraction of test cases needing
modular reduction, or with N itself.

```bash
# Full (~2-4 hours on CPU, parallelizable)
python tier1_replication.py --exp 1b

# Quick (4 N values × 3 seeds, ~20 min)
python tier1_replication.py --exp 1b --quick
```

**What to look for:**
- N=3 has 3/9 = 33% reduction cases. N=13 has 78/169 = 46%.
- If gen count is roughly constant: difficulty is about discovering the
  branch motif, not about N.
- If gen count grows with reduction fraction: fitness gradient weakens
  when most cases need reduction (higher pressure, same reward for addition).
- N=20+ may fail entirely — the search space grows with N (more address values).

**1c: Execution trace**

Traces execution of a discovered program. Classifies self-modification as
genuine (code cells written then re-read as instructions) or superficial
(code cells used as read-only constants).

```bash
python tier1_replication.py --exp 1c
```

**What to look for:**
- "GENUINE SELF-MODIFICATION detected" — addresses in code region are written
  by earlier instructions, then those modified values are read by later
  instructions. The program literally rewrites itself during execution.
- "Code cells used as CONSTANTS" — code cells are read but never written first.
  Less interesting: the program just treats instruction bytes as convenient
  pre-initialized data.

### Tier 2 — The paper comparison

Compares SUBLEQ and transformer basin geometry directly. Needs PyTorch.

```bash
# Full (~30-60 min GPU, ~2-4 hours CPU)
python tier2_transformer.py --device cuda

# Quick (~5 min GPU)
python tier2_transformer.py --device cuda --quick

# CPU-only (SUBLEQ experiments only, no transformer)
python tier2_transformer.py --quick
```

**Experiments:**

- **2a: Weight perturbation.** Trains a tiny transformer (32d, 1 head, ~3K params)
  on (a+b) mod 5. Adds Gaussian noise at increasing σ to all weights. Measures
  accuracy vs noise level. Finds the "critical σ" where accuracy drops below 90%.

- **2b: SUBLEQ perturbation.** Same measurement for SUBLEQ: k random mutations
  at increasing k. Finds the "critical k."

- **2c: Neutral walk comparison.** Random walks preserving 100% accuracy in both
  weight space (transformer) and program space (SUBLEQ). Measures drift distance
  normalized by representation size. The ratio directly quantifies the relative
  basin width.

**What to look for:**
- Transformer critical σ / weight_norm vs SUBLEQ critical k / program_size.
  If transformer ratio is 10-100× larger, that's the overparameterization
  advantage quantified.
- Neutral walk drift: transformer should drift much further (as fraction of
  weight norm) than SUBLEQ (as fraction of program size). This is the symmetry
  density difference.

### Tier 3 — Extensions

**3a: Deeper composition**

Freezes a mod-add prefix (14 instructions) and tries to evolve mod-multiply
in the tail (16 more instructions). Mod-multiply requires a loop — harder
than a conditional branch.

```bash
python tier3_extensions.py --exp 3a

# This will probably fail. That's informative:
# - If it fails: one level of composition works, two doesn't.
#   The "protect head" trick doesn't generalize to loops.
# - If it succeeds: compositional evolution is more powerful than expected.
```

**3b: Execution prefix preservation**

For each single mutation of the known mod-add solution, compares the execution
trace step-by-step. Measures how many steps match before diverging.

```bash
python tier3_extensions.py --exp 3b
```

**What to look for:**
- If prefix length correlates with fitness: mutations that break early
  execution steps are more damaging. This means the program has a
  "fragile spine" of critical instructions.
- If prefix length is bimodal (0 or full): mutations either change nothing
  (no-op region) or catastrophically alter execution (critical instruction).

**3c: Semantic damage curves**

Measures fitness vs Hamming distance (k mutations). Produces the "damage
curve" that characterizes how quickly the program breaks under perturbation.

```bash
python tier3_extensions.py --exp 3c
```

**What to look for:**
- "Half-life" (k where mean fitness = 0.5) and "lethal dose" (k where
  frac_perfect < 1%). These are single-number summaries of basin shape.
- Compare with transformer critical σ from Tier 2.

## Running Everything

```bash
# Sequential (simplest, ~4-6 hours total with GPU)
mkdir -p results
python tier1_replication.py 2>&1 | tee results/tier1.log
python tier2_transformer.py --device cuda 2>&1 | tee results/tier2.log
python tier3_extensions.py 2>&1 | tee results/tier3.log

# Parallel (if you have multiple CPU cores)
python tier1_replication.py --exp 1a &
python tier1_replication.py --exp 1b &
python tier1_replication.py --exp 1c &
wait
python tier2_transformer.py --device cuda
python tier3_extensions.py --exp 3b &
python tier3_extensions.py --exp 3c &
python tier3_extensions.py --exp 3a &
wait
```

## Output Files

All results are JSON in `results/`:

```
results/
├── tier1_results.json    # Replication, ratio, traces
├── tier2_results.json    # Transformer comparison
├── tier3_results.json    # Composition, prefix, damage
├── tier1.log             # Full console output
├── tier2.log
└── tier3.log
```

## Dependencies

- Python 3.8+
- numpy
- torch (only for tier2_transformer.py)

No other dependencies. Everything else is pure Python/numpy.

## Key Results

| Finding | Phase | Status |
|---|---|---|
| SUBLEQ ML primitive complexity hierarchy | 1 | Complete, verified |
| Differentiable VM learns constants via SGD | 2 | Complete, 6/6 tests |
| Program structure ≠ parameter tuning | 3 | Proven (negative result) |
| Discretization gap: soft solutions don't round | 4 | Demonstrated |
| Evolution finds 8-instr addition in 933 gens | 5 | Complete |
| **Compositional warm-start solves mod-add** | 6b | **20/20 seeds, median 290 gens** |
| Mesa structure: zero basin, large neutral networks | 7 | Measured |
| **Loop discovery via composition (mod-multiply)** | 8 | **8/10 solved, median 1648 gens** |
| **Interface determines searchability** | 8 | **Halt-prefix: 0/5; reentrant: 8/10** |
| **Non-monotonic N-scaling (N=10 peak difficulty)** | 8b | **20 seeds × 7 N values** |
| Programs are genuinely diverse (Hamming ~20/21) | 9-A1 | Confirmed |
| 26/42 program values load-bearing | 9-A2 | Measured |
| Punctuated equilibrium (3-7 jumps per run) | 9-A3 | Confirmed |
| Same system: weight space smooth, program space cliff | 9-B1 | 138K-param transformer |
| N=10 difficulty from fitness granularity dead zone | 9-B2 | Explained |
| Curriculum hurts (structural bottleneck, not signal) | 9-B3 | Null result |
| Solution manifold visible in UMAP | 9-C1 | 330/12K perfect |
| Gray code encoding doesn't help | 9-C3 | Semantic discontinuities |

## What This Project Is About

See PROJECT.md for the full writeup. One-sentence summary:

> Searchability of a computation depends more on how the representation
> embeds semantic neighborhoods than on the size of the representation.

The SUBLEQ apparatus demonstrates this by showing identical computational
expressivity with wildly different optimization behavior compared to
transformers.
