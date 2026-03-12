# Optimization Geometry of Discrete vs Continuous Program Spaces

## The Question

Why can SGD discover a 10M-parameter transformer that implements an algorithm, but cannot discover a 10-instruction machine that implements the same one?

This is not about compute. It is about how representations embed semantic neighborhoods. Identical computational expressivity, wildly different optimization behavior. This project characterizes that gap empirically using SUBLEQ as an experimental microscope.

## Core Finding

Searchability of a computation depends more on how the representation embeds semantic neighborhoods than on the size of the representation.

SUBLEQ program space has three simultaneous properties:
- Random initialization → zero gradient (no basin of attraction)
- On-manifold mutations → huge neutral drift (Hamming distance 17/24 while maintaining perfect fitness)
- Off-manifold mutations → catastrophic failure (52% of single mutations destroy all function)

This is the signature of a thin semantic manifold embedded in a large syntactic space. Formally: valid semantics S ⊂ P has measure ~0, but neutral equivalence classes inside S are large. The distance from P\S to S requires coordinated multi-step mutations.

Continuous relaxation cannot create functional adjacency artificially. Evolution can cross gaps only when the representation exposes intermediate semantics. Curriculum works because it manually constructs a connected path through the manifold.

## Origin

Twitter thread on minimal-parameter transformers for 10-digit addition (Ji-Ha Kim's 1-parameter solution, Litzenberger's ~36 parameters, You Jiacheng's 9 parameters). These solutions pre-bake control flow into attention geometry. We asked: what happens when you strip that crutch and force control flow to be discovered?

SUBLEQ (SUBtract and branch if Less-than-or-EQual) is the minimal programmable one-instruction set computer. Operation: `mem[b] -= mem[a]; if mem[b] <= 0: goto c; else: goto pc+3`. Turing-complete. Other OISCs exist (BitBitJump uses 2 operands and indirection) but SUBLEQ's three-operand structure (source, destination, branch target) supports the explicit conditional logic needed for nontrivial computation.

## Results by Phase

### Phase 1: SUBLEQ Arithmetic & ML Primitives

Interpreter + verified programs (10-digit addition: 215 instructions, 26/26 tests; perceptron: 47 instructions, 8/8 tests).

Instruction-set-relative complexity of ML operations:

| Operation | Instructions | Loop iterations per call |
|---|---|---|
| ReLU(x) | 7 | 0 (maps directly to branch primitive) |
| \|x\| | 10 | 0 |
| Dot product (2D, unsigned) | 24 | Σ\|xᵢ\| iterations |
| Multiply (signed) | 57 | \|b\| iterations × 3 steps each |
| Perceptron update | 57 | d·M iterations |
| MLP 2-2-1 forward | 85 | Σ(d·\|wᵢ\|·\|xᵢ\|) iterations |

All complexity claims are conditional on magnitude-encoded integer arithmetic. Not a lower bound on intrinsic computation — the cost under SUBLEQ semantics specifically. A different OISC gives different numbers.

### Phase 2: Differentiable SUBLEQ VM

Fixed instruction tape, learnable initial memory values. Sigmoid branch relaxation, soft PC distribution, numerical gradients (central differences). SGD recovers correct constants from single, batched, and noisy data (6/6 tests).

**Limitation** (per review): Central differences introduce estimation noise unrelated to the discrete problem. Gradient failure is partly about estimation quality, not only fundamental non-differentiability. Symbolic adjoints or REINFORCE would make stronger differentiability claims.

### Phase 3: The Structure Proof

**Key negative result**: A linear SUBLEQ program trained on modular targets (y = (x+C) mod N) converges to C=0 with loss=10.0 regardless of training duration. Program structure is not fungible with parameter optimization. A missing branch instruction cannot be compensated by constant tuning.

This formalizes what the minimal-transformer community leaves implicit: those solutions work because control flow is pre-baked into architecture.

### Phase 4: The Discretization Gap

| Task | Instructions | Search space | Method | Found |
|---|---|---|---|---|
| Negation | 2 | ~65K | Exhaustive | 20 solutions |
| Identity | 3 | ~370M | Sampling | 2 solutions |
| Addition | 8 | ~10^30 | Evolution | gen 933 |
| Mod addition | 14 | ~10^50 | Compositional evolution | gen 216 |

The soft VM finds continuous solutions with near-zero loss that don't discretize to valid hard programs. No homeomorphism between the continuous parameter space and the discrete program space. Same phenomenon as straight-through estimator instability, NAS brittleness, and DreamCoder-style synthesis failures — reproduced where there is nowhere to hide.

### Phase 5: Evolutionary Synthesis

| Task | Evolution | RNN + ES |
|---|---|---|
| Negation (2 instr) | gen 0 | iter 54 |
| Identity (3 instr) | gen 139 | failed |
| Addition (8 instr) | gen 933 | failed |

Addition result: 186K evaluations in ~10^30 space. Discovered program uses self-modifying code — code/data aliasing a human wouldn't design. RNN+ES fails due to long-horizon credit assignment (scalar reward at end of long causal chain through RNN weights → instruction generation → SUBLEQ execution).

### Phase 6: Modular Addition — The Branch Discovery Problem

**First attempt** (original warm-start): Stuck at 60% for 500 generations. The 15/25 passing cases are exactly those where a+b < N. The addition program halts before the reduction block executes. No mutation to the tail can change fitness.

**Landscape analysis** (Phase 7) revealed:

**7a. Fitness autocorrelation**: Bimodal. Addition: 26.5% of single mutations preserve perfect fitness, 52.1% destroy everything, almost nothing in between. Correlation length ~3 mutations.

**7b. Neutral networks**: Enormous. Random walks maintaining perfect fitness reach Hamming distance 17 (out of 24 values) for addition, 20 (out of 42) for mod-add. 1,744 distinct perfect addition programs found in 2,000 neutral steps. This is semantic degeneracy (unused instructions, aliasing, accidental no-ops), not symmetry in the group-theoretic sense. Different mechanism from transformer weight symmetry, same macroscopic effect: wide plateaus.

**7c. Basin volume**: Zero from random starts. 0/100 random programs hill-climbed to any addition solution. Solutions exist in isolated clusters. The landscape is a mesa, not a hill.

**7d. Transition topology**: Confirmed absolute fitness valley. Zero improvement found in any k-mutation neighborhood (k=1..20) of the addition solution when evaluated on mod-add. Targeted tail-only mutations: 0/5000 improved. The valley is structural.

**7e. Reward shaping**: Shaped reward hurt (0.720) vs flat reward (0.880). Shaping rewarded correct unreduced sums, which are wrong answers for mod-add.

**Second attempt** (fixed warm-start): Flow-through seed + protect addition head. **Solved in 216 generations.** 25/25 correct. The fix: protect instructions 0-6 (addition circuit) from mutation, allow instruction 7+ to evolve freely. This is manifold factorization — searching over extensions conditioned on a working subcircuit, which makes the conditional space locally navigable.

| Experiment | Result | Meaning |
|---|---|---|
| A: Warm-start, protect head | **SOLVED (gen 216)** | Compositional decomposition works |
| B: Warm-start, mutate all | 0.760 | Co-mutation destabilizes addition |
| C: Cold start | 0.480 | Insufficient scale |
| D: Seed with known solution | SOLVED (gen 0) | Sanity: elitism preserves |

The discovered reduction block uses code-cell addresses as data. Whether this is genuine self-modification (instructions rewriting their own successors) or just using low addresses as convenient constants requires execution trace analysis (see planned work below).

### Why the First Attempt Failed and the Second Succeeded

The original addition program encoded a control-flow invariant: `Reachability(reduction block) = False`. No mutation that preserved addition correctness could break this invariant.

The fix didn't just "add compute." It changed the topology of the search space by making the reduction block reachable in phenotype space without destroying the addition circuit. This is closer to a percolation threshold than to optimization — once instruction 7 became evolvable, the phase space connected.

The decomposition doesn't need to be semantically meaningful, just computationally stable. "Protect instructions 0-6" isn't "provide the concept of addition." It's "freeze this blob that happens to compute a+b." Evolution wires the blob into a larger computation without understanding what it does. This is closer to neural network surgery or circuit editing than to library learning.

### Phase 8: Compositional Variants & N-Scaling

**8a. Mod-multiply composition variants**: Freezes a mod-add subroutine and evolves mod-multiply (requires a loop — harder than a conditional branch). Three interface variants tested:

| Variant | Interface | Result | Median gens |
|---|---|---|---|
| c: Reentrant | Flow-through, no halt between prefix and tail | 8/10 solved | 1,648 |
| a: Halt-prefix | Prefix halts at instruction 7 (original format) | 0/5 solved | — |
| d: Direct seed | Mod-add seed without protected head | 4/10 solved | 2,830 |

**Key finding**: Interface determines searchability. The halt-prefix variant is impassable regardless of compute — the tail is unreachable in phenotype space. Reentrant interface enables loop discovery. This generalizes the Phase 6b insight: compositional decomposition works, but only when the interface preserves reachability.

**8b. N-scaling sweep with warm-start**: 20 seeds per N ∈ {3, 5, 7, 10, 15, 20, 30}, all using flow-through seed + protect head.

| N | Solve rate | Median gens | Notes |
|---|---|---|---|
| 3 | 20/20 | 147 | Easy |
| 5 | 17/20 | 195 | Moderate |
| 7 | 17/20 | 258 | Moderate |
| 10 | 20/20 | 688 | **Peak difficulty** |
| 13 | 19/20 | 327 | Easier than N=10 |
| 20 | 19/20 | 91 | Easier than N=5 |
| 30 | 20/20 | 110 | Almost as easy as N=3 |

**Key finding**: Non-monotonic difficulty scaling. N=10 is peak difficulty. More test cases (higher N) provide richer fitness gradients that guide evolution, counteracting the larger search space.

### Phase 9: Deep Analysis

**A1. Program diversity**: 20 seeds per N, all solved programs compared pairwise. All programs are unique (Hamming distance ~19-20 out of 21 mutable values). Evolution discovers genuinely different algorithms every run, not permutations of one solution. Confirmed for N=3, 5, 7, 10.

**A2. Critical instruction map**: For the known mod-add solution, 26/42 program values are load-bearing (importance > 0.5 when randomized). This means ~38% of the program is neutral bloat. The effective dimensionality is 26, not 42 — explains why neutral networks are astronomically large (~n_cells^16 neutral variants).

**A3. Evolutionary stepping stones**: 5/5 seeds solve; programs evolve via 3-7 punctuated jumps (consecutive Hamming distance ≥ 3). Fitness plateaus between jumps. Confirms punctuated equilibrium dynamics predicted by the mesa topology.

**B1. SUBLEQ interpreter transformer**: 138K-param transformer trained on 8-cell 4-bit SUBLEQ step function achieves 81.6% validation accuracy. Weight perturbation shows smooth degradation (maintains accuracy across 2 orders of σ magnitude before collapsing at σ ≈ 0.04). Program perturbation: 1 mutation drops accuracy to 5.7%. Same computational substrate, opposite geometry.

**B2. N=10 landscape deep dive**: Explains non-monotonic scaling via fitness granularity. N=3: 9 test cases, 11% fitness steps (coarse but easy to score nonzero). N=10: 100 test cases, 1% steps (dead zone — neighbors concentrated at ~0.44 fitness). N=20: 400 test cases, 0.25% steps (fine gradient guides evolution).

**B3. Curriculum evolution**: Staged test case introduction (easy → hard) for mod-add N=7. Curriculum: 10/10 solved, median 1,324 gens. Flat: 10/10 solved, median 608 gens. **Curriculum hurts.** The bottleneck is structural (branch discovery), not gradient signal resolution. Easiest cases don't teach the branch — they reward the addition head that's already frozen.

**C1. UMAP landscape visualization**: 12,201 programs (10K random + 2K near-solution + 200 neutral walk) projected to 2D. Solution manifold visible as a distinct cluster (330 perfect-fitness points). Zero-fitness programs form a large cloud. The thin manifold is a real structure, not just a statistical claim.

**C2. Information-theoretic analysis**: MI between individual program values and fitness ranges from 0.003 to 0.287 bits. Strong synergy in instruction pairs (joint MI >> sum of individual MI): instruction 7's source and destination fields are jointly critical (synergy = 0.21 bits). Confirms that coordinated multi-value mutations are needed — single-value signal is near-zero.

**C3. Gray code encoding**: Gray code bit-flip mutations (single-bit flips produce numerically adjacent addresses) vs standard uniform random mutations. Damage curves nearly identical. Evolution: Gray code is **slower** (median 220 vs 91 gens, same 14/15 solve rate). **Encoding doesn't help because discontinuities are semantic, not syntactic.** The branch instruction is all-or-nothing regardless of address representation.

## Related Work

**Papailiopoulos et al., "Looped Transformers as Programmable Computers" (ICML 2023)**: Constructive proof that a 9-layer transformer with 13-head attention can simulate any SUBLEQ program for T steps in T forward passes. Establishes that transformer weight space contains universal interpreters.

**Papailiopoulos, "Can You Train a Computer?" (March 2026)**: Trained a 4.9M-parameter transformer to learn the SUBLEQ step function via SGD. >99.5% accuracy on unseen programs with 32 cells and 8-bit values. Demonstrates that SGD navigates transformer weight space to find a universal interpreter efficiently.

**Our work complements this**: We characterize why the equivalent search in native program space fails, and what partially works (compositional evolution). Papailiopoulos showed that weight space is searchable for interpreters; we showed that program space is not searchable for the programs those interpreters would execute. Together, these results demonstrate that searchability depends on representation geometry, not computational expressiveness.

## Updated Key Claims

1. **Mesa topology** in SUBLEQ program space: zero basin of attraction from random starts, large neutral networks on-manifold, catastrophic failure off-manifold.
2. **Compositional warm-start** discovers branches (350 gens) AND loops (1,648 gens) — but only with the right interface. Halt-terminated prefixes are impassable regardless of compute.
3. **Non-monotonic difficulty scaling**: N=10 is peak difficulty, larger N is easier. More test cases = richer fitness signal for evolution.
4. **Self-modification is superficial**: Code-data aliasing in the shared memory model, not genuine instruction rewriting.
5. **Searchability depends on representation geometry, not computational expressiveness.** Gray code encoding doesn't help; curriculum doesn't help; the discontinuities are semantic.
6. **Program diversity**: Evolution discovers genuinely different algorithms (Hamming ~19-20/21), not variations of one solution.
7. **Punctuated equilibrium**: Evolution on the mesa proceeds via 3-7 sudden jumps, separated by neutral drift plateaus.

## Review Notes

### Strengths identified by external reviewers (GPT, Kimi K2.5)

- The mesa structure (zero basin + huge neutral networks + catastrophic off-manifold mutations) is the central empirical finding. Textbook signature of thin semantic manifolds.
- Phase 3 negative result (structure not fungible with constants) is cited as potentially the most important finding.
- Self-modifying code discovery suggests the search space is richer than designed.
- The project demonstrates "identical computational expressivity, wildly different optimization behavior" — the core claim about representational topology.
- Compositional warm-start validates a path for program synthesis that doesn't require solving full credit assignment.

### Weaknesses addressed

- **SUBLEQ ↔ Transformer mapping table**: Removed. Was pattern-matching, not analysis. The real parallel is optimization geometry, not structural analogy.
- **"Computational floor" overclaim**: Corrected to "instruction-set-relative complexity." Not intrinsic, not a lower bound.
- **Complexity notation**: Fixed. Loop iterations stated explicitly, not conflated with runtime complexity.
- **Numerical gradient limitation**: Acknowledged. Central differences make gradient failure less informative than symbolic adjoints would.
- **"Self-modifying code" framing**: Flagged as potentially overstated. In SUBLEQ there is no data section — every program uses code addresses as data by necessity. Needs execution trace verification.

### Open questions from review

1. **Does compositional strategy scale to deeper compositions?** If mod-add is frozen and mod-multiply evolved (which needs mod-add as subroutine), does the same trick work when the abstraction must be used inside the new program, not just prepended?

2. **Is the discovered program genuinely self-modifying?** Need execution trace to verify whether addresses used in the reduction block are read after being written by earlier instructions, or just read as initial values.

3. **What's the real variable in N-scaling?** Likely the ratio of reduction-needed to no-reduction cases, not N itself. N=3 (rarely needs reduction) vs N=100 (almost always needs reduction) would isolate this.

4. **Neutral networks as degeneracy vs symmetry**: Transformers rely on symmetry (weight permutations). SUBLEQ relies on degeneracy (dead code, aliasing). Different mechanisms, same macroscopic effect. Worth formalizing.

## Completed Experiments

All planned experiments have been completed across Tiers 1-3 and Phases 8-9. See Phase sections above for results.

## Figures

| Figure | File | Content |
|---|---|---|
| Fig 1 | `fig1_mesa.png` | Mesa topology: damage curve + neutral walk + basin volume |
| Fig 2 | `fig2_transformer.png` | Transformer vs SUBLEQ perturbation comparison |
| Fig 3 | `fig3_composition.png` | Interface determines searchability (mod-multiply variants) |
| Fig 4 | `fig4_traces.png` | Execution trace analysis |
| Fig 5 | `fig5_mod_multiply.png` | Mod-multiply composition results |
| Fig 6 | `fig6_n_sweep.png` | Non-monotonic N-scaling |
| Fig 7 | `fig7_terrain.png` | 3D terrain comparison (mesa vs bowl) |
| Fig 8 | `fig8_diversity.png` | Program diversity (Hamming + MDS) |
| Fig 9 | `fig9_critical_map.png` | Critical instruction map |
| Fig 10 | `fig10_stepping_stones.png` | Punctuated equilibrium trajectories |
| Fig 11 | `fig11_interpreter.png` | SUBLEQ interpreter: weight vs program space |
| Fig 12 | `fig12_n10_puzzle.png` | N=10 difficulty explained (fitness granularity) |
| Fig 13 | `fig13_curriculum.png` | Curriculum evolution (null result) |
| Fig 14 | `fig14_landscape_umap.png` | UMAP landscape visualization |
| Fig 15 | `fig15_information.png` | Information-theoretic analysis |
| Fig 16 | `fig16_encoding.png` | Gray code encoding comparison |

## File Index

| File | Content | Status |
|---|---|---|
| **Core infrastructure** | | |
| `core.py` | Shared SUBLEQ interpreter, evolution, tasks | Complete |
| `visualize.py` | Figure generation and style | Complete |
| **Tier experiments** | | |
| `tier1_replication.py` | Replication, N-ratio sweep, execution traces | Complete |
| `tier2_transformer.py` | Transformer comparison (needs PyTorch) | Complete |
| `tier3_extensions.py` | Composition, prefix preservation, damage curves | Complete |
| **Phase 8** | | |
| `phase8_composition.py` | Mod-multiply composition variants (a/c/d) | Complete |
| `phase8b_n_sweep.py` | N-scaling sweep with warm-start | Complete |
| **Phase 9** | | |
| `phase9_a1_diversity.py` | Program diversity analysis | Complete |
| `phase9_a2_critical_map.py` | Critical instruction map | Complete |
| `phase9_a3_stepping_stones.py` | Evolutionary stepping stones | Complete |
| `phase9_b1_interpreter.py` | SUBLEQ interpreter transformer | Complete |
| `phase9_b2_n10_landscape.py` | N=10 landscape deep dive | Complete |
| `phase9_b3_curriculum.py` | Curriculum evolution | Complete |
| `phase9_c1_umap.py` | UMAP landscape visualization | Complete |
| `phase9_c2_information.py` | Information-theoretic analysis | Complete |
| `phase9_c3_encoding.py` | Gray code encoding comparison | Complete |
| **Legacy phases** | | |
| `subleq.py` | Interpreter, 10-digit addition, perceptron | Complete |
| `ml_primitives.py` | SUBLEQ-relative complexity hierarchy | Complete |
| `diff_subleq.py` | Differentiable VM, sigmoid branches | Complete |
| `phase3.py` | Soft addresses, modular arithmetic, structure proof | Complete |
| `phase4b_search.py` | Exhaustive + sampling search | Complete |
| `phase5_synthesis.py` | Evolution + RNN synthesis, curriculum | Complete |
| `phase6_modadd.py` | Original mod-add evolution (superseded by 6b) | Complete |
| `phase6b_fixed.py` | Fixed warm-start + cold-start experiments | Complete |
| `phase7_landscape.py` | Fitness landscape analysis (7a-7e) | Complete |

## Framing

This is an empirical study of how representations make programs discoverable or undiscoverable. The apparatus (SUBLEQ) is useful precisely because it is hostile to discovery, making the contrast with continuous parameterizations visible.

The contribution is not the programs but what their discovery reveals about search topology: thin semantic manifolds, mesa-shaped fitness landscapes, control-flow phase constraints, and the effectiveness of compositional decomposition as a navigation strategy.

The deeper observation: transformers succeed not because they are more powerful, but because overparameterization creates wide basins (via weight symmetry) where functional adjacency correlates with Euclidean adjacency. SUBLEQ programs rely on semantic degeneracy (dead code, aliasing) rather than symmetry, producing plateaus but no hills. Measuring that asymmetry is what makes this publishable.
