# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Summary

Empirical study of optimization geometry in discrete vs continuous program spaces. Uses SUBLEQ (one-instruction-set computer: `mem[b] -= mem[a]; if mem[b] <= 0: goto c`) as an experimental microscope to characterize why SGD discovers transformer solutions easily but cannot discover equivalent minimal programs.

Core finding: searchability depends on how representations embed semantic neighborhoods, not representation size. SUBLEQ space has zero basin from random starts, huge neutral networks on-manifold, and catastrophic failure off-manifold (thin semantic manifold signature).

## Commands

```bash
# Dependencies
pip install numpy
pip install torch          # only for tier2_transformer.py

# Verify everything works
python core.py             # should print nothing
python tier1_replication.py --quick --exp 1c
python tier2_transformer.py --quick
python tier3_extensions.py --quick --exp 3c

# Full experiment runs (output to results/)
python tier1_replication.py --exp 1a          # replication (20 seeds)
python tier1_replication.py --exp 1b          # N-scaling sweep
python tier1_replication.py --exp 1c          # execution trace analysis
python tier2_transformer.py --device cuda     # transformer comparison
python tier3_extensions.py --exp 3a           # deeper composition
python tier3_extensions.py --exp 3b           # prefix preservation
python tier3_extensions.py --exp 3c           # semantic damage curves

# Legacy phase scripts (standalone, each has own SUBLEQ interpreter copy)
python phases/phase6b_fixed.py --N 5 --pop 2000 --gens 10000
python phases/phase7_landscape.py --N 5
```

All experiment scripts accept `--quick` for reduced runs. Results are JSON in `results/`.

## Architecture

### Two-era codebase

**Phase files** (`phases/phase3.py` through `phases/phase9_c3_encoding.py`): The original research trail. Each is self-contained with its own SUBLEQ interpreter copy. These are frozen artifacts — the progression of discovery matters. Don't refactor them to share code.

**Tier files** (`core.py`, `tier1_replication.py`, `tier2_transformer.py`, `tier3_extensions.py`): The clean experiment suite built after the research solidified. All tier files import from `core.py`.

### core.py — shared infrastructure

Everything the tier scripts need:
- `subleq_run(mem, max_steps)` / `subleq_trace(mem, max_steps)` — interpreter and trace variant
- `evaluate(prog, n_cells, output_slot, test_cases, ...)` — fitness as fraction correct (0.0–1.0)
- `evaluate_detailed(...)` — per-test-case results
- `mutate_single()` / `mutate_k()` — point mutations respecting `protect_head`
- `Evolver` class — tournament selection, crossover, elitism, head protection
- `run_evolution(...)` — high-level wrapper returning `(best_program, best_fitness, gen_solved)`
- `make_mod_add_task(N)` — builds test cases, memory template, slot addresses for (a+b) mod N
- `flow_through_seed()` / `known_mod_add_solution()` — seed programs

Programs are `np.ndarray` of shape `(n_instr, 3)` with dtype `int32`. Memory is a flat int list where code occupies `[0..n_instr*3)` and data slots follow.

### Key domain concepts

- **Protect head**: Freeze instructions 0–6 (addition circuit) during evolution, only mutate instruction 7+. This is manifold factorization — the key technique that made mod-add solvable.
- **Flow-through seed**: Addition program without a halt at instruction 7, so execution falls through into the evolvable tail. Critical distinction from the original seed that halted early and made the tail unreachable.
- **Memory layout**: Code and data share flat memory. Slot names (A, B, N, T, R, T2, Z) returned by `make_mod_add_task()['slots']` map to addresses after the code region.
- **Self-modifying code**: SUBLEQ has no data section — code addresses are valid data. Programs discovered by evolution routinely alias code cells as data, which may or may not constitute genuine self-modification (requires trace analysis).

### subleq.py — original interpreter and programs

Contains `SubleqAssembler`, hand-written 10-digit addition (215 instructions), and perceptron forward pass (47 instructions). Uses a different interpreter signature than `core.py` (`max_steps=1_000_000`, raises on timeout, supports `trace` and `halt_addr` kwargs).

### ml_primitives.py — complexity hierarchy

Uses its own `SubleqProgram` assembler. Implements ReLU, abs, multiply, dot product, MLP forward pass in SUBLEQ. Establishes instruction-set-relative complexity (not intrinsic lower bounds).

### diff_subleq.py — differentiable VM

Sigmoid branch relaxation, soft PC distribution, numerical gradients. Pure numpy. Demonstrates that continuous relaxation cannot bridge the discretization gap.

## Conventions

- Phase files are historical artifacts: each self-contains its interpreter. Don't consolidate.
- Tier files are the publishable experiment suite: always import from `core.py`.
- Test cases are `[(inputs_dict, expected_value), ...]` where `inputs_dict` maps memory slot addresses to values.
- Fitness is always fraction correct (0.0–1.0). A program is "solved" at fitness 1.0.
- Evolution seed programs use the flow-through pattern (no early halt) to keep the tail reachable.
