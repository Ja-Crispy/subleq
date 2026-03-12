"""
Tier 1: Nail the claim.

Experiments:
  1a. Replicate Experiment A (warm-start, protect head) across 20 random seeds.
      Report median, variance, min, max generations to solve.

  1b. Ratio hypothesis: sweep N = 3, 5, 7, 10, 13, 20, 50.
      For each N, run Experiment A × 5 seeds.
      Plot generation count vs fraction of test cases needing reduction.

  1c. Execution trace of discovered program.
      Verify whether self-modification is genuine (code cells written then
      re-read as instructions) or superficial (code cells used as constants).

Usage:
  python tier1_replication.py                    # full run
  python tier1_replication.py --quick            # reduced samples
  python tier1_replication.py --exp 1a           # run only 1a
  python tier1_replication.py --exp 1b           # run only 1b
  python tier1_replication.py --exp 1c           # run only 1c

Output:
  results/tier1_replication.json    — raw numbers
  results/tier1_summary.txt         — human-readable summary
"""

import argparse
import json
import os
import time
import numpy as np
from core import (
    make_mod_add_task, flow_through_seed, known_mod_add_solution,
    run_evolution, evaluate, evaluate_detailed, subleq_trace,
    hamming_distance
)


def ensure_results_dir():
    os.makedirs("results", exist_ok=True)


# ============================================================
# 1a: REPLICATION ACROSS 20 SEEDS
# ============================================================

def experiment_1a(n_seeds=20, pop_size=200, n_gens=2000, N=5):
    """
    Replicate Experiment A (flow-through seed, protect head 0-6)
    across multiple random seeds.
    """
    print("=" * 70)
    print(f"1a: REPLICATION — Experiment A × {n_seeds} seeds (N={N})")
    print(f"    pop={pop_size}, max_gens={n_gens}")
    print("=" * 70)

    task = make_mod_add_task(N=N)
    seed_prog = flow_through_seed(task['n_instr'], task['slots'])

    gen_counts = []
    solved_count = 0
    programs = []

    for trial in range(n_seeds):
        np.random.seed(trial * 137 + 42)  # reproducible but varied
        print(f"\n  --- Trial {trial+1}/{n_seeds} (seed={trial * 137 + 42}) ---")

        prog, fitness, gen = run_evolution(
            task['n_cells'], task['n_instr'], task['output_slot'],
            task['test_cases'], task['mem_template'],
            seeds=[seed_prog], pop_size=pop_size, n_gens=n_gens,
            mut_rate=0.15, protect_head=7, verbose=True
        )

        if gen >= 0:
            gen_counts.append(gen)
            solved_count += 1
            programs.append(prog.tolist())
        else:
            gen_counts.append(n_gens)  # did not solve
            programs.append(None)

        print(f"  Trial {trial+1}: {'SOLVED gen ' + str(gen) if gen >= 0 else 'FAILED'}")

    # Statistics
    gen_counts = np.array(gen_counts)
    solved_gens = gen_counts[gen_counts < n_gens]

    print(f"\n{'='*70}")
    print(f"1a RESULTS (N={N}):")
    print(f"  Solved: {solved_count}/{n_seeds} ({100*solved_count/n_seeds:.0f}%)")
    if len(solved_gens) > 0:
        print(f"  Generations to solve:")
        print(f"    Median: {np.median(solved_gens):.0f}")
        print(f"    Mean:   {np.mean(solved_gens):.0f}")
        print(f"    Std:    {np.std(solved_gens):.0f}")
        print(f"    Min:    {np.min(solved_gens)}")
        print(f"    Max:    {np.max(solved_gens)}")
        print(f"    Q25:    {np.percentile(solved_gens, 25):.0f}")
        print(f"    Q75:    {np.percentile(solved_gens, 75):.0f}")
    print(f"{'='*70}")

    return {
        'N': N,
        'n_seeds': n_seeds,
        'pop_size': pop_size,
        'n_gens': n_gens,
        'solved_count': solved_count,
        'gen_counts': gen_counts.tolist(),
        'median': float(np.median(solved_gens)) if len(solved_gens) > 0 else None,
        'mean': float(np.mean(solved_gens)) if len(solved_gens) > 0 else None,
        'std': float(np.std(solved_gens)) if len(solved_gens) > 0 else None,
        'min': int(np.min(solved_gens)) if len(solved_gens) > 0 else None,
        'max': int(np.max(solved_gens)) if len(solved_gens) > 0 else None,
    }


# ============================================================
# 1b: RATIO HYPOTHESIS — N SWEEP
# ============================================================

def experiment_1b(N_values=None, seeds_per_N=5, pop_size=300, n_gens=5000):
    """
    Sweep N values. For each, run Experiment A × seeds_per_N.
    Test whether difficulty tracks reduction fraction or N.
    """
    if N_values is None:
        N_values = [3, 5, 7, 10, 13, 20]

    print("=" * 70)
    print(f"1b: RATIO HYPOTHESIS — N sweep")
    print(f"    N values: {N_values}")
    print(f"    seeds_per_N={seeds_per_N}, pop={pop_size}, max_gens={n_gens}")
    print("=" * 70)

    results_by_N = {}

    for N in N_values:
        task = make_mod_add_task(N=N)
        seed_prog = flow_through_seed(task['n_instr'], task['slots'])

        print(f"\n{'='*60}")
        print(f"  N={N}: {task['n_total']} test cases, "
              f"{task['n_reduce']} need reduction ({task['reduce_frac']*100:.1f}%)")
        print(f"{'='*60}")

        gens = []
        solved = 0

        for trial in range(seeds_per_N):
            np.random.seed(N * 1000 + trial * 137 + 42)
            print(f"\n    Trial {trial+1}/{seeds_per_N}")

            prog, fitness, gen = run_evolution(
                task['n_cells'], task['n_instr'], task['output_slot'],
                task['test_cases'], task['mem_template'],
                seeds=[seed_prog], pop_size=pop_size, n_gens=n_gens,
                mut_rate=0.15, protect_head=7, verbose=True
            )

            if gen >= 0:
                gens.append(gen)
                solved += 1
            else:
                gens.append(n_gens)

        gens = np.array(gens)
        solved_gens = gens[gens < n_gens]

        results_by_N[N] = {
            'N': N,
            'n_total': task['n_total'],
            'n_reduce': task['n_reduce'],
            'reduce_frac': task['reduce_frac'],
            'solved': solved,
            'seeds': seeds_per_N,
            'gen_counts': gens.tolist(),
            'median': float(np.median(solved_gens)) if len(solved_gens) > 0 else None,
            'mean': float(np.mean(solved_gens)) if len(solved_gens) > 0 else None,
        }

    # Summary table
    print(f"\n{'='*70}")
    print(f"1b RESULTS — Ratio Hypothesis:")
    print(f"{'N':>5s} {'Total':>6s} {'Reduce':>7s} {'Frac':>6s} "
          f"{'Solved':>7s} {'Median':>8s} {'Mean':>8s}")
    print(f"{'-'*55}")

    for N in N_values:
        r = results_by_N[N]
        med_str = f"{r['median']:.0f}" if r['median'] is not None else "N/A"
        mean_str = f"{r['mean']:.0f}" if r['mean'] is not None else "N/A"
        print(f"{N:5d} {r['n_total']:6d} {r['n_reduce']:7d} "
              f"{r['reduce_frac']:6.2f} "
              f"{r['solved']:3d}/{r['seeds']:1d}   "
              f"{med_str:>8s} {mean_str:>8s}")

    print(f"{'='*70}")

    return results_by_N


# ============================================================
# 1c: EXECUTION TRACE ANALYSIS
# ============================================================

def experiment_1c(N=5, prog=None):
    """
    Trace execution of a discovered program to verify
    whether self-modification is genuine.

    If prog is None, runs Experiment A once to get a program.
    """
    print("=" * 70)
    print(f"1c: EXECUTION TRACE ANALYSIS (N={N})")
    print("=" * 70)

    task = make_mod_add_task(N=N)

    if prog is None:
        print("  Running Experiment A to get a program...")
        seed_prog = flow_through_seed(task['n_instr'], task['slots'])
        np.random.seed(42)
        prog, fitness, gen = run_evolution(
            task['n_cells'], task['n_instr'], task['output_slot'],
            task['test_cases'], task['mem_template'],
            seeds=[seed_prog], pop_size=200, n_gens=2000,
            mut_rate=0.15, protect_head=7, verbose=False
        )
        if fitness < 1.0:
            print("  Failed to find a solution. Using known solution instead.")
            prog = known_mod_add_solution(task['n_instr'], task['slots'])

    print(f"\n  Program:")
    for i in range(task['n_instr']):
        print(f"    instr {i:2d} (addr {i*3:2d}): "
              f"({prog[i,0]:2d}, {prog[i,1]:2d}, {prog[i,2]:3d})")

    code_size = task['n_instr'] * 3

    # Pick representative test cases: one without reduction, one with
    cases_to_trace = []
    for inputs_dict, expected in task['test_cases']:
        a = inputs_dict[task['slots']['A']]
        b = inputs_dict[task['slots']['B']]
        needs_reduce = (a + b) >= N
        if not needs_reduce and len([c for c in cases_to_trace if not c[2]]) < 1:
            cases_to_trace.append((inputs_dict, expected, False))
        if needs_reduce and len([c for c in cases_to_trace if c[2]]) < 1:
            cases_to_trace.append((inputs_dict, expected, True))
        if len(cases_to_trace) >= 2:
            break

    results = {}

    for inputs_dict, expected, needs_reduce in cases_to_trace:
        a = inputs_dict[task['slots']['A']]
        b = inputs_dict[task['slots']['B']]
        label = f"a={a}, b={b} ({'reduce' if needs_reduce else 'no reduce'})"

        print(f"\n  --- Trace: {label}, expected={(a+b)%N} ---")

        mem = list(task['mem_template'])
        for i in range(task['n_instr']):
            mem[i * 3] = int(prog[i, 0])
            mem[i * 3 + 1] = int(prog[i, 1])
            mem[i * 3 + 2] = int(prog[i, 2])
        for slot, val in inputs_dict.items():
            mem[slot] = val
        mem[task['output_slot']] = 0

        initial_mem = list(mem)
        result_mem, steps, trace = subleq_trace(mem, max_steps=300)

        print(f"    Steps: {steps}, Result: mem[{task['output_slot']}] = "
              f"{result_mem[task['output_slot']]} (expected {expected})")

        # Track which cells are written and read
        writes = set()
        reads = set()
        code_writes = set()  # writes to code region
        code_reads_after_write = []

        for step_idx, (pc, a_addr, b_addr, c, before, after, branched) in enumerate(trace):
            reads.add(a_addr)
            reads.add(b_addr)
            writes.add(b_addr)

            if b_addr < code_size:
                code_writes.add(b_addr)

            # Check if a_addr was previously written AND is in code region
            if a_addr < code_size and a_addr in writes:
                # This cell was written by a previous instruction
                # AND is now being read as a source operand
                code_reads_after_write.append((step_idx, pc, a_addr))

        print(f"\n    Code region writes: {sorted(code_writes)}")
        print(f"    Code-reads-after-write: {len(code_reads_after_write)}")

        if code_reads_after_write:
            print("    GENUINE SELF-MODIFICATION detected:")
            for step_idx, pc, addr in code_reads_after_write[:10]:
                print(f"      Step {step_idx}: PC={pc}, reads addr {addr} "
                      f"(initially {initial_mem[addr]}, "
                      f"now modified)")
        else:
            # Check if code cells are used as constants (read but never written first)
            code_as_constants = [a for a in reads if a < code_size and a not in code_writes]
            if code_as_constants:
                print(f"    Code cells used as CONSTANTS (read, never written): "
                      f"{sorted(set(code_as_constants))}")
                print("    This is superficial self-modification — "
                      "code cells serve as convenient data, not rewritten instructions.")
            else:
                print("    No self-modification detected. "
                      "Code and data regions are cleanly separated.")

        # Full trace dump (abbreviated)
        print(f"\n    Execution trace ({min(steps, 20)} of {steps} steps):")
        for step_idx, (pc, a_addr, b_addr, c, before, after, branched) in enumerate(trace[:20]):
            instr_num = pc // 3
            branch_str = f"→{c}" if branched else "→next"
            print(f"      [{step_idx:2d}] PC={pc:2d} (i{instr_num:2d}): "
                  f"mem[{b_addr}] -= mem[{a_addr}]: "
                  f"{before} → {after} {branch_str}")

        results[label] = {
            'steps': steps,
            'correct': result_mem[task['output_slot']] == expected,
            'code_writes': sorted(code_writes),
            'n_code_reads_after_write': len(code_reads_after_write),
            'genuine_self_mod': len(code_reads_after_write) > 0,
        }

    return results


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', type=str, default='all',
                        choices=['all', '1a', '1b', '1c'])
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--N', type=int, default=5)
    args = parser.parse_args()

    ensure_results_dir()
    all_results = {}

    if args.exp in ('all', '1a'):
        n_seeds = 5 if args.quick else 20
        pop = 200 if args.quick else 200
        gens = 1000 if args.quick else 2000
        r = experiment_1a(n_seeds=n_seeds, pop_size=pop, n_gens=gens, N=args.N)
        all_results['1a'] = r

    if args.exp in ('all', '1b'):
        N_vals = [3, 5, 7, 13] if args.quick else [3, 5, 7, 10, 13, 20]
        seeds_per = 3 if args.quick else 5
        pop = 300 if args.quick else 300
        gens = 2000 if args.quick else 5000
        r = experiment_1b(N_values=N_vals, seeds_per_N=seeds_per,
                          pop_size=pop, n_gens=gens)
        all_results['1b'] = {str(k): v for k, v in r.items()}

    if args.exp in ('all', '1c'):
        r = experiment_1c(N=args.N)
        all_results['1c'] = {k: v for k, v in r.items()}

    # Save results
    with open("results/tier1_results.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to results/tier1_results.json")


if __name__ == "__main__":
    main()
