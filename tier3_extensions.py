"""
Tier 3: Extensions.

  3a. Deeper composition: freeze mod-add, evolve mod-multiply.
      Tests whether "protect head, evolve tail" generalizes.

  3b. Execution prefix preservation under mutation.
      For each mutation, measure how many execution steps match
      the original trace before diverging. Finer-grained than fitness.

  3c. Semantic damage vs syntactic distance.
      Distribution of fitness degradation as a function of Hamming distance.

Usage:
  python tier3_extensions.py                    # full run
  python tier3_extensions.py --quick
  python tier3_extensions.py --exp 3a           # composition only
  python tier3_extensions.py --exp 3b           # prefix only
  python tier3_extensions.py --exp 3c           # damage only

Output:
  results/tier3_results.json
"""

import argparse
import json
import os
import time
import numpy as np
from core import (
    make_mod_add_task, known_mod_add_solution, flow_through_seed,
    run_evolution, evaluate, subleq_run, subleq_trace,
    mutate_single, mutate_k, hamming_distance, Evolver
)


def ensure_results_dir():
    os.makedirs("results", exist_ok=True)


# ============================================================
# 3a: DEEPER COMPOSITION — MOD-MULTIPLY
# ============================================================

def make_mod_multiply_task(N=5, n_instr=30, n_extra=6):
    """
    Modular multiplication: y = (a * b) mod N.

    Algorithm: repeated addition.
      R = 0
      loop b times: R = (R + a) mod N
      output R

    This requires mod-add as a subroutine.

    Memory layout:
      Code: 0 .. (n_instr*3 - 1)
      Data: A, B, N, T, R, T2, Z, counter, temp2, ...
    """
    code_size = n_instr * 3
    A = code_size
    B = code_size + 1
    N_slot = code_size + 2
    T = code_size + 3
    R = code_size + 4
    T2 = code_size + 5
    Z = code_size + 6
    counter = code_size + 7
    temp2 = code_size + 8
    n_cells = code_size + 9 + n_extra

    # Only test small inputs to keep evaluation fast
    test_cases = [({A: a, B: b}, (a * b) % N)
                  for a in range(N) for b in range(min(N, 5))]

    mem_template = [0] * n_cells
    mem_template[N_slot] = N

    slots = {'A': A, 'B': B, 'N': N_slot, 'T': T, 'R': R,
             'T2': T2, 'Z': Z, 'counter': counter, 'temp2': temp2}

    return {
        'N': N,
        'n_cells': n_cells,
        'n_instr': n_instr,
        'output_slot': R,
        'test_cases': test_cases,
        'mem_template': mem_template,
        'slots': slots,
    }


def mod_add_as_prefix(n_instr_total, slots):
    """
    Known mod-add program in the first 14 instructions.
    Remaining instructions available for evolution.
    """
    A, B, N_slot, T, R, T2, Z = (
        slots['A'], slots['B'], slots['N'], slots['T'],
        slots['R'], slots['T2'], slots['Z'])

    prog = np.zeros((n_instr_total, 3), dtype=np.int32)

    # Mod-add in instructions 0-13 (same as known solution)
    prog[0] = [R, R, 3]
    prog[1] = [T, T, 6]
    prog[2] = [A, T, 9]
    prog[3] = [T, R, 12]
    prog[4] = [T, T, 15]
    prog[5] = [B, T, 18]
    prog[6] = [T, R, 21]
    prog[7] = [T, T, 24]
    prog[8] = [T2, T2, 27]
    prog[9] = [N_slot, T2, 30]
    prog[10] = [T2, T, 33]
    prog[11] = [R, T, 39]
    prog[12] = [Z, Z, -1]  # halt — evolution needs to change this
    prog[13] = [N_slot, R, 36]

    # Fill rest with no-ops that fall through
    for i in range(14, n_instr_total - 1):
        prog[i] = [Z, Z, (i + 1) * 3]
    prog[n_instr_total - 1] = [Z, Z, -1]  # halt

    return prog


def experiment_3a(N=5, pop_size=500, n_gens=5000):
    """
    Test deeper composition: can we evolve mod-multiply by
    freezing a mod-add prefix and evolving the rest?

    Note: mod-multiply = repeated mod-add in a loop.
    This requires evolution to discover:
      1. A loop counter (decrement B, branch if > 0)
      2. Accumulation into R using the mod-add subroutine
      3. Proper termination

    This is significantly harder than mod-add because it needs a LOOP,
    not just a conditional branch.
    """
    print("=" * 70)
    print(f"3a: DEEPER COMPOSITION — mod-multiply (N={N})")
    print("=" * 70)

    task = make_mod_multiply_task(N=N, n_instr=30)

    print(f"  Task: (a * b) mod {N}")
    print(f"  Test cases: {len(task['test_cases'])}")
    print(f"  Instructions: {task['n_instr']} (14 for mod-add, 16 for loop)")
    print(f"  Memory cells: {task['n_cells']}")

    # Seed: mod-add prefix + random tail
    prefix = mod_add_as_prefix(task['n_instr'], task['slots'])

    # First verify: does the prefix compute (a + b) mod N correctly?
    # (It should, for the first iteration)
    modadd_task = make_mod_add_task(N=N)
    prefix_on_add = evaluate(prefix[:14], modadd_task['n_cells'],
                             modadd_task['output_slot'],
                             modadd_task['test_cases'],
                             modadd_task['mem_template'])
    print(f"  Prefix (mod-add) accuracy: {prefix_on_add:.3f}")

    # Now check: what does the prefix score on mod-multiply?
    prefix_on_mul = evaluate(prefix, task['n_cells'], task['output_slot'],
                             task['test_cases'], task['mem_template'])
    print(f"  Prefix on mod-multiply: {prefix_on_mul:.3f}")
    print(f"  (This is the fraction where a*b mod N = (a+b) mod N, "
          f"i.e. where b=1)")

    # Experiment A: protect mod-add head, evolve tail
    print(f"\n  --- Protect mod-add (instr 0-13), evolve tail ---")
    prog_a, reward_a, gen_a = run_evolution(
        task['n_cells'], task['n_instr'], task['output_slot'],
        task['test_cases'], task['mem_template'],
        seeds=[prefix], pop_size=pop_size, n_gens=n_gens,
        mut_rate=0.15, protect_head=14, verbose=True
    )

    # Experiment B: cold start
    print(f"\n  --- Cold start ---")
    prog_b, reward_b, gen_b = run_evolution(
        task['n_cells'], task['n_instr'], task['output_slot'],
        task['test_cases'], task['mem_template'],
        seeds=None, pop_size=pop_size, n_gens=n_gens,
        mut_rate=0.15, protect_head=0, verbose=True
    )

    print(f"\n  Results:")
    print(f"    Warm-start: {reward_a:.3f} "
          f"{'(SOLVED gen ' + str(gen_a) + ')' if gen_a >= 0 else '(not solved)'}")
    print(f"    Cold start: {reward_b:.3f} "
          f"{'(SOLVED gen ' + str(gen_b) + ')' if gen_b >= 0 else '(not solved)'}")

    return {
        'N': N,
        'warm_reward': reward_a,
        'warm_gen': gen_a,
        'cold_reward': reward_b,
        'cold_gen': gen_b,
    }


# ============================================================
# 3b: EXECUTION PREFIX PRESERVATION
# ============================================================

def experiment_3b(N=5, n_samples=5000):
    """
    For each single mutation, compare execution traces.
    Measure: number of steps matching the original before divergence.

    This is finer-grained than fitness because two programs with
    the same fitness may diverge at different points in execution.
    """
    print(f"\n{'='*70}")
    print(f"3b: EXECUTION PREFIX PRESERVATION (N={N})")
    print("=" * 70)

    task = make_mod_add_task(N=N)
    prog = known_mod_add_solution(task['n_instr'], task['slots'])

    # Get reference traces for a few test cases
    ref_cases = []
    for inputs_dict, expected in task['test_cases'][:5]:
        mem = list(task['mem_template'])
        for i in range(task['n_instr']):
            mem[i * 3] = int(prog[i, 0])
            mem[i * 3 + 1] = int(prog[i, 1])
            mem[i * 3 + 2] = int(prog[i, 2])
        for slot, val in inputs_dict.items():
            mem[slot] = val
        mem[task['output_slot']] = 0

        _, steps, trace = subleq_trace(mem, max_steps=300)
        ref_cases.append((inputs_dict, expected, trace))

    print(f"  Reference traces: {len(ref_cases)} test cases")
    print(f"  Trace lengths: {[len(t[2]) for t in ref_cases]}")

    # Mutate and compare
    prefix_lengths = []
    fitness_values = []

    for _ in range(n_samples):
        mutant = mutate_single(prog, task['n_cells'], task['n_instr'])
        f = evaluate(mutant, task['n_cells'], task['output_slot'],
                     task['test_cases'], task['mem_template'])
        fitness_values.append(f)

        # Compare trace prefix for first test case
        inputs_dict, expected, ref_trace = ref_cases[0]
        mem = list(task['mem_template'])
        for i in range(task['n_instr']):
            mem[i * 3] = int(mutant[i, 0])
            mem[i * 3 + 1] = int(mutant[i, 1])
            mem[i * 3 + 2] = int(mutant[i, 2])
        for slot, val in inputs_dict.items():
            mem[slot] = val
        mem[task['output_slot']] = 0

        _, _, mut_trace = subleq_trace(mem, max_steps=300)

        # Count matching prefix
        match_len = 0
        for j in range(min(len(ref_trace), len(mut_trace))):
            # Compare: same PC, same operation result
            if (ref_trace[j][0] == mut_trace[j][0] and     # same PC
                ref_trace[j][5] == mut_trace[j][5] and     # same result
                ref_trace[j][6] == mut_trace[j][6]):        # same branch
                match_len += 1
            else:
                break

        prefix_lengths.append(match_len)

    prefix_lengths = np.array(prefix_lengths)
    fitness_values = np.array(fitness_values)
    ref_len = len(ref_cases[0][2])

    print(f"\n  Single-mutation prefix preservation ({n_samples} samples):")
    print(f"    Reference trace length: {ref_len}")
    print(f"    Mean prefix match:  {np.mean(prefix_lengths):.1f} / {ref_len}")
    print(f"    Median prefix match: {np.median(prefix_lengths):.0f}")
    print(f"    Frac full match:    {np.mean(prefix_lengths >= ref_len):.4f}")
    print(f"    Frac >= 50%:        {np.mean(prefix_lengths >= ref_len * 0.5):.4f}")
    print(f"    Frac == 0:          {np.mean(prefix_lengths == 0):.4f}")

    # Correlation between prefix length and fitness
    corr = np.corrcoef(prefix_lengths, fitness_values)[0, 1]
    print(f"\n    Correlation (prefix_length, fitness): {corr:.4f}")

    # Breakdown by fitness bracket
    print(f"\n  Prefix length by fitness bracket:")
    for lo, hi in [(0, 0.01), (0.01, 0.5), (0.5, 0.9), (0.9, 0.999), (0.999, 1.01)]:
        mask = (fitness_values >= lo) & (fitness_values < hi)
        if mask.sum() > 0:
            print(f"    fitness [{lo:.2f}, {hi:.2f}): "
                  f"n={mask.sum():5d}, "
                  f"mean_prefix={np.mean(prefix_lengths[mask]):5.1f}, "
                  f"median={np.median(prefix_lengths[mask]):5.0f}")

    return {
        'ref_trace_len': ref_len,
        'mean_prefix': float(np.mean(prefix_lengths)),
        'median_prefix': float(np.median(prefix_lengths)),
        'frac_full_match': float(np.mean(prefix_lengths >= ref_len)),
        'correlation': float(corr),
    }


# ============================================================
# 3c: SEMANTIC DAMAGE vs SYNTACTIC DISTANCE
# ============================================================

def experiment_3c(N=5, n_samples_per_k=2000, max_k=30):
    """
    For k = 1..max_k mutations, measure fitness distribution.
    Characterize: how does semantic damage scale with syntactic distance?
    """
    print(f"\n{'='*70}")
    print(f"3c: SEMANTIC DAMAGE vs SYNTACTIC DISTANCE (N={N})")
    print("=" * 70)

    task = make_mod_add_task(N=N)
    prog = known_mod_add_solution(task['n_instr'], task['slots'])
    prog_size = task['n_instr'] * 3

    ks = list(range(1, min(max_k + 1, prog_size + 1)))
    results_by_k = {}

    print(f"\n  {'k':>4s} {'k/size':>7s} {'mean':>8s} {'std':>8s} "
          f"{'p100':>6s} {'p90':>6s} {'p50':>6s} {'p0':>6s}")
    print(f"  {'-'*60}")

    for k in ks:
        fits = []
        for _ in range(n_samples_per_k):
            mutant = mutate_k(prog, task['n_cells'], task['n_instr'], k)
            f = evaluate(mutant, task['n_cells'], task['output_slot'],
                         task['test_cases'], task['mem_template'])
            fits.append(f)

        fits = np.array(fits)
        results_by_k[k] = {
            'mean': float(np.mean(fits)),
            'std': float(np.std(fits)),
            'frac_100': float(np.mean(fits >= 1.0)),
            'frac_90': float(np.mean(fits >= 0.9)),
            'frac_50': float(np.mean(fits >= 0.5)),
            'frac_0': float(np.mean(fits < 0.01)),
        }

        print(f"  {k:4d} {k/prog_size:7.3f} "
              f"{np.mean(fits):8.4f} {np.std(fits):8.4f} "
              f"{np.mean(fits>=1.0):6.3f} {np.mean(fits>=0.9):6.3f} "
              f"{np.mean(fits>=0.5):6.3f} {np.mean(fits<0.01):6.3f}")

    # Compute "half-life" — k at which mean fitness drops to 0.5
    half_life = None
    for k in ks:
        if results_by_k[k]['mean'] < 0.5:
            half_life = k
            break

    # Compute "lethal dose" — k at which frac_perfect drops below 1%
    lethal_dose = None
    for k in ks:
        if results_by_k[k]['frac_100'] < 0.01:
            lethal_dose = k
            break

    print(f"\n  Program size: {prog_size} values")
    print(f"  Fitness half-life: k={half_life} "
          f"({half_life/prog_size:.3f} of program)" if half_life else
          f"  Fitness half-life: >{max_k}")
    print(f"  Lethal dose (frac_perfect < 1%): k={lethal_dose} "
          f"({lethal_dose/prog_size:.3f} of program)" if lethal_dose else
          f"  Lethal dose: >{max_k}")

    return {
        'program_size': prog_size,
        'half_life_k': half_life,
        'lethal_dose_k': lethal_dose,
        'results_by_k': results_by_k,
    }


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', type=str, default='all',
                        choices=['all', '3a', '3b', '3c'])
    parser.add_argument('--N', type=int, default=5)
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()

    ensure_results_dir()
    all_results = {}

    if args.exp in ('all', '3a'):
        pop = 200 if args.quick else 500
        gens = 1000 if args.quick else 5000
        r = experiment_3a(N=args.N, pop_size=pop, n_gens=gens)
        all_results['3a'] = r

    if args.exp in ('all', '3b'):
        n_samples = 1000 if args.quick else 5000
        r = experiment_3b(N=args.N, n_samples=n_samples)
        all_results['3b'] = r

    if args.exp in ('all', '3c'):
        n_per = 500 if args.quick else 2000
        max_k = 15 if args.quick else 30
        r = experiment_3c(N=args.N, n_samples_per_k=n_per, max_k=max_k)
        all_results['3c'] = r

    with open("results/tier3_results.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to results/tier3_results.json")


if __name__ == "__main__":
    main()
