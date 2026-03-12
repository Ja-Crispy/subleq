"""
Phase 7: Fitness Landscape Analysis

Empirical characterization of optimization geometry in SUBLEQ program space.

Experiments:
  7a. Fitness autocorrelation under mutation
  7b. Neutral network estimation (random walks preserving fitness)
  7c. Basin volume estimation (hill-climbing from random starts)
  7d. Transition topology: addition → mod-add mutation neighborhoods
  7e. Reward shaping experiment

Usage:
  python phase7_landscape.py
  python phase7_landscape.py --N 5  # mod-add modulus
"""

import argparse
import time
import numpy as np
from collections import defaultdict


# ============================================================
# SUBLEQ INTERPRETER
# ============================================================

def subleq_run(mem, max_steps=200):
    mem = list(mem)
    pc = 0
    for step in range(max_steps):
        if pc < 0 or pc + 2 >= len(mem):
            return mem, step
        a, b, c = mem[pc], mem[pc+1], mem[pc+2]
        if a < 0 or a >= len(mem) or b < 0 or b >= len(mem):
            return mem, step
        mem[b] -= mem[a]
        if mem[b] <= 0:
            if c < 0:
                return mem, step + 1
            pc = c
        else:
            pc += 3
    return mem, max_steps


# ============================================================
# PROGRAM EVALUATION
# ============================================================

def evaluate_program(prog, n_cells, output_slot, test_cases, mem_template=None, max_steps=300):
    """
    Evaluate a program (n_instr, 3) on test cases.
    Returns fraction correct.
    """
    n_instr = prog.shape[0]
    passed = 0
    
    for inputs_dict, expected in test_cases:
        mem = list(mem_template) if mem_template else [0] * n_cells
        for i in range(n_instr):
            mem[i*3] = int(prog[i, 0])
            mem[i*3+1] = int(prog[i, 1])
            mem[i*3+2] = int(prog[i, 2])
        for slot, val in inputs_dict.items():
            mem[slot] = val
        mem[output_slot] = 0
        
        try:
            result_mem, steps = subleq_run(mem, max_steps=max_steps)
            if result_mem[output_slot] == expected:
                passed += 1
        except:
            pass
    
    return passed / len(test_cases)


def mutate_single(prog, n_cells, n_instr):
    """Apply exactly one random mutation to a program."""
    p = prog.copy()
    instr_idx = np.random.randint(0, n_instr)
    field_idx = np.random.randint(0, 3)
    
    if field_idx < 2:  # a or b
        p[instr_idx, field_idx] = np.random.randint(0, n_cells)
    else:  # c (branch target)
        c_values = list(range(-1, n_instr * 3 + 3, 3))
        p[instr_idx, field_idx] = c_values[np.random.randint(0, len(c_values))]
    
    return p


def mutate_k(prog, n_cells, n_instr, k):
    """Apply exactly k random mutations."""
    p = prog.copy()
    for _ in range(k):
        p = mutate_single(p, n_cells, n_instr)
    return p


def hamming_distance(prog1, prog2):
    """Count number of differing address values."""
    return int(np.sum(prog1 != prog2))


# ============================================================
# TASK BUILDERS (from phase6)
# ============================================================

def make_negation_task():
    n_instr = 2
    code_size = n_instr * 3
    n_cells = code_size + 4
    input_slot = code_size
    output_slot = code_size + 1
    test_cases = [({input_slot: x}, -x) for x in [0, 1, 2, 3, 5, 7, 10]]
    return n_cells, n_instr, output_slot, test_cases, None

def make_addition_task():
    n_instr = 8
    code_size = n_instr * 3
    n_cells = code_size + 8
    A, B, T, R, Z = code_size, code_size+1, code_size+2, code_size+3, code_size+4
    test_cases = [({A: a, B: b}, a+b) for a, b in
                  [(1,2), (3,4), (5,5), (0,7), (8,3), (2,1), (6,6), (4,9)]]
    
    # Known solution
    known = np.zeros((n_instr, 3), dtype=np.int32)
    known[0] = [R, R, 3]
    known[1] = [T, T, 6]
    known[2] = [A, T, 9]
    known[3] = [T, R, 12]
    known[4] = [T, T, 15]
    known[5] = [B, T, 18]
    known[6] = [T, R, 21]
    known[7] = [Z, Z, -1]
    
    return n_cells, n_instr, R, test_cases, known

def make_mod_add_task(N=5):
    n_instr = 14
    code_size = n_instr * 3
    A = code_size
    B = code_size + 1
    N_slot = code_size + 2
    T = code_size + 3
    R = code_size + 4
    T2 = code_size + 5
    Z = code_size + 6
    n_cells = code_size + 10
    
    test_cases = [({A: a, B: b}, (a+b) % N) for a in range(N) for b in range(N)]
    
    mem_template = [0] * n_cells
    mem_template[N_slot] = N
    
    # Known solution
    known = np.zeros((n_instr, 3), dtype=np.int32)
    known[0] = [R, R, 3]
    known[1] = [T, T, 6]
    known[2] = [A, T, 9]
    known[3] = [T, R, 12]
    known[4] = [T, T, 15]
    known[5] = [B, T, 18]
    known[6] = [T, R, 21]
    known[7] = [T, T, 24]
    known[8] = [T2, T2, 27]
    known[9] = [N_slot, T2, 30]
    known[10] = [T2, T, 33]
    known[11] = [R, T, 39]      # if N-R <= 0 (R>=N): goto 39 (reduce). Else: fall to 36 (halt)
    known[12] = [Z, Z, -1]      # halt
    known[13] = [N_slot, R, 36]  # R -= N, then goto 36 (halt)
    
    return n_cells, n_instr, R, test_cases, known, mem_template

def make_addition_for_modadd(N=5):
    """Addition solution in the mod-add memory layout (for warm-start analysis)."""
    n_instr = 14
    code_size = n_instr * 3
    A = code_size
    B = code_size + 1
    N_slot = code_size + 2
    T = code_size + 3
    R = code_size + 4
    T2 = code_size + 5
    Z = code_size + 6
    n_cells = code_size + 10
    
    test_cases = [({A: a, B: b}, (a+b) % N) for a in range(N) for b in range(N)]
    mem_template = [0] * n_cells
    mem_template[N_slot] = N
    
    # Addition only (no mod reduction)
    add_prog = np.zeros((n_instr, 3), dtype=np.int32)
    add_prog[0] = [R, R, 3]
    add_prog[1] = [T, T, 6]
    add_prog[2] = [A, T, 9]
    add_prog[3] = [T, R, 12]
    add_prog[4] = [T, T, 15]
    add_prog[5] = [B, T, 18]
    add_prog[6] = [T, R, 21]
    add_prog[7] = [Z, Z, -1]
    for i in range(8, n_instr):
        add_prog[i] = [Z, Z, -1]
    
    return n_cells, n_instr, R, test_cases, add_prog, mem_template


# ============================================================
# 7a: FITNESS AUTOCORRELATION UNDER MUTATION
# ============================================================

def experiment_7a(task_name, n_cells, n_instr, output_slot, test_cases, 
                  known_prog, mem_template=None, n_samples=10000):
    """
    Measure fitness distribution under single mutations of a known solution.
    """
    print(f"\n{'='*60}")
    print(f"7a: Fitness Autocorrelation — {task_name}")
    print(f"{'='*60}")
    
    base_fitness = evaluate_program(known_prog, n_cells, output_slot, test_cases, mem_template)
    print(f"  Base fitness: {base_fitness:.3f}")
    
    # Single mutations
    fitnesses_1 = []
    for _ in range(n_samples):
        mutant = mutate_single(known_prog, n_cells, n_instr)
        f = evaluate_program(mutant, n_cells, output_slot, test_cases, mem_template)
        fitnesses_1.append(f)
    
    fitnesses_1 = np.array(fitnesses_1)
    
    # Statistics
    frac_perfect = np.mean(fitnesses_1 >= 1.0)
    frac_90 = np.mean(fitnesses_1 >= 0.9 * base_fitness)
    frac_50 = np.mean(fitnesses_1 >= 0.5 * base_fitness)
    frac_zero = np.mean(fitnesses_1 == 0.0)
    mean_fitness = np.mean(fitnesses_1)
    
    print(f"\n  Single-mutation statistics ({n_samples} samples):")
    print(f"    Mean fitness:        {mean_fitness:.4f}")
    print(f"    Frac perfect (=1.0): {frac_perfect:.4f}")
    print(f"    Frac ≥90% base:     {frac_90:.4f}")
    print(f"    Frac ≥50% base:     {frac_50:.4f}")
    print(f"    Frac zero:           {frac_zero:.4f}")
    
    # Histogram
    bins = np.linspace(0, 1, 11)
    hist, _ = np.histogram(fitnesses_1, bins=bins)
    print(f"\n  Fitness distribution:")
    for i in range(len(hist)):
        bar = '#' * int(hist[i] / n_samples * 200)
        print(f"    [{bins[i]:.1f}-{bins[i+1]:.1f}): {hist[i]:5d} ({hist[i]/n_samples*100:5.1f}%) {bar}")
    
    # Multi-step mutations
    print(f"\n  Multi-step mutation decay:")
    for k in [1, 2, 3, 5, 10, 20]:
        fs = []
        for _ in range(min(n_samples, 2000)):
            mutant = mutate_k(known_prog, n_cells, n_instr, k)
            f = evaluate_program(mutant, n_cells, output_slot, test_cases, mem_template)
            fs.append(f)
        fs = np.array(fs)
        print(f"    k={k:2d} mutations: mean={np.mean(fs):.4f}, "
              f"frac_perfect={np.mean(fs>=1.0):.4f}, "
              f"frac_zero={np.mean(fs==0):.4f}")
    
    return {
        'base_fitness': base_fitness,
        'mean_1mut': mean_fitness,
        'frac_perfect_1mut': frac_perfect,
        'frac_90_1mut': frac_90,
        'frac_zero_1mut': frac_zero,
    }


# ============================================================
# 7b: NEUTRAL NETWORK ESTIMATION
# ============================================================

def experiment_7b(task_name, n_cells, n_instr, output_slot, test_cases,
                  known_prog, mem_template=None, n_walks=50, max_walk_len=200):
    """
    Random walk along mutations preserving 100% fitness.
    Estimates neutral network size and shape.
    """
    print(f"\n{'='*60}")
    print(f"7b: Neutral Network — {task_name}")
    print(f"{'='*60}")
    
    base_fitness = evaluate_program(known_prog, n_cells, output_slot, test_cases, mem_template)
    if base_fitness < 1.0:
        print(f"  Base fitness {base_fitness:.3f} < 1.0, skipping neutral walk")
        return None
    
    walk_lengths = []
    max_hamming_drifts = []
    distinct_programs = set()
    distinct_programs.add(tuple(known_prog.flatten()))
    
    for walk in range(n_walks):
        current = known_prog.copy()
        steps = 0
        max_drift = 0
        
        for step in range(max_walk_len):
            # Try random mutations until one preserves fitness
            found = False
            for attempt in range(100):
                candidate = mutate_single(current, n_cells, n_instr)
                f = evaluate_program(candidate, n_cells, output_slot, test_cases, mem_template)
                if f >= 1.0:
                    current = candidate
                    steps += 1
                    drift = hamming_distance(known_prog, current)
                    max_drift = max(max_drift, drift)
                    distinct_programs.add(tuple(current.flatten()))
                    found = True
                    break
            
            if not found:
                break  # stuck — no neutral neighbor found
        
        walk_lengths.append(steps)
        max_hamming_drifts.append(max_drift)
    
    walk_lengths = np.array(walk_lengths)
    max_hamming_drifts = np.array(max_hamming_drifts)
    
    print(f"  {n_walks} neutral random walks (max {max_walk_len} steps each):")
    print(f"    Mean walk length:    {np.mean(walk_lengths):.1f}")
    print(f"    Max walk length:     {np.max(walk_lengths)}")
    print(f"    Mean max Hamming:    {np.mean(max_hamming_drifts):.1f}")
    print(f"    Max Hamming drift:   {np.max(max_hamming_drifts)}")
    print(f"    Distinct programs:   {len(distinct_programs)}")
    print(f"    Program size:        {n_instr * 3} values")
    print(f"    Neutral fraction:    ~{len(distinct_programs) / max(1, sum(walk_lengths)):.4f} per step")
    
    return {
        'mean_walk_len': float(np.mean(walk_lengths)),
        'max_walk_len': int(np.max(walk_lengths)),
        'mean_hamming_drift': float(np.mean(max_hamming_drifts)),
        'n_distinct': len(distinct_programs),
    }


# ============================================================
# 7c: BASIN VOLUME ESTIMATION
# ============================================================

def experiment_7c(task_name, n_cells, n_instr, output_slot, test_cases,
                  mem_template=None, n_starts=500, max_hill_steps=100):
    """
    Hill-climbing from random starting programs.
    Estimates basin volume and reachability.
    """
    print(f"\n{'='*60}")
    print(f"7c: Basin Volume — {task_name}")
    print(f"{'='*60}")
    
    c_values = list(range(-1, n_instr * 3 + 3, 3))
    
    final_fitnesses = []
    converged_count = 0
    steps_to_converge = []
    
    for start_idx in range(n_starts):
        # Random program
        prog = np.zeros((n_instr, 3), dtype=np.int32)
        for i in range(n_instr):
            prog[i, 0] = np.random.randint(0, n_cells)
            prog[i, 1] = np.random.randint(0, n_cells)
            prog[i, 2] = c_values[np.random.randint(0, len(c_values))]
        
        current_fitness = evaluate_program(prog, n_cells, output_slot, test_cases, mem_template)
        
        # Greedy hill-climbing
        for step in range(max_hill_steps):
            if current_fitness >= 1.0:
                converged_count += 1
                steps_to_converge.append(step)
                break
            
            # Try n_tries random mutations, take the best
            best_mutant = None
            best_f = current_fitness
            
            n_tries = 20
            for _ in range(n_tries):
                mutant = mutate_single(prog, n_cells, n_instr)
                f = evaluate_program(mutant, n_cells, output_slot, test_cases, mem_template)
                if f > best_f:
                    best_f = f
                    best_mutant = mutant
            
            if best_mutant is not None:
                prog = best_mutant
                current_fitness = best_f
            else:
                break  # stuck at local optimum
        
        final_fitnesses.append(current_fitness)
        
        if (start_idx + 1) % 100 == 0:
            print(f"    {start_idx+1}/{n_starts}: converged={converged_count}, "
                  f"mean_final={np.mean(final_fitnesses):.3f}")
    
    final_fitnesses = np.array(final_fitnesses)
    
    print(f"\n  Hill-climbing from {n_starts} random starts:")
    print(f"    Converged to perfect:  {converged_count}/{n_starts} ({100*converged_count/n_starts:.1f}%)")
    print(f"    Mean final fitness:    {np.mean(final_fitnesses):.4f}")
    print(f"    Median final fitness:  {np.median(final_fitnesses):.4f}")
    if steps_to_converge:
        print(f"    Mean steps to converge: {np.mean(steps_to_converge):.1f}")
    
    # Fitness distribution at convergence
    bins = np.linspace(0, 1, 11)
    hist, _ = np.histogram(final_fitnesses, bins=bins)
    print(f"\n  Final fitness distribution:")
    for i in range(len(hist)):
        bar = '#' * int(hist[i] / n_starts * 100)
        print(f"    [{bins[i]:.1f}-{bins[i+1]:.1f}): {hist[i]:4d} ({hist[i]/n_starts*100:5.1f}%) {bar}")
    
    return {
        'converged_frac': converged_count / n_starts,
        'mean_final': float(np.mean(final_fitnesses)),
        'median_final': float(np.median(final_fitnesses)),
    }


# ============================================================
# 7d: TRANSITION TOPOLOGY (addition → mod-add)
# ============================================================

def experiment_7d(N=5, n_samples_per_k=5000):
    """
    Analyze the fitness landscape around an addition solution
    when evaluated on mod-add test cases.
    
    Key question: is there a fitness gradient path from addition to mod-add?
    """
    print(f"\n{'='*60}")
    print(f"7d: Transition Topology — addition → mod-add (N={N})")
    print(f"{'='*60}")
    
    n_cells, n_instr, R, test_cases, add_prog, mem_template = make_addition_for_modadd(N)
    
    # Also get the known mod-add solution
    _, _, _, _, mod_prog, _ = make_mod_add_task(N)
    
    # Fitness of addition program on mod-add task
    add_fitness = evaluate_program(add_prog, n_cells, R, test_cases, mem_template)
    mod_fitness = evaluate_program(mod_prog, n_cells, R, test_cases, mem_template)
    
    print(f"  Addition program on mod-add task: {add_fitness:.3f} ({add_fitness*N*N:.0f}/{N*N})")
    print(f"  Known mod-add solution:           {mod_fitness:.3f} ({mod_fitness*N*N:.0f}/{N*N})")
    print(f"  Hamming distance (add→mod):        {hamming_distance(add_prog, mod_prog)}")
    
    # Random baseline
    random_fitnesses = []
    c_values = list(range(-1, n_instr * 3 + 3, 3))
    for _ in range(2000):
        prog = np.zeros((n_instr, 3), dtype=np.int32)
        for i in range(n_instr):
            prog[i, 0] = np.random.randint(0, n_cells)
            prog[i, 1] = np.random.randint(0, n_cells)
            prog[i, 2] = c_values[np.random.randint(0, len(c_values))]
        f = evaluate_program(prog, n_cells, R, test_cases, mem_template)
        random_fitnesses.append(f)
    random_mean = np.mean(random_fitnesses)
    print(f"  Random program baseline:          {random_mean:.4f}")
    
    # k-mutation neighborhoods of addition program
    print(f"\n  Mutation neighborhoods of addition solution:")
    print(f"  {'k':>4s} {'mean':>8s} {'max':>8s} {'>base':>8s} {'=base':>8s} {'<base':>8s}")
    
    best_seen = add_fitness
    best_prog_seen = add_prog.copy()
    
    for k in [1, 2, 3, 4, 5, 8, 10, 15, 20]:
        fs = []
        for _ in range(n_samples_per_k):
            mutant = mutate_k(add_prog, n_cells, n_instr, k)
            f = evaluate_program(mutant, n_cells, R, test_cases, mem_template)
            fs.append(f)
            if f > best_seen:
                best_seen = f
                best_prog_seen = mutant.copy()
        
        fs = np.array(fs)
        frac_better = np.mean(fs > add_fitness + 0.01)
        frac_same = np.mean(np.abs(fs - add_fitness) <= 0.01)
        frac_worse = np.mean(fs < add_fitness - 0.01)
        
        print(f"  {k:4d} {np.mean(fs):8.4f} {np.max(fs):8.4f} "
              f"{frac_better:8.4f} {frac_same:8.4f} {frac_worse:8.4f}")
    
    print(f"\n  Best fitness found in any neighborhood: {best_seen:.4f}")
    if best_seen > add_fitness + 0.01:
        print(f"  FITNESS IMPROVEMENT FOUND. Gradient path may exist.")
        print(f"  Improved program:")
        for i in range(n_instr):
            if not np.array_equal(best_prog_seen[i], add_prog[i]):
                print(f"    instr {i}: {add_prog[i]} → {best_prog_seen[i]}")
    else:
        print(f"  NO improvement found. Fitness valley confirmed.")
    
    # Targeted analysis: only mutate instructions 8-13 (the reduction block)
    print(f"\n  Targeted mutations (instructions 8-13 only):")
    for k in [1, 2, 3, 5, 10]:
        fs = []
        for _ in range(n_samples_per_k):
            mutant = add_prog.copy()
            for _ in range(k):
                instr_idx = np.random.randint(8, n_instr)
                field_idx = np.random.randint(0, 3)
                if field_idx < 2:
                    mutant[instr_idx, field_idx] = np.random.randint(0, n_cells)
                else:
                    mutant[instr_idx, field_idx] = c_values[np.random.randint(0, len(c_values))]
            f = evaluate_program(mutant, n_cells, R, test_cases, mem_template)
            fs.append(f)
            if f > best_seen:
                best_seen = f
                best_prog_seen = mutant.copy()
        
        fs = np.array(fs)
        frac_better = np.mean(fs > add_fitness + 0.01)
        print(f"    k={k:2d}: mean={np.mean(fs):.4f}, max={np.max(fs):.4f}, "
              f"frac_better={frac_better:.4f}")
    
    print(f"\n  Best fitness (targeted): {best_seen:.4f}")
    if best_seen > add_fitness + 0.01:
        print(f"  Improvement via tail-only mutation. Branch discoverable locally.")
    
    return {
        'add_fitness': add_fitness,
        'best_neighborhood': best_seen,
        'random_baseline': random_mean,
        'hamming_to_solution': hamming_distance(add_prog, mod_prog),
    }


# ============================================================
# 7e: REWARD SHAPING EXPERIMENT
# ============================================================

def experiment_7e(N=5, n_gens=1000, pop_size=300):
    """
    Compare evolution with/without reward shaping on mod-add.
    
    Shaped reward: partial credit for:
    - Correct sum (before reduction) on any test case
    - Correct mod result on any test case
    - Bonus for reduction cases (a+b >= N) that are correct
    """
    print(f"\n{'='*60}")
    print(f"7e: Reward Shaping — mod-add (N={N})")
    print(f"{'='*60}")
    
    n_cells, n_instr, R, test_cases, add_prog, mem_template = make_addition_for_modadd(N)
    A_slot = n_instr * 3
    B_slot = A_slot + 1
    
    def shaped_fitness(prog):
        """Shaped reward with partial credit."""
        n_total = len(test_cases)
        exact_correct = 0
        sum_correct = 0  # correct unreduced sum
        reduction_correct = 0  # correct among cases needing reduction
        n_reduction = 0
        
        for inputs_dict, expected in test_cases:
            mem = list(mem_template)
            for i in range(n_instr):
                mem[i*3] = int(prog[i, 0])
                mem[i*3+1] = int(prog[i, 1])
                mem[i*3+2] = int(prog[i, 2])
            for slot, val in inputs_dict.items():
                mem[slot] = val
            mem[R] = 0
            
            a_val = inputs_dict[A_slot]
            b_val = inputs_dict[B_slot]
            needs_reduction = (a_val + b_val) >= N
            
            try:
                result_mem, steps = subleq_run(mem, max_steps=300)
                result = result_mem[R]
                
                if result == expected:
                    exact_correct += 1
                if result == a_val + b_val:
                    sum_correct += 1
                if needs_reduction:
                    n_reduction += 1
                    if result == expected:
                        reduction_correct += 1
            except:
                if needs_reduction:
                    n_reduction += 1
        
        # Composite reward
        exact_frac = exact_correct / n_total
        sum_frac = sum_correct / n_total
        reduction_frac = reduction_correct / max(1, n_reduction)
        
        # Weighted: exact is primary, sum gives partial credit, reduction bonus
        return 0.6 * exact_frac + 0.2 * sum_frac + 0.2 * reduction_frac
    
    def flat_fitness(prog):
        return evaluate_program(prog, n_cells, R, test_cases, mem_template)
    
    # Run mini-evolution with both fitness functions
    c_values = list(range(-1, n_instr * 3 + 3, 3))
    
    for fitness_name, fitness_fn in [("flat", flat_fitness), ("shaped", shaped_fitness)]:
        print(f"\n  --- {fitness_name.upper()} reward ---")
        
        # Initialize from addition solution
        pop = np.zeros((pop_size, n_instr, 3), dtype=np.int32)
        for i in range(pop_size):
            pop[i] = add_prog.copy()
            if i > 0:  # mutate all but first
                for _ in range(np.random.randint(1, 6)):
                    instr_idx = np.random.randint(7, n_instr)  # only mutate tail
                    field_idx = np.random.randint(0, 3)
                    if field_idx < 2:
                        pop[i, instr_idx, field_idx] = np.random.randint(0, n_cells)
                    else:
                        pop[i, instr_idx, field_idx] = c_values[np.random.randint(0, len(c_values))]
        
        best_ever = 0.0
        best_exact_ever = 0.0
        
        for gen in range(n_gens):
            # Evaluate
            fitnesses = np.array([fitness_fn(pop[i]) for i in range(pop_size)])
            exact_fitnesses = np.array([flat_fitness(pop[i]) for i in range(pop_size)])
            
            best_idx = np.argmax(fitnesses)
            best_f = fitnesses[best_idx]
            best_exact = exact_fitnesses[best_idx]
            best_ever = max(best_ever, best_f)
            best_exact_ever = max(best_exact_ever, np.max(exact_fitnesses))
            
            if gen % (n_gens // 10) == 0 or best_exact_ever >= 1.0:
                print(f"    gen {gen:4d}: best_shaped={best_f:.3f}, "
                      f"best_exact={best_exact_ever:.3f}, avg={np.mean(fitnesses):.3f}")
            
            if best_exact_ever >= 1.0:
                print(f"    SOLVED at gen {gen}!")
                break
            
            # Selection + mutation
            new_pop = np.zeros_like(pop)
            # Elitism
            elite_idx = np.argsort(fitnesses)[-max(1, pop_size//20):]
            for i, idx in enumerate(elite_idx):
                new_pop[i] = pop[idx].copy()
            
            for i in range(len(elite_idx), pop_size):
                # Tournament
                t_idx = np.random.randint(0, pop_size, 5)
                winner = t_idx[np.argmax(fitnesses[t_idx])]
                child = pop[winner].copy()
                
                # Mutate (prefer tail)
                for _ in range(np.random.randint(1, 4)):
                    instr_idx = np.random.randint(0, n_instr)
                    # 70% chance of mutating tail (instructions 7+)
                    if np.random.random() < 0.7:
                        instr_idx = np.random.randint(7, n_instr)
                    field_idx = np.random.randint(0, 3)
                    if field_idx < 2:
                        child[instr_idx, field_idx] = np.random.randint(0, n_cells)
                    else:
                        child[instr_idx, field_idx] = c_values[np.random.randint(0, len(c_values))]
                
                new_pop[i] = child
            
            pop = new_pop
        
        print(f"  Final best exact fitness: {best_exact_ever:.3f}")


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--N', type=int, default=5)
    parser.add_argument('--quick', action='store_true', help='Reduced sample counts')
    args = parser.parse_args()
    
    scale = 0.2 if args.quick else 1.0
    
    print("=" * 60)
    print("PHASE 7: FITNESS LANDSCAPE ANALYSIS")
    print("=" * 60)
    
    # --- 7a: Autocorrelation ---
    
    # Negation
    nc, ni, out, tc, known = make_negation_task()
    if known is None:
        # Build known negation
        known = np.zeros((ni, 3), dtype=np.int32)
        known[0] = [nc-4, nc-3, -1]  # sub input from output, halt
        # Actually just use a simple one:
        known[0] = [out-1, out-1, 3]  # clear output... nah, for 2 instr in 10 cells
        # Use search result: ((0, 1, -1), (input, output, -1))
        known[0] = [0, 1, -1]
        known[1] = [nc-4, nc-3, -1]
    
    # Use tasks with known solutions
    nc_a, ni_a, out_a, tc_a, known_a = make_addition_task()
    experiment_7a("Addition", nc_a, ni_a, out_a, tc_a, known_a,
                  n_samples=int(10000 * scale))
    
    nc_m, ni_m, out_m, tc_m, known_m, mt_m = make_mod_add_task(args.N)
    experiment_7a("Mod-Add (N={})".format(args.N), nc_m, ni_m, out_m, tc_m, known_m, mt_m,
                  n_samples=int(10000 * scale))
    
    # --- 7b: Neutral networks ---
    experiment_7b("Addition", nc_a, ni_a, out_a, tc_a, known_a,
                  n_walks=int(50 * scale), max_walk_len=200)
    
    experiment_7b("Mod-Add (N={})".format(args.N), nc_m, ni_m, out_m, tc_m, known_m, mt_m,
                  n_walks=int(50 * scale), max_walk_len=200)
    
    # --- 7c: Basin volume ---
    experiment_7c("Addition", nc_a, ni_a, out_a, tc_a,
                  n_starts=int(500 * scale), max_hill_steps=100)
    
    # --- 7d: Transition topology ---
    experiment_7d(N=args.N, n_samples_per_k=int(5000 * scale))
    
    # --- 7e: Reward shaping ---
    experiment_7e(N=args.N, n_gens=int(1000 * scale), pop_size=200)
    
    print("\n" + "=" * 60)
    print("LANDSCAPE ANALYSIS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
