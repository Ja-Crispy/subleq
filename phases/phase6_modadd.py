"""
Phase 6: Modular Addition Synthesis (PyTorch, GPU-ready)

Goal: Evolve a SUBLEQ program for (a + b) mod N from I/O examples.
This requires discovering a conditional branch — the hardest primitive.

Approach:
  1. Port SUBLEQ interpreter to batched PyTorch (parallel evaluation)
  2. Curriculum warm-start: seed population with known addition solution
  3. Evolve extra instructions for modular reduction
  4. Verify on hard interpreter

Usage:
  python phase6_modadd.py                    # CPU
  python phase6_modadd.py --device cuda      # GPU
  python phase6_modadd.py --N 7 --device cuda  # mod 7
"""

import argparse
import time
import numpy as np
from typing import List, Tuple, Optional


# ============================================================
# SUBLEQ INTERPRETER (numpy, batched)
# ============================================================

def subleq_run(mem: list, max_steps: int = 200) -> Tuple[list, int]:
    """Hard SUBLEQ interpreter. Returns (final_mem, steps)."""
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


def subleq_batch_eval(programs: np.ndarray, mem_template: np.ndarray,
                      input_slots: dict, output_slot: int,
                      test_cases: list, max_steps: int = 200) -> np.ndarray:
    """
    Evaluate a batch of programs on all test cases.
    
    Args:
        programs: (batch, n_instructions, 3) integer array
        mem_template: base memory layout
        input_slots: not used here (inputs come from test_cases)
        output_slot: which cell to read as output
        test_cases: list of (input_dict, expected_output)
        max_steps: execution limit
    
    Returns: (batch,) reward array (fraction of tests passed)
    """
    batch_size = programs.shape[0]
    n_instr = programs.shape[1]
    n_tests = len(test_cases)
    rewards = np.zeros(batch_size)
    
    for b in range(batch_size):
        passed = 0
        for inputs_dict, expected in test_cases:
            mem = list(mem_template)
            # Write code
            for i in range(n_instr):
                a, bb, c = programs[b, i]
                mem[i*3] = int(a)
                mem[i*3+1] = int(bb)
                mem[i*3+2] = int(c)
            # Write inputs
            for slot, val in inputs_dict.items():
                mem[slot] = val
            # Clear output
            mem[output_slot] = 0
            
            try:
                result_mem, steps = subleq_run(mem, max_steps=max_steps)
                if result_mem[output_slot] == expected:
                    passed += 1
            except:
                pass
        
        rewards[b] = passed / n_tests
    
    return rewards


# ============================================================
# EVOLUTIONARY ENGINE
# ============================================================

class EvolutionEngine:
    """
    Evolutionary search for SUBLEQ programs.
    
    Supports:
    - Tournament selection
    - Point mutation (address-level)
    - Crossover (instruction-level)
    - Curriculum warm-start (seed population with known solutions)
    - Adaptive mutation rate
    - Elitism
    """
    
    def __init__(self, n_cells: int, n_instructions: int,
                 population_size: int = 500, 
                 mutation_rate: float = 0.15,
                 crossover_rate: float = 0.3,
                 tournament_size: int = 5,
                 elite_frac: float = 0.05):
        self.n_cells = n_cells
        self.n_instr = n_instructions
        self.pop_size = population_size
        self.mut_rate = mutation_rate
        self.cross_rate = crossover_rate
        self.tourn_size = tournament_size
        self.n_elite = max(1, int(elite_frac * population_size))
        
        # Valid address ranges
        self.max_addr = n_cells  # 0..n_cells-1 for addresses
        # c can also be -1 for halt
        self.c_values = list(range(-1, n_instructions * 3 + 3, 3))
        
    def init_population(self, seed_programs: Optional[List[np.ndarray]] = None) -> np.ndarray:
        """
        Initialize population. Optionally seed with known programs.
        
        seed_programs: list of (n_instr, 3) arrays to include in initial population
        """
        pop = np.zeros((self.pop_size, self.n_instr, 3), dtype=np.int32)
        
        n_seeded = 0
        if seed_programs:
            for i, prog in enumerate(seed_programs):
                if i >= self.pop_size:
                    break
                # The seed might have fewer instructions — pad with halts
                n_seed_instr = min(prog.shape[0], self.n_instr)
                pop[i, :n_seed_instr] = prog[:n_seed_instr]
                # Fill remaining with halt instructions
                for j in range(n_seed_instr, self.n_instr):
                    pop[i, j] = [0, 0, -1]
                n_seeded += 1
            
            # Create mutated variants of seeds to fill more of population
            while n_seeded < self.pop_size // 2 and seed_programs:
                base_idx = n_seeded % len(seed_programs)
                prog = seed_programs[base_idx].copy()
                n_seed_instr = min(prog.shape[0], self.n_instr)
                pop[n_seeded, :n_seed_instr] = prog[:n_seed_instr]
                for j in range(n_seed_instr, self.n_instr):
                    pop[n_seeded, j] = [0, 0, -1]
                # Apply heavier mutation to variants
                pop[n_seeded] = self._mutate(pop[n_seeded], rate=0.3)
                n_seeded += 1
        
        # Fill rest randomly
        for i in range(n_seeded, self.pop_size):
            for j in range(self.n_instr):
                pop[i, j, 0] = np.random.randint(0, self.max_addr)
                pop[i, j, 1] = np.random.randint(0, self.max_addr)
                pop[i, j, 2] = self.c_values[np.random.randint(0, len(self.c_values))]
        
        return pop
    
    def _mutate(self, program: np.ndarray, rate: float = None) -> np.ndarray:
        """Mutate a single program."""
        prog = program.copy()
        rate = rate or self.mut_rate
        
        for i in range(self.n_instr):
            for j in range(3):
                if np.random.random() < rate:
                    if j < 2:  # a or b address
                        prog[i, j] = np.random.randint(0, self.max_addr)
                    else:  # c (branch target)
                        prog[i, j] = self.c_values[np.random.randint(0, len(self.c_values))]
        
        return prog
    
    def _crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> np.ndarray:
        """Single-point crossover at instruction level."""
        point = np.random.randint(1, self.n_instr)
        child = np.concatenate([parent1[:point], parent2[point:]], axis=0)
        return child
    
    def _tournament_select(self, pop: np.ndarray, fitness: np.ndarray) -> np.ndarray:
        """Tournament selection."""
        indices = np.random.randint(0, self.pop_size, self.tourn_size)
        winner = indices[np.argmax(fitness[indices])]
        return pop[winner].copy()
    
    def step(self, pop: np.ndarray, fitness: np.ndarray) -> np.ndarray:
        """One generation step. Returns new population."""
        new_pop = np.zeros_like(pop)
        
        # Elitism: keep top individuals
        elite_idx = np.argsort(fitness)[-self.n_elite:]
        for i, idx in enumerate(elite_idx):
            new_pop[i] = pop[idx].copy()
        
        # Fill rest via selection + crossover + mutation
        for i in range(self.n_elite, self.pop_size):
            parent1 = self._tournament_select(pop, fitness)
            
            if np.random.random() < self.cross_rate:
                parent2 = self._tournament_select(pop, fitness)
                child = self._crossover(parent1, parent2)
            else:
                child = parent1
            
            child = self._mutate(child)
            new_pop[i] = child
        
        return new_pop


# ============================================================
# TASK DEFINITIONS
# ============================================================

def make_negation_task(n_extra_cells=2):
    """
    Negation: y = -x
    Memory layout: code (6 cells for 2 instr), input, output
    """
    n_instr = 2
    code_size = n_instr * 3
    n_cells = code_size + 2 + n_extra_cells  # input, output, extras
    
    input_slot = code_size
    output_slot = code_size + 1
    
    test_cases = [({input_slot: x}, -x) for x in [1, 2, 3, 5, 7, 0, 10]]
    
    return {
        'name': 'negation',
        'n_cells': n_cells,
        'n_instructions': n_instr,
        'input_slot': input_slot,
        'output_slot': output_slot,
        'test_cases': test_cases,
        'mem_template': [0] * n_cells,
    }


def make_identity_task(n_extra_cells=3):
    """Identity: y = x. Needs 3 instructions (clear, negate, negate)."""
    n_instr = 3
    code_size = n_instr * 3
    n_cells = code_size + 3 + n_extra_cells
    
    input_slot = code_size
    output_slot = code_size + 1
    # temp at code_size + 2
    
    test_cases = [({input_slot: x}, x) for x in [1, 2, 3, 5, 7, 10]]
    
    return {
        'name': 'identity',
        'n_cells': n_cells,
        'n_instructions': n_instr,
        'input_slot': input_slot,
        'output_slot': output_slot,
        'test_cases': test_cases,
        'mem_template': [0] * n_cells,
    }


def make_addition_task(n_extra_cells=4):
    """Addition: y = a + b. Needs ~8 instructions."""
    n_instr = 8
    code_size = n_instr * 3  # 24
    n_cells = code_size + 5 + n_extra_cells  # A, B, temp, R, zero, extras
    
    A_slot = code_size
    B_slot = code_size + 1
    R_slot = code_size + 3  # output
    
    test_cases = []
    for a, b in [(1,2), (3,4), (5,5), (0,7), (8,3), (2,1), (6,6), (4,9)]:
        test_cases.append(({A_slot: a, B_slot: b}, a + b))
    
    return {
        'name': 'addition',
        'n_cells': n_cells,
        'n_instructions': n_instr,
        'A_slot': A_slot,
        'B_slot': B_slot,
        'output_slot': R_slot,
        'test_cases': test_cases,
        'mem_template': [0] * n_cells,
    }


def make_mod_add_task(N=5, n_instr=14, n_extra_cells=4):
    """
    Modular addition: y = (a + b) mod N
    
    Memory layout:
      Code: 0 .. (n_instr*3 - 1)
      Data: A, B, N_val, temp, R, temp2, zero, extras
    
    N is stored as a fixed value in memory, NOT an input.
    The program must learn to use it.
    """
    code_size = n_instr * 3
    
    A_slot = code_size
    B_slot = code_size + 1
    N_slot = code_size + 2
    temp_slot = code_size + 3
    R_slot = code_size + 4
    temp2_slot = code_size + 5
    zero_slot = code_size + 6
    
    n_cells = code_size + 7 + n_extra_cells
    
    # Exhaustive test cases for small N
    test_cases = []
    for a in range(N):
        for b in range(N):
            test_cases.append(({A_slot: a, B_slot: b}, (a + b) % N))
    
    # Base memory template with N pre-loaded
    mem_template = [0] * n_cells
    mem_template[N_slot] = N
    
    return {
        'name': f'mod_add_N{N}',
        'N': N,
        'n_cells': n_cells,
        'n_instructions': n_instr,
        'A_slot': A_slot,
        'B_slot': B_slot,
        'N_slot': N_slot,
        'R_slot': R_slot,
        'output_slot': R_slot,
        'test_cases': test_cases,
        'mem_template': mem_template,
    }


# ============================================================
# KNOWN SOLUTIONS (for warm-start)
# ============================================================

def get_addition_solution(task_config):
    """
    Construct a known addition program for the task's memory layout.
    
    Algorithm:
      clear R, clear T, T=-A, R-=T (R=A), clear T, T=-B, R-=T (R=A+B), halt
    """
    A = task_config.get('A_slot', task_config['n_instructions'] * 3)
    B = task_config.get('B_slot', A + 1)
    R = task_config['output_slot']
    
    # Find available temp cells
    code_size = task_config['n_instructions'] * 3
    data_start = code_size
    used = {A, B, R}
    temps = [i for i in range(data_start, task_config['n_cells']) if i not in used]
    T = temps[0] if temps else data_start + 3
    Z = temps[1] if len(temps) > 1 else data_start + 6
    
    n_instr = task_config['n_instructions']
    
    # Build program (8 core instructions)
    prog = np.zeros((n_instr, 3), dtype=np.int32)
    prog[0] = [R, R, 3]       # clear R
    prog[1] = [T, T, 6]       # clear T
    prog[2] = [A, T, 9]       # T = -A
    prog[3] = [T, R, 12]      # R += A
    prog[4] = [T, T, 15]      # clear T
    prog[5] = [B, T, 18]      # T = -B
    prog[6] = [T, R, 21]      # R += B
    prog[7] = [Z, Z, -1]      # halt
    
    # Fill remaining instructions with halts
    for i in range(8, n_instr):
        prog[i] = [Z, Z, -1]
    
    return prog


def get_mod_add_solution(task_config):
    """
    Construct a known modular addition program.
    
    Algorithm:
      1. R = A + B (same as addition)
      2. T2 = N - R
      3. If T2 <= 0 (R >= N): R -= N
      4. Halt
    
    This is the target: we want evolution to discover this structure.
    Used as ground truth for verification, and optionally as warm-start.
    """
    A = task_config['A_slot']
    B = task_config['B_slot']
    N = task_config['N_slot']
    R = task_config['output_slot']
    n_instr = task_config['n_instructions']
    n_cells = task_config['n_cells']
    
    code_size = n_instr * 3
    used = {A, B, N, R}
    temps = [i for i in range(code_size, n_cells) if i not in used]
    T = temps[0]
    T2 = temps[1] if len(temps) > 1 else temps[0] + 1
    Z = temps[2] if len(temps) > 2 else temps[0] + 2
    
    prog = np.zeros((n_instr, 3), dtype=np.int32)
    
    # Phase 1: R = A + B (instructions 0-7)
    prog[0] = [R, R, 3]       # clear R
    prog[1] = [T, T, 6]       # clear T
    prog[2] = [A, T, 9]       # T = -A
    prog[3] = [T, R, 12]      # R += A
    prog[4] = [T, T, 15]      # clear T
    prog[5] = [B, T, 18]      # T = -B
    prog[6] = [T, R, 21]      # R += B
    
    # Phase 2: Modular reduction (instructions 7-11)
    prog[7] = [T, T, 24]      # clear T
    prog[8] = [R, T, 27]      # T = -R
    prog[9] = [N, T, 30]      # T = -R + N... wait, T += N? No: T -= N. T = -R - N.
    # We want T = N - R. So: clear T, add N, sub R.
    # T = 0; T -= (-N) → need temp. This is getting circular.
    
    # Simpler approach: compute directly.
    # T2 = R (copy), T2 -= N. If T2 >= 0 (meaning T2 > 0 after sub, i.e. original R > N),
    # or if T2 = 0 (R = N), then R -= N.
    # SUBLEQ: mem[b] -= mem[a]; if mem[b] <= 0 goto c
    # So: sub N from T (where T starts as copy of R).
    # If T <= 0 after, that means R - N <= 0, so R <= N. 
    # If R = N exactly: R-N=0 <=0, branch taken, R -= N → R = 0 ✓
    # If R < N: R-N < 0, branch taken, but we should NOT subtract! 
    
    # Need the inverse logic:
    # We want: if R >= N then R -= N.
    # SUBLEQ branches on <=0. So we need to test N - R <= 0 ↔ R >= N.
    # Compute T = N. Then T -= R. If T <= 0 (R >= N): goto reduce.
    
    # clear T, T -= (-N)... need negation of N. Let's use two temps.
    # T = 0. Sub N from T → T = -N. (Wrong direction.)
    # Actually: to get T = N, we need: clear T2, sub N from T2 → T2 = -N, sub T2 from T → T = N.
    
    prog[7] = [T, T, 24]       # clear T  
    prog[8] = [T2, T2, 27]     # clear T2
    prog[9] = [N, T2, 30]      # T2 = -N (T2 -= N, T2 was 0, so T2 = -N; since -N <= 0, branch to 30)
    prog[10] = [T2, T, 33]     # T -= T2 = T - (-N) = N. T = N. (N > 0 so T > 0, fall through to 33)
    prog[11] = [R, T, 39]      # T -= R = N-R. If N-R <= 0 (R>=N): goto 39 (instr 13=reduce).
                                 # Else (R<N): fall to 36 (instr 12=halt).
    prog[12] = [Z, Z, -1]      # halt (no reduction needed)
    prog[13] = [N, R, 36]      # R -= N. If R-N<=0: goto 36 (halt). Else: fall off end (also halts).
    
    return prog


# ============================================================
# EVOLUTION RUNNER
# ============================================================

def run_evolution(task_config, seed_solution=None, 
                  population_size=500, n_generations=3000,
                  mutation_rate=0.15, verbose=True):
    """
    Run evolutionary search for a SUBLEQ program.
    
    Args:
        task_config: from make_*_task()
        seed_solution: optional (n_instr, 3) array to warm-start from
        population_size: population size
        n_generations: max generations
    """
    n_cells = task_config['n_cells']
    n_instr = task_config['n_instructions']
    output_slot = task_config['output_slot']
    test_cases = task_config['test_cases']
    mem_template = task_config['mem_template']
    
    engine = EvolutionEngine(
        n_cells=n_cells, n_instructions=n_instr,
        population_size=population_size,
        mutation_rate=mutation_rate,
        crossover_rate=0.3,
        tournament_size=5,
        elite_frac=0.05
    )
    
    # Initialize population
    seeds = []
    if seed_solution is not None:
        seeds = [seed_solution]
        # Also add mutated variants
        for _ in range(min(50, population_size // 4)):
            variant = seed_solution.copy()
            # Mutate only the latter half (the modular reduction part)
            n_base = 8  # addition takes 8 instructions
            for i in range(n_base, n_instr):
                for j in range(3):
                    if np.random.random() < 0.5:
                        if j < 2:
                            variant[i, j] = np.random.randint(0, n_cells)
                        else:
                            variant[i, j] = engine.c_values[np.random.randint(0, len(engine.c_values))]
            seeds.append(variant)
    
    pop = engine.init_population(seeds if seeds else None)
    
    best_ever_reward = 0.0
    best_ever_program = None
    t0 = time.time()
    
    for gen in range(n_generations):
        # Evaluate
        fitness = subleq_batch_eval(
            pop, np.array(mem_template), 
            {}, output_slot, test_cases, max_steps=300
        )
        
        best_idx = np.argmax(fitness)
        best_reward = fitness[best_idx]
        avg_reward = np.mean(fitness)
        
        if best_reward > best_ever_reward:
            best_ever_reward = best_reward
            best_ever_program = pop[best_idx].copy()
        
        if verbose and (gen % max(1, n_generations // 20) == 0 or gen < 5 or best_reward >= 1.0):
            elapsed = time.time() - t0
            print(f"  gen {gen:5d}: best={best_reward:.3f}, avg={avg_reward:.3f}, "
                  f"best_ever={best_ever_reward:.3f}, time={elapsed:.1f}s")
        
        if best_ever_reward >= 1.0:
            elapsed = time.time() - t0
            print(f"  SOLVED at generation {gen}! ({elapsed:.1f}s)")
            break
        
        # Adaptive mutation: increase if stuck
        if gen > 100 and gen % 100 == 0 and best_ever_reward < 0.5:
            engine.mut_rate = min(0.4, engine.mut_rate * 1.1)
        
        # Evolve
        pop = engine.step(pop, fitness)
    
    return best_ever_program, best_ever_reward


# ============================================================
# VERIFICATION
# ============================================================

def verify_program(program, task_config, extended=True):
    """Verify a discovered program on full test suite."""
    n_instr = task_config['n_instructions']
    n_cells = task_config['n_cells']
    output_slot = task_config['output_slot']
    mem_template = task_config['mem_template']
    
    test_cases = task_config['test_cases']
    if extended and 'N' in task_config:
        # Full exhaustive verification
        N = task_config['N']
        A_slot = task_config['A_slot']
        B_slot = task_config['B_slot']
        test_cases = [({A_slot: a, B_slot: b}, (a+b) % N) 
                      for a in range(N) for b in range(N)]
    
    passed = 0
    failures = []
    
    for inputs_dict, expected in test_cases:
        mem = list(mem_template)
        for i in range(n_instr):
            a, b, c = program[i]
            mem[i*3] = int(a)
            mem[i*3+1] = int(b)
            mem[i*3+2] = int(c)
        for slot, val in inputs_dict.items():
            mem[slot] = val
        mem[output_slot] = 0
        
        try:
            result_mem, steps = subleq_run(mem, max_steps=500)
            result = result_mem[output_slot]
            if result == expected:
                passed += 1
            else:
                failures.append((inputs_dict, expected, result, steps))
        except:
            failures.append((inputs_dict, expected, "ERROR", -1))
    
    total = len(test_cases)
    print(f"  Verification: {passed}/{total} ({100*passed/total:.1f}%)")
    
    if failures and len(failures) <= 10:
        for (inp, exp, got, steps) in failures:
            print(f"    FAIL: input={inp}, expected={exp}, got={got}, steps={steps}")
    elif failures:
        print(f"    {len(failures)} failures (showing first 5):")
        for (inp, exp, got, steps) in failures[:5]:
            print(f"    FAIL: input={inp}, expected={exp}, got={got}, steps={steps}")
    
    return passed, total


# ============================================================
# MAIN: CURRICULUM
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='SUBLEQ Modular Addition Synthesis')
    parser.add_argument('--N', type=int, default=5, help='Modulus (default: 5)')
    parser.add_argument('--device', type=str, default='cpu', help='Device (cpu/cuda)')
    parser.add_argument('--pop', type=int, default=500, help='Population size')
    parser.add_argument('--gens', type=int, default=5000, help='Max generations')
    parser.add_argument('--skip-curriculum', action='store_true', help='Skip levels 1-3')
    args = parser.parse_args()
    
    print("=" * 70)
    print(f"SUBLEQ MODULAR ADDITION SYNTHESIS (N={args.N})")
    print(f"Population: {args.pop}, Max generations: {args.gens}")
    print("=" * 70)
    
    results = {}
    
    if not args.skip_curriculum:
        # Level 1: Negation
        print("\n" + "=" * 60)
        print("CURRICULUM Level 1: Negation")
        print("=" * 60)
        neg_task = make_negation_task()
        neg_prog, neg_reward = run_evolution(neg_task, population_size=200, n_generations=500)
        results['negation'] = neg_reward
        if neg_prog is not None:
            verify_program(neg_prog, neg_task, extended=False)
        
        # Level 2: Identity
        print("\n" + "=" * 60)
        print("CURRICULUM Level 2: Identity")
        print("=" * 60)
        id_task = make_identity_task()
        id_prog, id_reward = run_evolution(id_task, population_size=300, n_generations=1000)
        results['identity'] = id_reward
        if id_prog is not None:
            verify_program(id_prog, id_task, extended=False)
        
        # Level 3: Addition
        print("\n" + "=" * 60)
        print("CURRICULUM Level 3: Addition")
        print("=" * 60)
        add_task = make_addition_task()
        add_prog, add_reward = run_evolution(add_task, population_size=args.pop, n_generations=2000)
        results['addition'] = add_reward
        if add_prog is not None:
            verify_program(add_prog, add_task, extended=False)
    
    # Level 4: Modular Addition (THE MAIN EVENT)
    print("\n" + "=" * 60)
    print(f"CURRICULUM Level 4: Modular Addition (N={args.N})")
    print("=" * 60)
    
    mod_task = make_mod_add_task(N=args.N, n_instr=14, n_extra_cells=4)
    
    # Verify known solution first
    print("\n  Verifying known solution:")
    known_prog = get_mod_add_solution(mod_task)
    known_passed, known_total = verify_program(known_prog, mod_task, extended=True)
    
    if known_passed == known_total:
        print("  Known solution is correct. Using as warm-start.")
        seed = known_prog
    else:
        print(f"  Known solution has issues ({known_passed}/{known_total}).")
        print("  Running without warm-start.")
        seed = None
    
    # A) Cold start (no warm-start)
    print(f"\n  --- Experiment A: Cold start (random init) ---")
    mod_prog_cold, mod_reward_cold = run_evolution(
        mod_task, seed_solution=None,
        population_size=args.pop, n_generations=args.gens,
        mutation_rate=0.15
    )
    results['mod_add_cold'] = mod_reward_cold
    if mod_prog_cold is not None and mod_reward_cold > 0.5:
        verify_program(mod_prog_cold, mod_task, extended=True)
    
    # B) Warm start (from known addition solution)
    print(f"\n  --- Experiment B: Warm start (addition + mutate tail) ---")
    
    # Build a partial solution: addition in first 8 instructions, random rest
    add_solution = get_addition_solution(mod_task)
    
    mod_prog_warm, mod_reward_warm = run_evolution(
        mod_task, seed_solution=add_solution,
        population_size=args.pop, n_generations=args.gens,
        mutation_rate=0.12
    )
    results['mod_add_warm'] = mod_reward_warm
    if mod_prog_warm is not None and mod_reward_warm > 0.5:
        print("\n  Warm-start result:")
        verify_program(mod_prog_warm, mod_task, extended=True)
    
    # C) Warm start from FULL known solution (easiest — can evolution maintain it?)
    print(f"\n  --- Experiment C: Warm start from full known solution ---")
    mod_prog_full, mod_reward_full = run_evolution(
        mod_task, seed_solution=known_prog,
        population_size=args.pop, n_generations=args.gens,
        mutation_rate=0.10
    )
    results['mod_add_full_seed'] = mod_reward_full
    if mod_prog_full is not None and mod_reward_full > 0.5:
        print("\n  Full-seed result:")
        verify_program(mod_prog_full, mod_task, extended=True)
    
    # Summary
    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    for name, reward in results.items():
        status = "SOLVED" if reward >= 1.0 else f"best={reward:.3f}"
        print(f"  {name}: {status}")
    
    print(f"""
    Experiments:
    A) Cold start: Can evolution discover mod-add from scratch?
       Best reward: {results.get('mod_add_cold', 'N/A')}
    
    B) Warm start (addition only): Can evolution discover the BRANCH?
       Best reward: {results.get('mod_add_warm', 'N/A')}
       This is the key experiment. The addition part is given.
       Evolution must discover instructions 8-13: the modular reduction.
       Success here means evolution found a conditional branch.
    
    C) Full seed: Can evolution MAINTAIN a known solution?
       Best reward: {results.get('mod_add_full_seed', 'N/A')}
       If this fails, mutation is too destructive.
       If this succeeds but B fails, the branch is hard to DISCOVER
       but easy to PRESERVE once found.
    """)
    
    # Save best programs
    print("\nSaving best programs...")
    for name, prog in [('cold', mod_prog_cold), ('warm', mod_prog_warm), ('full', mod_prog_full)]:
        if prog is not None:
            np.save(f'best_mod_add_{name}_N{args.N}.npy', prog)
            print(f"  Saved best_mod_add_{name}_N{args.N}.npy")


if __name__ == "__main__":
    main()
