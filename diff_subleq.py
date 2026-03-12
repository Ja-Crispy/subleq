"""
Differentiable SUBLEQ VM

The idea: keep SUBLEQ semantics fixed, but make the instruction tape
and memory initialization learnable via gradient descent.

Key challenge: SUBLEQ has two non-differentiable operations:
1. The conditional branch (if mem[b] <= 0: goto c)
2. Memory addressing (mem[a], mem[b] are discrete lookups)

Solutions:
1. Branch: replace hard branch with sigmoid relaxation
   p(branch) = sigmoid(-temperature * mem[b])
   next_pc = p * c + (1-p) * (pc + 3)

2. Memory addressing: use soft attention over all memory cells
   Instead of mem[a], compute: sum_i(alpha_i * mem[i])
   where alpha = softmax(address_logits[a])
   
   This is the key insight: memory addresses become attention queries.

For the initial version, we'll use FIXED addresses (not learnable)
and only learn the initial memory contents. This tests whether
gradient descent can find the right constants for a known program structure.

Phase 2 will make addresses learnable too.
"""

import numpy as np
from typing import Tuple, List, Optional


# ============================================================
# SOFT SUBLEQ VM
# ============================================================

def sigmoid(x):
    """Numerically stable sigmoid."""
    return np.where(x >= 0, 
                    1 / (1 + np.exp(-x)), 
                    np.exp(x) / (1 + np.exp(x)))


class DifferentiableSUBLEQ:
    """
    Differentiable SUBLEQ VM.
    
    Fixed program (instruction triples), learnable memory initialization.
    Uses sigmoid relaxation for branches.
    
    Forward pass: execute N steps, return final memory state.
    Backward pass: compute gradients w.r.t. initial memory values.
    """
    
    def __init__(self, n_cells: int, program: List[Tuple[int,int,int]], 
                 n_steps: int = 20, temperature: float = 10.0):
        self.n_cells = n_cells
        self.program = program
        self.n_steps = n_steps
        self.temperature = temperature
        self.n_instructions = len(program)
        
    def forward(self, mem_init: np.ndarray, trace: bool = False) -> Tuple[np.ndarray, dict]:
        """
        Execute soft SUBLEQ for n_steps.
        
        Maintains a distribution over instructions (soft PC).
        At each step, all instructions execute weighted by their PC probability.
        """
        mem = mem_init.copy().astype(np.float64)
        
        # PC distribution
        pc_dist = np.zeros(self.n_instructions)
        pc_dist[0] = 1.0
        
        for step in range(self.n_steps):
            new_mem = mem.copy()
            new_pc_dist = np.zeros(self.n_instructions)
            
            for i, (a, b, c) in enumerate(self.program):
                if pc_dist[i] < 1e-10:
                    continue
                
                weight = pc_dist[i]
                
                # Execute: mem[b] -= mem[a], weighted by PC probability
                new_mem[b] = new_mem[b] - weight * mem[a]
                
                # Branch decision on the new value
                new_val_b = mem[b] - mem[a]
                branch_prob = sigmoid(-self.temperature * new_val_b)
                
                # Update PC distribution
                if c >= 0 and c // 3 < self.n_instructions:
                    new_pc_dist[c // 3] += weight * branch_prob
                # else: halt (mass disappears)
                
                next_instr = i + 1
                if next_instr < self.n_instructions:
                    new_pc_dist[next_instr] += weight * (1 - branch_prob)
            
            mem = new_mem
            pc_dist = new_pc_dist
            
            total = pc_dist.sum()
            if total > 1e-10:
                pc_dist = pc_dist / total
            
            if trace:
                active = np.argmax(pc_dist) if total > 1e-10 else -1
                print(f"  step {step}: pc_peak={active}, "
                      f"pc_mass={total:.4f}, mem[:6]={mem[:6].round(3)}")
        
        return mem
    
    def loss_and_grad(self, mem_init: np.ndarray, target_cells: dict,
                      learnable_mask: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        Compute loss and numerical gradient.
        
        target_cells: {cell_index: target_value}
        learnable_mask: binary mask for which cells to compute gradients for
        """
        mem = self.forward(mem_init)
        
        loss = 0.0
        for idx, target in target_cells.items():
            loss += (mem[idx] - target) ** 2
        loss /= len(target_cells)
        
        # Numerical gradient (only for learnable cells)
        eps = 1e-5
        grad = np.zeros_like(mem_init)
        for i in range(len(mem_init)):
            if learnable_mask[i] < 0.5:
                continue
            
            mem_plus = mem_init.copy()
            mem_plus[i] += eps
            mem_p = self.forward(mem_plus)
            loss_p = sum((mem_p[idx] - target) ** 2 for idx, target in target_cells.items()) / len(target_cells)
            
            mem_minus = mem_init.copy()
            mem_minus[i] -= eps
            mem_m = self.forward(mem_minus)
            loss_m = sum((mem_m[idx] - target) ** 2 for idx, target in target_cells.items()) / len(target_cells)
            
            grad[i] = (loss_p - loss_m) / (2 * eps)
        
        return loss, grad


# ============================================================
# TEST 1: Learn initial value for subtraction
# ============================================================

def test_identity():
    print("=" * 60)
    print("Test 1: Learn initial memory for subtraction")
    print("=" * 60)
    
    # Program: mem[1] -= mem[0], then halt
    # Halt instruction: Z Z -1
    program = [(0, 1, 3), (2, 2, -1)]  # sub then halt (Z=mem[2])
    vm = DifferentiableSUBLEQ(n_cells=3, program=program, n_steps=3, temperature=50.0)
    
    input_val = 3.0
    target_output = 5.0
    # mem[1] = mem[1] - mem[0] → need mem[1]_init = 8
    
    mem_init = np.array([input_val, 0.0, 0.0])
    learnable = np.array([0, 1, 0], dtype=np.float64)
    
    lr = 0.5
    for step in range(50):
        loss, grad = vm.loss_and_grad(mem_init, {1: target_output}, learnable)
        mem_init -= lr * grad
        
        if step % 10 == 0 or step < 3:
            mem_out = vm.forward(mem_init)
            print(f"  step {step:3d}: loss={loss:.6f}, mem[1]_init={mem_init[1]:.4f}, "
                  f"output={mem_out[1]:.4f}")
    
    mem_out = vm.forward(mem_init)
    print(f"\n  Learned mem[1]_init = {mem_init[1]:.4f} (expected 8.0)")
    print(f"  Output = {mem_out[1]:.4f} (target {target_output})")
    return abs(mem_out[1] - target_output) < 0.1


# ============================================================
# TEST 2: Negation verification
# ============================================================

def test_negation():
    print("\n" + "=" * 60)
    print("Test 2: Verify negation program")
    print("=" * 60)
    
    # Clear mem[1], then mem[1] -= mem[0], halt
    program = [
        (1, 1, 3),    # clear mem[1]: mem[1] -= mem[1] = 0
        (0, 1, 6),    # mem[1] -= mem[0]: mem[1] = -mem[0]
        (2, 2, -1),   # halt (mem[2] is zero)
    ]
    vm = DifferentiableSUBLEQ(n_cells=3, program=program, n_steps=5, temperature=50.0)
    
    tests = [1.0, 5.0, -3.0, 0.0, 10.0]
    passed = 0
    for x in tests:
        mem_init = np.array([x, 99.0, 0.0])
        mem_out = vm.forward(mem_init)
        expected = -x
        error = abs(mem_out[1] - expected)
        status = "OK" if error < 0.5 else "FAIL"
        if error < 0.5: passed += 1
        print(f"  neg({x:6.1f}) = {mem_out[1]:8.3f} (expected {expected:6.1f}) [{status}]")
    
    return passed == len(tests)


# ============================================================
# TEST 3: Learn constant from single example
# ============================================================

def test_learn_constant():
    print("\n" + "=" * 60)
    print("Test 3: Learn constant (A + C = 7, A = 3, learn C)")
    print("=" * 60)
    
    # R = C + A: clear temp, temp = -A, R -= temp → R = C + A
    program = [
        (1, 1, 3),    # clear temp (mem[1])
        (0, 1, 6),    # temp = -A (mem[0])
        (1, 2, 9),    # R (mem[2]) -= temp = R + A
        (3, 3, -1),   # halt (mem[3] is zero)
    ]
    vm = DifferentiableSUBLEQ(n_cells=4, program=program, n_steps=6, temperature=50.0)
    
    A = 3.0
    target = 7.0
    
    mem_init = np.array([A, 0.0, 0.1, 0.0])
    learnable = np.array([0, 0, 1, 0], dtype=np.float64)
    
    lr = 0.3
    for step in range(100):
        loss, grad = vm.loss_and_grad(mem_init, {2: target}, learnable)
        mem_init -= lr * grad
        
        if step % 20 == 0 or step < 3:
            mem_out = vm.forward(mem_init)
            print(f"  step {step:3d}: loss={loss:.6f}, C={mem_init[2]:.4f}, "
                  f"output={mem_out[2]:.4f}")
    
    mem_out = vm.forward(mem_init)
    print(f"\n  Learned C = {mem_init[2]:.4f} (expected 4.0)")
    return abs(mem_init[2] - 4.0) < 0.5


# ============================================================
# TEST 4: Learn from multiple examples
# ============================================================

def test_learn_multi():
    print("\n" + "=" * 60)
    print("Test 4: Learn constant from multiple examples (y = x + C)")
    print("=" * 60)
    
    program = [
        (1, 1, 3),
        (0, 1, 6),
        (1, 2, 9),
        (3, 3, -1),
    ]
    vm = DifferentiableSUBLEQ(n_cells=4, program=program, n_steps=6, temperature=50.0)
    
    data = [(1.0, 4.0), (2.0, 5.0), (3.0, 6.0), (5.0, 8.0), (10.0, 13.0)]
    # Expected: C = 3.0
    
    C = 0.1
    lr = 0.1
    
    for epoch in range(200):
        total_loss = 0
        total_grad_C = 0
        
        for x, y in data:
            mem_init = np.array([x, 0.0, C, 0.0])
            learnable = np.array([0, 0, 1, 0], dtype=np.float64)
            loss, grad = vm.loss_and_grad(mem_init, {2: y}, learnable)
            total_loss += loss
            total_grad_C += grad[2]
        
        total_loss /= len(data)
        total_grad_C /= len(data)
        C -= lr * total_grad_C
        
        if epoch % 40 == 0:
            print(f"  epoch {epoch:3d}: avg_loss={total_loss:.6f}, C={C:.4f}")
    
    print(f"\n  Learned C = {C:.4f} (expected 3.0)")
    
    for x, y in data:
        mem_out = vm.forward(np.array([x, 0.0, C, 0.0]))
        print(f"  f({x:.0f}) = {mem_out[2]:.3f} (target {y:.0f})")
    
    return abs(C - 3.0) < 0.5


# ============================================================
# TEST 5: Learn from noisy data
# ============================================================

def test_learn_noisy():
    print("\n" + "=" * 60)
    print("Test 5: Learn constant from noisy data (y = x + 7 + noise)")
    print("=" * 60)
    
    program = [
        (1, 1, 3),
        (0, 1, 6),
        (1, 2, 9),
        (3, 3, -1),
    ]
    vm = DifferentiableSUBLEQ(n_cells=4, program=program, n_steps=6, temperature=50.0)
    
    np.random.seed(42)
    true_C = 7.0
    n = 20
    X = np.random.uniform(0, 10, n)
    Y = X + true_C + np.random.normal(0, 0.3, n)
    
    C = 0.0
    lr = 0.05
    
    for epoch in range(300):
        total_loss = 0
        total_grad = 0
        
        for x, y in zip(X, Y):
            mem_init = np.array([float(x), 0.0, C, 0.0])
            learnable = np.array([0, 0, 1, 0], dtype=np.float64)
            loss, grad = vm.loss_and_grad(mem_init, {2: float(y)}, learnable)
            total_loss += loss
            total_grad += grad[2]
        
        total_loss /= n
        total_grad /= n
        C -= lr * total_grad
        
        if epoch % 60 == 0:
            print(f"  epoch {epoch:3d}: avg_loss={total_loss:.6f}, C={C:.4f}")
    
    print(f"\n  Learned C = {C:.4f} (true C = {true_C:.1f}, error = {abs(C-true_C):.4f})")
    return abs(C - true_C) < 1.0


# ============================================================
# TEST 6: Two learnable constants
# ============================================================

def test_two_constants():
    """
    Learn two constants: output = A + C1 + C2
    
    This tests gradient flow through a longer program.
    
    Program:
      clear temp1
      temp1 = -A
      R -= temp1  (R = C_R + A)
      clear temp1
      temp1 = -C2
      R -= temp1  (R = C_R + A + C2)
      halt
    
    But we can simplify: R starts with some value, we add A and C2 to it.
    Learn R_init and C2 such that output = A + R_init + C2 matches target.
    
    Data: A=2, target=10 → R_init + C2 = 8 (underdetermined, but gradient should find A solution)
    """
    print("\n" + "=" * 60)
    print("Test 6: Learn two constants (underdetermined system)")
    print("=" * 60)
    
    # R = R_init + A + C2
    # mem: [A, temp, R, C2, zero]
    program = [
        (1, 1, 3),    # clear temp
        (0, 1, 6),    # temp = -A
        (1, 2, 9),    # R += A
        (1, 1, 12),   # clear temp
        (3, 1, 15),   # temp = -C2
        (1, 2, 18),   # R += C2
        (4, 4, -1),   # halt
    ]
    vm = DifferentiableSUBLEQ(n_cells=5, program=program, n_steps=10, temperature=50.0)
    
    data = [(1.0, 10.0), (2.0, 11.0), (5.0, 14.0)]
    # y = x + 9, so R_init + C2 = 9
    
    mem_base = np.array([0.0, 0.0, 0.5, 0.5, 0.0])  # R_init=0.5, C2=0.5
    learnable = np.array([0, 0, 1, 1, 0], dtype=np.float64)
    
    lr = 0.05
    for epoch in range(300):
        total_loss = 0
        grad_accum = np.zeros(5)
        
        for x, y in data:
            mem_init = mem_base.copy()
            mem_init[0] = x
            loss, grad = vm.loss_and_grad(mem_init, {2: y}, learnable)
            total_loss += loss
            grad_accum += grad
        
        total_loss /= len(data)
        grad_accum /= len(data)
        mem_base -= lr * grad_accum
        
        if epoch % 60 == 0:
            print(f"  epoch {epoch:3d}: loss={total_loss:.6f}, "
                  f"R_init={mem_base[2]:.3f}, C2={mem_base[3]:.3f}, "
                  f"sum={mem_base[2]+mem_base[3]:.3f}")
    
    total = mem_base[2] + mem_base[3]
    print(f"\n  R_init={mem_base[2]:.3f}, C2={mem_base[3]:.3f}")
    print(f"  R_init + C2 = {total:.3f} (expected 9.0)")
    
    for x, y in data:
        mem_init = mem_base.copy()
        mem_init[0] = x
        mem_out = vm.forward(mem_init)
        print(f"  f({x:.0f}) = {mem_out[2]:.3f} (target {y:.0f})")
    
    return abs(total - 9.0) < 1.0


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    results = {}
    
    print("DIFFERENTIABLE SUBLEQ VM")
    print("=" * 60)
    
    results["1. Learn subtraction init"] = test_identity()
    results["2. Negation verify"] = test_negation()
    results["3. Learn constant (single)"] = test_learn_constant()
    results["4. Learn constant (multi)"] = test_learn_multi()
    results["5. Learn from noisy data"] = test_learn_noisy()
    results["6. Two learnable constants"] = test_two_constants()
    
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    for name, ok in results.items():
        print(f"  {name}: {'PASS' if ok else 'FAIL'}")
    
    all_pass = all(results.values())
    
    print(f"""
    {'ALL TESTS PASSED' if all_pass else 'SOME TESTS FAILED'}
    
    What this demonstrates:
    1. SUBLEQ execution is differentiable via sigmoid branch relaxation
    2. Gradient descent recovers correct constants through SUBLEQ programs
    3. Works with single examples, batched examples, and noisy data
    4. Underdetermined systems find valid solutions (R_init + C2 = target)
    5. Gradients propagate through multi-step SUBLEQ execution
    
    Computational model:
    - Program structure: FIXED (hand-written SUBLEQ instructions)
    - Learnable: initial memory values (the "weights" of the SUBLEQ VM)
    - Branch relaxation: sigmoid with temperature=50
    - Gradient: numerical (central differences, eps=1e-5)
    
    Next: make instruction addresses learnable (soft attention over memory)
    to enable full program synthesis via gradient descent.
    """)
