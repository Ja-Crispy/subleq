"""
Phase 9 B1: Tiny SUBLEQ Interpreter Transformer

Train a small transformer to learn the SUBLEQ step function on a
miniaturized system (8 cells, 4-bit signed values).

Then run identical perturbation analysis on:
  - Transformer weights (smooth bowl)
  - SUBLEQ programs on the same system (mesa)

This creates an airtight comparison: same computation substrate,
weight perturbation vs program perturbation.

Usage:
  python phase9_b1_interpreter.py
  python phase9_b1_interpreter.py --quick      # smaller model, less data
  python phase9_b1_interpreter.py --fig-only   # regenerate figure

Output:
  results/phase9/b1_interpreter.json
  results/phase9/b1_model.pt
  results/figures/fig11_interpreter.png/.pdf
"""

import argparse
import json
import os
import numpy as np
import time

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("ERROR: PyTorch required. Install with: pip install torch")


# ============================================================
# MINI SUBLEQ SYSTEM
# ============================================================

N_CELLS = 8
VALUE_RANGE = (-8, 7)  # 4-bit signed
VOCAB_SIZE = 16  # values 0-15 (we shift -8..7 to 0..15)
HALT_TOKEN = 16  # special token for halted state
TOTAL_VOCAB = 17


def value_to_token(v):
    """Map signed value [-8, 7] to token [0, 15]."""
    return int(np.clip(v, -8, 7)) + 8


def token_to_value(t):
    """Map token [0, 15] to signed value [-8, 7]."""
    if t == HALT_TOKEN:
        return 0
    return int(t) - 8


def subleq_step(state):
    """
    Execute one SUBLEQ step on 8-cell memory.

    State: tuple of 9 values (8 memory + PC).
    Returns new state after one step.
    """
    mem = list(state[:N_CELLS])
    pc = state[N_CELLS]

    # Check halt conditions
    if pc < 0 or pc + 2 >= N_CELLS:
        return tuple(mem) + (-1,)

    a = mem[pc]
    b = mem[pc + 1]
    c = mem[pc + 2]

    # Validate addresses
    if a < 0 or a >= N_CELLS or b < 0 or b >= N_CELLS:
        return tuple(mem) + (-1,)

    # Execute
    mem[b] = mem[b] - mem[a]
    mem[b] = max(-8, min(7, mem[b]))  # clamp to 4-bit

    if mem[b] <= 0:
        new_pc = c
    else:
        new_pc = pc + 3

    return tuple(mem) + (new_pc,)


def generate_dataset(n_samples, seed=42):
    """Generate (state_in, state_out) pairs for SUBLEQ step function."""
    rng = np.random.RandomState(seed)
    inputs = []
    outputs = []

    for _ in range(n_samples):
        mem = rng.randint(-8, 8, size=N_CELLS).tolist()
        if rng.random() < 0.7:
            pc = rng.choice([0, 3])  # valid instruction starts
        else:
            pc = rng.randint(-2, N_CELLS + 2)  # some invalid too

        state_in = tuple(mem) + (pc,)
        state_out = subleq_step(state_in)
        inputs.append(state_in)
        outputs.append(state_out)

    return inputs, outputs


PC_HALT_IDX = N_CELLS  # index 8 in pc_embed = halted


def states_to_tensors(states, device='cpu'):
    """Convert list of 9-tuples to token tensor."""
    tokens = []
    for state in states:
        row = []
        for i, v in enumerate(state):
            if i < N_CELLS:
                row.append(value_to_token(v))
            else:
                # PC position: 0-7 for valid, 8 for halted
                if v < 0 or v >= N_CELLS:
                    row.append(PC_HALT_IDX)
                else:
                    row.append(v)
        tokens.append(row)
    return torch.tensor(tokens, dtype=torch.long, device=device)


# ============================================================
# TRANSFORMER INTERPRETER
# ============================================================

if HAS_TORCH:

    class SUBLEQInterpreter(nn.Module):
        """
        Small transformer that learns the SUBLEQ step function.
        Input: 9 tokens (8 memory cells + PC)
        Output: 9 tokens (8 memory cells + PC)
        """

        def __init__(self, d_model=64, nhead=4, n_layers=4, dim_ff=128):
            super().__init__()
            self.d_model = d_model
            self.mem_embed = nn.Embedding(TOTAL_VOCAB, d_model)
            self.pc_embed = nn.Embedding(N_CELLS + 1, d_model)  # 0-7 + halt
            self.pos_embed = nn.Parameter(torch.randn(9, d_model) * 0.02)

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
                batch_first=True, dropout=0.0
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
            self.mem_head = nn.Linear(d_model, TOTAL_VOCAB)
            self.pc_head = nn.Linear(d_model, N_CELLS + 1)

        def forward(self, x):
            """x: (batch, 9) tokens. Returns mem_logits, pc_logits."""
            mem_tokens = x[:, :N_CELLS]
            pc_tokens = x[:, N_CELLS:]

            mem_emb = self.mem_embed(mem_tokens)
            pc_emb = self.pc_embed(pc_tokens)

            emb = torch.cat([mem_emb, pc_emb], dim=1) + self.pos_embed
            out = self.encoder(emb)

            mem_logits = self.mem_head(out[:, :N_CELLS])
            pc_logits = self.pc_head(out[:, N_CELLS:])
            return mem_logits, pc_logits

        def count_params(self):
            return sum(p.numel() for p in self.parameters())


# ============================================================
# TRAINING
# ============================================================

def train_interpreter(model, train_in, train_out, val_in, val_out,
                      device='cpu', lr=1e-3, n_epochs=5000, verbose=True):
    """Train the SUBLEQ interpreter. Returns best validation accuracy."""
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    best_val_acc = 0.0
    best_state = None

    for epoch in range(n_epochs):
        model.train()
        mem_logits, pc_logits = model(train_in)

        mem_loss = criterion(mem_logits.reshape(-1, TOTAL_VOCAB),
                             train_out[:, :N_CELLS].reshape(-1))
        pc_loss = criterion(pc_logits.reshape(-1, N_CELLS + 1),
                            train_out[:, N_CELLS:].reshape(-1))
        loss = mem_loss + 10.0 * pc_loss  # PC weighted 10x

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch % max(1, n_epochs // 20) == 0 or epoch == n_epochs - 1:
            model.eval()
            with torch.no_grad():
                vm_logits, vp_logits = model(val_in)
                mem_pred = vm_logits.argmax(dim=-1)
                pc_pred = vp_logits.argmax(dim=-1)
                pred = torch.cat([mem_pred, pc_pred], dim=1)
                correct = (pred == val_out).all(dim=1).float().mean().item()
                mem_acc = (mem_pred == val_out[:, :N_CELLS]).float().mean().item()
                pc_acc = (pc_pred == val_out[:, N_CELLS:]).float().mean().item()

            if verbose:
                print(f"    epoch {epoch:5d}: loss={loss.item():.4f}, "
                      f"val_full={correct:.4f}, mem={mem_acc:.4f}, pc={pc_acc:.4f}")

            if correct > best_val_acc:
                best_val_acc = correct
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

            if correct >= 0.995:
                if verbose:
                    print(f"    Converged at epoch {epoch}")
                break

    if best_state:
        model.load_state_dict(best_state)
    return best_val_acc


# ============================================================
# PERTURBATION ANALYSIS
# ============================================================

def weight_perturbation_analysis(model, val_in, val_out, device='cpu',
                                  n_sigmas=15, n_samples=200):
    """Gaussian noise perturbation on transformer weights."""
    base_state = {k: v.clone() for k, v in model.state_dict().items()}
    weight_norm = sum(v.norm().item() ** 2 for v in base_state.values()) ** 0.5

    sigmas = np.logspace(-4, 0, n_sigmas)
    results = {}

    for sigma in sigmas:
        accs = []
        for _ in range(n_samples):
            noisy_state = {k: v + torch.randn_like(v) * sigma
                           for k, v in base_state.items()}
            model.load_state_dict(noisy_state)
            model.eval()
            with torch.no_grad():
                vm, vp = model(val_in)
                pred = torch.cat([vm.argmax(-1), vp.argmax(-1)], dim=1)
                acc = (pred == val_out).all(dim=1).float().mean().item()
            accs.append(acc)

        results[float(sigma)] = {
            'mean': float(np.mean(accs)),
            'std': float(np.std(accs)),
        }

    model.load_state_dict(base_state)
    return results, weight_norm


def program_perturbation_analysis(n_samples=200, n_mutations_range=None):
    """k-mutation damage curve for small SUBLEQ programs on 8-cell system."""
    if n_mutations_range is None:
        n_mutations_range = range(1, 7)

    # Program: mem[7] -= mem[6]; halt
    prog_mem = [6, 7, -1, 0, 0, 0, 0, 0]

    # Test cases: vary cells 6 and 7
    test_cases = []
    for v6 in range(-4, 5):
        for v7 in range(-4, 5):
            mem = list(prog_mem)
            mem[6] = v6
            mem[7] = v7
            state_in = tuple(mem) + (0,)
            state_out = subleq_step(state_in)
            test_cases.append((state_in, state_out))

    base_correct = sum(1 for sin, sout in test_cases
                       if subleq_step(sin) == sout)
    base_acc = base_correct / len(test_cases)

    damage_curve = {}
    for k in n_mutations_range:
        accs = []
        for _ in range(n_samples):
            mem = list(prog_mem)
            for _ in range(k):
                pos = np.random.randint(0, 6)  # 6 mutable cells
                mem[pos] = np.random.randint(-8, 8)

            n_correct = 0
            for state_in, expected_out in test_cases:
                test_mem = list(mem)
                test_mem[6] = state_in[6]
                test_mem[7] = state_in[7]
                result = subleq_step(tuple(test_mem) + (0,))
                if result == expected_out:
                    n_correct += 1
            accs.append(n_correct / len(test_cases))

        damage_curve[int(k)] = {
            'mean': float(np.mean(accs)),
            'std': float(np.std(accs)),
        }

    return {
        'negate': {
            'base_acc': base_acc,
            'n_test_cases': len(test_cases),
            'damage_curve': damage_curve,
        }
    }


# ============================================================
# MAIN
# ============================================================

def run_experiment(quick=False, device='cpu'):
    """Run the full B1 experiment."""
    if not HAS_TORCH:
        print("ERROR: PyTorch required")
        return None

    n_train = 20000 if not quick else 5000
    n_val = 5000 if not quick else 1000

    print(f"  Generating {n_train} training + {n_val} validation examples...")
    train_in_raw, train_out_raw = generate_dataset(n_train, seed=42)
    val_in_raw, val_out_raw = generate_dataset(n_val, seed=123)

    train_in = states_to_tensors(train_in_raw, device)
    train_out = states_to_tensors(train_out_raw, device)
    val_in = states_to_tensors(val_in_raw, device)
    val_out = states_to_tensors(val_out_raw, device)

    if quick:
        model = SUBLEQInterpreter(d_model=32, nhead=4, n_layers=2, dim_ff=64)
        n_epochs = 2000
    else:
        model = SUBLEQInterpreter(d_model=64, nhead=4, n_layers=4, dim_ff=128)
        n_epochs = 5000

    n_params = model.count_params()
    print(f"  Model: {n_params} parameters")
    print(f"  Training for {n_epochs} epochs...")
    t0 = time.time()
    val_acc = train_interpreter(model, train_in, train_out, val_in, val_out,
                                 device=device, n_epochs=n_epochs)
    train_time = time.time() - t0
    print(f"  Final validation accuracy: {val_acc:.4f} ({train_time:.1f}s)")

    print(f"\n  Weight perturbation analysis...")
    n_sigmas = 12 if not quick else 8
    n_samples_w = 150 if not quick else 50
    weight_results, weight_norm = weight_perturbation_analysis(
        model, val_in, val_out, device=device,
        n_sigmas=n_sigmas, n_samples=n_samples_w)

    for sigma, r in sorted(weight_results.items()):
        print(f"    sigma={sigma:.6f}: acc={r['mean']:.4f}")

    print(f"\n  Program perturbation analysis...")
    n_samples_p = 300 if not quick else 100
    prog_results = program_perturbation_analysis(
        n_samples=n_samples_p, n_mutations_range=range(1, 7))

    for prog_name, pr in prog_results.items():
        print(f"    {prog_name}: base_acc={pr['base_acc']:.3f}")
        for k, dr in sorted(pr['damage_curve'].items()):
            print(f"      k={k}: mean={dr['mean']:.4f}")

    os.makedirs("results/phase9", exist_ok=True)
    results = {
        'n_params': n_params,
        'weight_norm': weight_norm,
        'val_accuracy': val_acc,
        'train_time_s': round(train_time, 1),
        'n_train': n_train,
        'n_val': n_val,
        'weight_perturbation': {str(k): v for k, v in weight_results.items()},
        'program_perturbation': prog_results,
    }

    with open("results/phase9/b1_interpreter.json", "w") as f:
        json.dump(results, f, indent=2)
    torch.save(model.state_dict(), "results/phase9/b1_model.pt")
    print(f"\n  Saved results/phase9/b1_interpreter.json + b1_model.pt")
    return results


def generate_figure(results=None):
    """Generate fig11_interpreter.png."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from visualize import COLORS, save_fig

    if results is None:
        with open("results/phase9/b1_interpreter.json") as f:
            results = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # --- Panel A: Weight perturbation ---
    ax = axes[0]
    wp = results['weight_perturbation']
    sigmas = sorted(float(k) for k in wp.keys())
    means = [wp[str(s)]['mean'] for s in sigmas]
    stds = [wp[str(s)]['std'] for s in sigmas]
    w_norm = results['weight_norm']
    x_norm = [s / w_norm for s in sigmas]

    ax.fill_between(x_norm, [max(0, m-s) for m, s in zip(means, stds)],
                    [min(1, m+s) for m, s in zip(means, stds)],
                    alpha=0.15, color=COLORS['transformer'])
    ax.plot(x_norm, means, 'o-', color=COLORS['transformer'],
            markersize=4, linewidth=2, label='Interpreter weights')
    ax.axhline(y=1.0, color='gray', linestyle=':', alpha=0.3)
    ax.set_xlabel('Noise / weight norm')
    ax.set_ylabel('Full-state accuracy')
    ax.set_title('A. Interpreter weight robustness')
    ax.set_ylim(-0.05, 1.1)
    ax.set_xscale('log')
    ax.legend(fontsize=9)

    # --- Panel B: Program damage curve ---
    ax = axes[1]
    pp = results['program_perturbation']
    for prog_name, pr in pp.items():
        ks = sorted(int(k) for k in pr['damage_curve'].keys())
        means_p = [pr['damage_curve'][str(k)]['mean'] for k in ks]
        stds_p = [pr['damage_curve'][str(k)]['std'] for k in ks]
        ax.fill_between(ks, [max(0, m-s) for m, s in zip(means_p, stds_p)],
                        [min(1, m+s) for m, s in zip(means_p, stds_p)],
                        alpha=0.15, color=COLORS['subleq'])
        ax.plot(ks, means_p, 'o-', color=COLORS['subleq'],
                markersize=4, linewidth=2, label=f'SUBLEQ program')

    ax.axhline(y=1.0, color='gray', linestyle=':', alpha=0.3)
    ax.set_xlabel('Mutations (k)')
    ax.set_ylabel('Accuracy')
    ax.set_title('B. Program mutation damage')
    ax.set_ylim(-0.05, 1.1)
    ax.legend(fontsize=9)

    # --- Panel C: Side-by-side normalized comparison ---
    ax = axes[2]
    ax.plot(x_norm, means, 's-', color=COLORS['transformer'],
            markersize=4, linewidth=2, label='Interpreter weights')

    for prog_name, pr in pp.items():
        ks = sorted(int(k) for k in pr['damage_curve'].keys())
        means_p = [pr['damage_curve'][str(k)]['mean'] for k in ks]
        x_prog = [k / 6.0 for k in ks]
        ax.plot(x_prog, means_p, 'o-', color=COLORS['subleq'],
                markersize=4, linewidth=2, label='SUBLEQ program')
        break

    ax.axhline(y=1.0, color='gray', linestyle=':', alpha=0.3)
    ax.set_xlabel('Fraction of representation perturbed')
    ax.set_ylabel('Accuracy')
    ax.set_title('C. Same system, different geometry')
    ax.set_ylim(-0.05, 1.1)
    ax.legend(fontsize=9, loc='lower left')

    fig.suptitle('SUBLEQ Interpreter: Weight Space vs Program Space',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, 'fig11_interpreter')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='SUBLEQ interpreter transformer')
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--fig-only', action='store_true')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    if args.fig_only:
        print("Regenerating figure from saved data...")
        generate_figure()
    else:
        print("Running B1: Tiny SUBLEQ Interpreter Transformer...")
        results = run_experiment(quick=args.quick, device=args.device)
        if results:
            print("\nGenerating figure...")
            generate_figure(results)
            print("Done.")
