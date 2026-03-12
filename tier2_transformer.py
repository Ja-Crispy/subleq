"""
Tier 2: The comparison that makes it a paper.

Train a tiny transformer on modular addition, then compare:
  - Weight perturbation robustness (Gaussian noise at various σ)
  - Basin diameter in weight space vs Hamming diameter in SUBLEQ
  - Effective dimensionality of the solution manifold

This directly tests: "transformers have larger basins due to
overparameterization-induced symmetry."

Requirements: pip install torch (PyTorch)

Usage:
  python tier2_transformer.py                    # full run
  python tier2_transformer.py --quick            # reduced
  python tier2_transformer.py --N 5              # specific modulus
  python tier2_transformer.py --device cuda      # GPU

Output:
  results/tier2_results.json
"""

import argparse
import json
import os
import time
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("WARNING: PyTorch not installed. Install with: pip install torch")

from core import (
    make_mod_add_task, known_mod_add_solution, flow_through_seed,
    evaluate, mutate_single, hamming_distance
)


def ensure_results_dir():
    os.makedirs("results", exist_ok=True)


# ============================================================
# TINY TRANSFORMER FOR MODULAR ADDITION
# ============================================================

if HAS_TORCH:

    class TinyModAddTransformer(nn.Module):
        """
        Minimal transformer for (a + b) mod N.

        Input: two integers a, b (embedded)
        Output: softmax over N classes

        Architecture (deliberately small to match SUBLEQ scale):
          - Embedding: N → d_model
          - 1 transformer encoder layer (1 head)
          - Linear readout → N classes

        This is intentionally overparameterized relative to the task
        to create the basin structure we want to measure.
        """

        def __init__(self, N, d_model=32, nhead=1, dim_ff=64):
            super().__init__()
            self.N = N
            self.d_model = d_model
            self.embed = nn.Embedding(N, d_model)
            self.pos = nn.Parameter(torch.randn(2, d_model) * 0.02)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
                batch_first=True, dropout=0.0
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
            self.readout = nn.Linear(d_model, N)

        def forward(self, a, b):
            # a, b: (batch,) integers
            x_a = self.embed(a) + self.pos[0]
            x_b = self.embed(b) + self.pos[1]
            x = torch.stack([x_a, x_b], dim=1)  # (batch, 2, d_model)
            x = self.encoder(x)
            # Pool: take mean of both positions
            x = x.mean(dim=1)  # (batch, d_model)
            return self.readout(x)  # (batch, N)

        def count_params(self):
            return sum(p.numel() for p in self.parameters())


    class SimpleMLP(nn.Module):
        """
        Even simpler: MLP for mod-add.
        Input: one-hot(a) concat one-hot(b)
        Output: N classes
        """

        def __init__(self, N, hidden=64):
            super().__init__()
            self.N = N
            self.net = nn.Sequential(
                nn.Linear(2 * N, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, N),
            )

        def forward(self, a, b):
            a_oh = nn.functional.one_hot(a, self.N).float()
            b_oh = nn.functional.one_hot(b, self.N).float()
            x = torch.cat([a_oh, b_oh], dim=-1)
            return self.net(x)

        def count_params(self):
            return sum(p.numel() for p in self.parameters())


# ============================================================
# TRAINING
# ============================================================

def train_model(model, N, device='cpu', lr=1e-3, n_epochs=2000, verbose=True):
    """Train model on all (a, b) pairs for mod-add."""
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    # Full dataset
    pairs = [(a, b) for a in range(N) for b in range(N)]
    a_tensor = torch.tensor([p[0] for p in pairs], device=device)
    b_tensor = torch.tensor([p[1] for p in pairs], device=device)
    targets = torch.tensor([(a + b) % N for a, b in pairs], device=device)

    for epoch in range(n_epochs):
        model.train()
        logits = model(a_tensor, b_tensor)
        loss = criterion(logits, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if verbose and (epoch % (n_epochs // 10) == 0 or epoch == n_epochs - 1):
            model.eval()
            with torch.no_grad():
                preds = model(a_tensor, b_tensor).argmax(dim=-1)
                acc = (preds == targets).float().mean().item()
            print(f"    epoch {epoch:5d}: loss={loss.item():.4f}, acc={acc:.4f}")

            if acc >= 1.0:
                print(f"    Converged at epoch {epoch}")
                break

    # Final accuracy
    model.eval()
    with torch.no_grad():
        preds = model(a_tensor, b_tensor).argmax(dim=-1)
        acc = (preds == targets).float().mean().item()
    return acc


def eval_model(model, N, device='cpu'):
    """Evaluate model accuracy."""
    model.eval()
    pairs = [(a, b) for a in range(N) for b in range(N)]
    a_tensor = torch.tensor([p[0] for p in pairs], device=device)
    b_tensor = torch.tensor([p[1] for p in pairs], device=device)
    targets = torch.tensor([(a + b) % N for a, b in pairs], device=device)
    with torch.no_grad():
        preds = model(a_tensor, b_tensor).argmax(dim=-1)
        acc = (preds == targets).float().mean().item()
    return acc


# ============================================================
# 2a: WEIGHT PERTURBATION ROBUSTNESS
# ============================================================

def experiment_2a(N=5, device='cpu', n_sigmas=15, n_samples=200):
    """
    Train transformer, then measure accuracy under Gaussian weight noise.

    For each σ:
      - Add N(0, σ²) to all weights
      - Measure accuracy
      - Repeat n_samples times
      - Report mean, std, frac_perfect, frac_90
    """
    print("=" * 70)
    print(f"2a: WEIGHT PERTURBATION — Transformer (N={N})")
    print("=" * 70)

    model = TinyModAddTransformer(N, d_model=32, nhead=1, dim_ff=64).to(device)
    n_params = model.count_params()
    print(f"  Model: TinyModAddTransformer, {n_params} parameters")

    print(f"\n  Training...")
    acc = train_model(model, N, device=device, n_epochs=3000, verbose=True)
    print(f"  Final accuracy: {acc:.4f}")

    if acc < 1.0:
        print("  WARNING: Model did not converge to perfect accuracy.")

    # Save trained weights
    base_state = {k: v.clone() for k, v in model.state_dict().items()}

    # Weight norm for reference
    weight_norm = sum(v.norm().item() ** 2 for v in base_state.values()) ** 0.5
    print(f"  Weight L2 norm: {weight_norm:.4f}")

    # Sweep σ
    sigmas = np.logspace(-4, 1, n_sigmas)
    results_by_sigma = {}

    print(f"\n  {'sigma':>10s} {'mean_acc':>10s} {'std':>8s} "
          f"{'frac_100':>10s} {'frac_90':>10s} {'frac_50':>10s}")
    print(f"  {'-'*60}")

    for sigma in sigmas:
        accs = []
        for _ in range(n_samples):
            # Perturb weights
            noisy_state = {}
            for k, v in base_state.items():
                noise = torch.randn_like(v) * sigma
                noisy_state[k] = v + noise
            model.load_state_dict(noisy_state)
            a = eval_model(model, N, device)
            accs.append(a)

        accs = np.array(accs)
        results_by_sigma[float(sigma)] = {
            'mean': float(np.mean(accs)),
            'std': float(np.std(accs)),
            'frac_100': float(np.mean(accs >= 1.0)),
            'frac_90': float(np.mean(accs >= 0.9)),
            'frac_50': float(np.mean(accs >= 0.5)),
        }

        print(f"  {sigma:10.6f} {np.mean(accs):10.4f} {np.std(accs):8.4f} "
              f"{np.mean(accs >= 1.0):10.4f} {np.mean(accs >= 0.9):10.4f} "
              f"{np.mean(accs >= 0.5):10.4f}")

    # Restore original weights
    model.load_state_dict(base_state)

    # Find critical σ (where accuracy drops below 90%)
    for sigma in sigmas:
        if results_by_sigma[float(sigma)]['mean'] < 0.9:
            print(f"\n  Critical σ (acc < 0.9): {sigma:.6f}")
            print(f"  Critical σ / weight_norm: {sigma / weight_norm:.6f}")
            break

    return {
        'n_params': n_params,
        'weight_norm': weight_norm,
        'base_accuracy': acc,
        'perturbation_results': results_by_sigma,
    }


# ============================================================
# 2b: SUBLEQ PERTURBATION (for direct comparison)
# ============================================================

def experiment_2b(N=5, n_samples=2000):
    """
    Measure SUBLEQ program robustness under k-mutations.
    Direct comparison with transformer weight perturbation.
    """
    print(f"\n{'='*70}")
    print(f"2b: SUBLEQ PERTURBATION — Known solution (N={N})")
    print("=" * 70)

    task = make_mod_add_task(N=N)
    prog = known_mod_add_solution(task['n_instr'], task['slots'])
    base_f = evaluate(prog, task['n_cells'], task['output_slot'],
                      task['test_cases'], task['mem_template'])
    print(f"  Base fitness: {base_f:.4f}")
    print(f"  Program size: {task['n_instr'] * 3} values "
          f"({task['n_instr']} instructions × 3)")

    results_by_k = {}

    print(f"\n  {'k':>5s} {'mean_fit':>10s} {'std':>8s} "
          f"{'frac_100':>10s} {'frac_90':>10s} {'frac_50':>10s}")
    print(f"  {'-'*55}")

    for k in [1, 2, 3, 4, 5, 7, 10, 15, 20, 30]:
        fits = []
        for _ in range(n_samples):
            mutant = prog.copy()
            for _ in range(k):
                mutant = mutate_single(mutant, task['n_cells'], task['n_instr'])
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
        }

        print(f"  {k:5d} {np.mean(fits):10.4f} {np.std(fits):8.4f} "
              f"{np.mean(fits >= 1.0):10.4f} {np.mean(fits >= 0.9):10.4f} "
              f"{np.mean(fits >= 0.5):10.4f}")

    # Find critical k (where accuracy drops below 90%)
    for k in sorted(results_by_k.keys()):
        if results_by_k[k]['mean'] < 0.9:
            print(f"\n  Critical k (fitness < 0.9): {k}")
            print(f"  Critical k / program_size: "
                  f"{k / (task['n_instr'] * 3):.4f}")
            break

    return {
        'program_size': task['n_instr'] * 3,
        'base_fitness': base_f,
        'perturbation_results': results_by_k,
    }


# ============================================================
# 2c: BASIN DIAMETER COMPARISON
# ============================================================

def experiment_2c(N=5, device='cpu', n_walks=20, walk_len=200):
    """
    Compare neutral network diameter:
    - Transformer: random walk in weight space preserving 100% accuracy
    - SUBLEQ: random walk in program space preserving 100% fitness
    """
    print(f"\n{'='*70}")
    print(f"2c: BASIN DIAMETER COMPARISON (N={N})")
    print("=" * 70)

    # --- Transformer neutral walk ---
    print(f"\n  Transformer neutral walk:")
    model = TinyModAddTransformer(N, d_model=32, nhead=1, dim_ff=64).to(device)
    n_params = model.count_params()
    train_model(model, N, device=device, n_epochs=3000, verbose=False)

    base_state = {k: v.clone() for k, v in model.state_dict().items()}
    base_flat = torch.cat([v.flatten() for v in base_state.values()])

    t_drifts = []
    for walk in range(n_walks):
        current_state = {k: v.clone() for k, v in base_state.items()}
        max_drift = 0.0

        for step in range(walk_len):
            # Try small random perturbation
            found = False
            for attempt in range(50):
                candidate = {}
                sigma = 0.01  # small step size
                for k, v in current_state.items():
                    candidate[k] = v + torch.randn_like(v) * sigma
                model.load_state_dict(candidate)
                if eval_model(model, N, device) >= 1.0:
                    current_state = candidate
                    current_flat = torch.cat([v.flatten() for v in current_state.values()])
                    drift = (current_flat - base_flat).norm().item()
                    max_drift = max(max_drift, drift)
                    found = True
                    break
            if not found:
                break

        t_drifts.append(max_drift)

    model.load_state_dict(base_state)
    weight_norm = base_flat.norm().item()

    print(f"    {n_walks} walks, {walk_len} steps each")
    print(f"    Weight norm: {weight_norm:.4f}")
    print(f"    Mean max drift: {np.mean(t_drifts):.4f}")
    print(f"    Max drift: {np.max(t_drifts):.4f}")
    print(f"    Drift / weight_norm: {np.mean(t_drifts) / weight_norm:.4f}")

    # --- SUBLEQ neutral walk ---
    print(f"\n  SUBLEQ neutral walk:")
    task = make_mod_add_task(N=N)
    prog = known_mod_add_solution(task['n_instr'], task['slots'])
    prog_size = task['n_instr'] * 3

    s_drifts = []
    for walk in range(n_walks):
        current = prog.copy()
        max_drift = 0

        for step in range(walk_len):
            found = False
            for attempt in range(100):
                candidate = mutate_single(current, task['n_cells'], task['n_instr'])
                f = evaluate(candidate, task['n_cells'], task['output_slot'],
                             task['test_cases'], task['mem_template'])
                if f >= 1.0:
                    current = candidate
                    drift = hamming_distance(prog, current)
                    max_drift = max(max_drift, drift)
                    found = True
                    break
            if not found:
                break

        s_drifts.append(max_drift)

    print(f"    {n_walks} walks, {walk_len} steps each")
    print(f"    Program size: {prog_size} values")
    print(f"    Mean max Hamming drift: {np.mean(s_drifts):.1f}")
    print(f"    Max Hamming drift: {np.max(s_drifts)}")
    print(f"    Drift / program_size: {np.mean(s_drifts) / prog_size:.4f}")

    # --- Comparison ---
    print(f"\n  COMPARISON:")
    print(f"    Transformer: drift/norm = {np.mean(t_drifts)/weight_norm:.4f} "
          f"({n_params} params)")
    print(f"    SUBLEQ:      drift/size = {np.mean(s_drifts)/prog_size:.4f} "
          f"({prog_size} values)")
    print(f"    Ratio: {(np.mean(t_drifts)/weight_norm) / (np.mean(s_drifts)/prog_size + 1e-10):.2f}×")

    return {
        'transformer': {
            'n_params': n_params,
            'weight_norm': weight_norm,
            'mean_drift': float(np.mean(t_drifts)),
            'max_drift': float(np.max(t_drifts)),
            'drift_over_norm': float(np.mean(t_drifts) / weight_norm),
        },
        'subleq': {
            'prog_size': prog_size,
            'mean_drift': float(np.mean(s_drifts)),
            'max_drift': int(np.max(s_drifts)),
            'drift_over_size': float(np.mean(s_drifts) / prog_size),
        },
    }


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--N', type=int, default=5)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()

    if not HAS_TORCH:
        print("ERROR: PyTorch required. Install with: pip install torch")
        print("Running SUBLEQ-only experiments (2b)...")
        ensure_results_dir()
        r2b = experiment_2b(N=args.N, n_samples=500 if args.quick else 2000)
        with open("results/tier2_results.json", "w") as f:
            json.dump({'2b': r2b}, f, indent=2, default=str)
        return

    ensure_results_dir()
    all_results = {}

    n_samples = 50 if args.quick else 200
    n_walks = 5 if args.quick else 20
    walk_len = 50 if args.quick else 200

    r2a = experiment_2a(N=args.N, device=args.device,
                        n_sigmas=10 if args.quick else 15,
                        n_samples=n_samples)
    all_results['2a'] = r2a

    r2b = experiment_2b(N=args.N, n_samples=500 if args.quick else 2000)
    all_results['2b'] = r2b

    r2c = experiment_2c(N=args.N, device=args.device,
                        n_walks=n_walks, walk_len=walk_len)
    all_results['2c'] = r2c

    # Save
    with open("results/tier2_results.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to results/tier2_results.json")

    # Summary
    print(f"\n{'='*70}")
    print(f"TIER 2 SUMMARY")
    print(f"{'='*70}")
    print(f"""
  Transformer ({r2a['n_params']} params):
    Weight perturbation critical σ ~ where mean accuracy < 90%
    Neutral walk drift / weight_norm = {r2c['transformer']['drift_over_norm']:.4f}

  SUBLEQ ({r2b['program_size']} values):
    Mutation critical k ~ where mean fitness < 90%
    Neutral walk drift / program_size = {r2c['subleq']['drift_over_size']:.4f}

  The ratio measures relative basin width normalized by representation size.
  Higher = wider basin = more robust = easier to search.
    """)


if __name__ == "__main__":
    main()
