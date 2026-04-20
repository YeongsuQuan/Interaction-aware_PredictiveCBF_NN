# Interaction-Aware Predictive CBF with Neural Network World Model

A research framework for safe autonomous highway lane changing using interaction-aware Control Barrier Functions (CBFs) backed by a learned neural network world model.

---

## Overview

When an ego vehicle (EV) needs to merge into an adjacent lane, standard CBF formulations treat the surrounding vehicle (SV) as a passive obstacle with constant velocity. This leads to overly conservative control — the EV hesitates even when the SV is clearly yielding.

This project implements a **joint EV–SV world model** that predicts how the SV will react to the EV's merge through a Predictive IDM (P-IDM), or optionally a trained neural network. The resulting **Interaction-Aware CBF (ICBF)** encodes that cooperative response directly into the safety constraint, allowing the EV to merge more efficiently without sacrificing safety guarantees.

Three controllers are evaluated side-by-side:

| Method | SV Prediction | Tightening |
|--------|---------------|------------|
| **Baseline** | Constant velocity | — |
| **Nominal Proposed (ICBF)** | P-IDM / NN joint rollout | — |
| **Robust Proposed** | P-IDM / NN joint rollout | Disturbance-observer bound (Das & Burdick) |

---

## Features

- **Custom Gymnasium environment** (`LaneChangeTestEnv`): two-lane highway with a static obstacle in the EV's lane and a P-IDM surrounding vehicle in the target lane.
- **QP-based CBF controller** solved at every timestep via SLSQP; supports both continuous-time and discrete-time CBF variants.
- **Nonlinear joint rollout** (Stage 1): replaces linear position extrapolation with full Euler-step integration of the bicycle model + P-IDM over a configurable horizon.
- **Worst-case evaluation mode**: scans all rollout steps and picks the most dangerous predicted geometry (approximates Breeden & Panagou 2022, M\*).
- **Neural network world model**: a 2-hidden-layer MLP with LayerNorm, trained on MPC-generated transitions, can replace the analytic P-IDM rollout at inference time.
- **Robust CBF variant**: online disturbance observer estimates IDM model mismatch and tightens the constraint proportionally.
- **MPC data collector**: standalone kinematic bicycle simulation with SLSQP-based MPC generates diverse EV–SV interaction transitions for training.
- **Diagnostic logging**: per-step barrier values, constraint residuals, QP feasibility, and P-IDM signals saved as CSV for post-hoc analysis.
- **Dual visualization**: Python (matplotlib) plots generated automatically after each run; MATLAB script for publication-quality figures.

---

## Installation

```bash
# Install the custom environment package
pip install -e .

# Core dependencies
pip install numpy scipy torch gymnasium highway-env matplotlib pandas
```

Requires Python 3.10+. PyTorch is only needed at runtime if the NN world model is used; the P-IDM fallback runs without it.

---

## Usage

The typical workflow is three sequential steps, with an optional MATLAB plotting step at the end.

### Step 1 — Collect training data

```bash
python collect_training_data.py
```

Runs 500 MPC-controlled episodes in a standalone simulation (no Gymnasium overhead). Each episode randomises the SV driver style (conservative / normal / aggressive) and initial conditions. Transitions are saved as relative joint states `[ΔX, ΔY, ψ_e, v_e, v_s]` to `training_data/transitions.npz`.

### Step 2 — Train the NN world model

```bash
python train_nn_model.py
```

Trains a two-hidden-layer MLP on the collected transitions with early stopping and learning-rate scheduling. The full checkpoint (weights + normalisation statistics) is saved to `training_data/nn_world_model.pt`. If this file is absent, `run_cbf_comparison.py` falls back to the analytic P-IDM rollout automatically.

### Step 3 — Run the CBF comparison

```bash
python run_cbf_comparison.py
```

Runs one episode for each of the three controllers (baseline, nominal proposed, robust proposed) with a fixed random seed, then saves trajectory series and constraint diagnostics to `data/log_data/` and generates figures to `fig/`.

### Step 4 — Generate publication figures (MATLAB, optional)

Open `plot_results.m` in MATLAB and run. It reads the CSV files from `data/log_data/`, computes moose-CBF values, and saves seven EPS figures to `mat_fig/`.

---

## Project Structure

```
collect_training_data.py     MPC-based EV–SV transition collector
run_cbf_comparison.py        Run and compare the three CBF controllers
train_nn_model.py            Train the MLP world model on collected data
plot_results.m               MATLAB script for publication-quality figures
setup.py                     Package installation (pip install -e .)

highway_env_LC/
  __init__.py                Gymnasium environment registration
  envs/
    __init__.py              Package init
    lane_change_env.py       LaneChangeTestEnv: CBF-QP controller + P-IDM SV

training_data/
  transitions.npz            Collected EV–SV transition dataset
  nn_world_model.pt          Trained MLP checkpoint (weights + norm stats)

data/log_data/
  baseline_series.csv        Trajectory series — Baseline controller
  baseline_diagnostics.csv   Constraint diagnostics — Baseline
  proposed_series.csv        Trajectory series — Nominal Proposed
  proposed_diagnostics.csv   Constraint diagnostics — Nominal Proposed
  robust_series.csv          Trajectory series — Robust Proposed
  robust_diagnostics.csv     Constraint diagnostics — Robust Proposed
  obstacle_metadata.json     Environment parameters used for the logged run

fig/                         Python matplotlib output figures
mat_fig/                     MATLAB output figures
```

---

## Tech Stack

- **Python** 3.10+
- **[highway-env](https://github.com/Farama-Foundation/HighwayEnv)** — base autonomous driving simulation framework
- **[Gymnasium](https://gymnasium.farama.org/)** — RL environment API
- **PyTorch** — neural network world model (MLP with LayerNorm)
- **NumPy / SciPy** — MPC optimisation (SLSQP), QP constraint assembly, simulation
- **Matplotlib / Pandas** — trajectory visualisation and CSV I/O
- **MATLAB** — publication-quality EPS figure generation

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## Citation

```bibtex
@article{placeholder,
  title   = {Interaction-Aware Predictive Control Barrier Functions with a Neural Network World Model},
  author  = {},
  journal = {},
  year    = {2025},
}
```
