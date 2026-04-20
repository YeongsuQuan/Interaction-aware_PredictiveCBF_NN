"""collect_training_data.py

Emergency lane-change MPC + training data collection.

Setup
-----
- Straight two-lane road (upper Y=+2 m, lower Y=-2 m, lane width 4 m)
- EV starts in the upper lane.  A static obstacle sits ~15 m ahead of the EV
  in the same lane, forcing an emergency merge into the lower lane.
- SV occupies the lower lane, running P-IDM (Predictive IDM, same as lane_change_env.py
  sv_idm_style="conservative") and yields to the EV when the EV's predicted
  lateral position at T_pred=1.0 s ahead is within 1.0 m of the SV lane.
- EV prediction model: kinematic bicycle (matches highway_env _ego_step_bicycle).

MPC
---
- Horizon N=20, dt=0.1 s  (2 s look-ahead)
- Cost: Q_Y*(Y-y_tgt)^2 + Q_PSI*psi^2 + R_A*a^2 + R_D*delta^2
        + P_OBS * max(0, 1 - h_obs)^2   (soft ellipsoidal obstacle avoidance)
- Bounds: a in [-6, 6] m/s^2,  delta in [-1.8, 1.8] rad
- Solver: scipy SLSQP with warm-starting

Usage
-----
    python collect_training_data.py
"""

import os
import sys
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation

# ─── Road / lane geometry ──────────────────────────────────────────────────────
DT      = 0.1       # simulation time step [s]
LR      = 1.5       # bicycle rear-axle distance [m]
LW      = 4.0       # lane width [m]
UPPER_Y =  LW / 2   # upper lane centre Y  (+2.0 m)
LOWER_Y = -LW / 2   # lower lane centre Y  (-2.0 m) ← merge target

# ─── Control bounds ────────────────────────────────────────────────────────────
A_MIN, A_MAX = -6.0, 6.0    # acceleration  [m/s²]
D_MIN, D_MAX = -1.8, 1.8    # steering      [rad]

# ─── MPC parameters ────────────────────────────────────────────────────────────
N_HORIZON = 20      # prediction horizon (steps)
Q_Y       = 20.0    # lateral deviation weight   (↓ from 50 — less urgent pull)
Q_PSI     = 8.0     # heading deviation weight   (↓ from 10)
R_A       = 3.0     # acceleration effort weight (↑ from 0.5 — smoother accel)
R_D       = 30.0    # steering effort weight     (↑ from 5.0 — smoother steer)
P_OBS     = 300.0   # soft obstacle-avoidance penalty scale (↓ from 500)
R_A_OBS   = 2.0     # obstacle ellipse semi-axis (longitudinal) [m]
R_B_OBS   = 2.0     # obstacle ellipse semi-axis (lateral)      [m]

# ─── IDM / P-IDM styles (SV) ────────────────────────────────────────────────
# Mirrors lane_change_env.py IDM_PRESETS exactly.  One style is drawn at random per episode.
IDM_ACC_MAX = 6.0   # hard clip bound on |IDM accel| (all styles)
PIDM_STYLES = {
    "conservative": {
        "v0": 10.0, "a_max": 2.0, "b": 3.0, "s0": 10.0,
        "T": 1.5,   "delta": 4.0,
        "pidm_T_pred": 1.0, "pidm_coop_threshold": 1.0,
    },
    "normal": {
        "v0": 10.0, "a_max": 4.0, "b": 5.0, "s0": 10.0,
        "T": 1.5,   "delta": 4.0,
        "pidm_T_pred": 2.0, "pidm_coop_threshold": 2.0,
    },
    "aggressive": {
        "v0": 10.0, "a_max": 6.0, "b": 6.0, "s0": 10.0,
        "T": 1.5,   "delta": 4.0,
        "pidm_T_pred": 4.0, "pidm_coop_threshold": 3.0,
    },
}
PIDM_STYLE_NAMES = list(PIDM_STYLES.keys())

# ─── Episode termination ──────────────────────────────────────────────────────
MAX_STEPS   = 150   # hard timeout
DONE_BAND   = 0.1   # |Y_e - LOWER_Y| < DONE_BAND counts as "in target lane"
DONE_CONSEC = 10    # need this many consecutive in-lane steps to declare done

# ─── Data collection ──────────────────────────────────────────────────────────
N_EPISODES = 500


# ══════════════════════════════════════════════════════════════════════════════
# Physics helpers
# ══════════════════════════════════════════════════════════════════════════════

def _idm_accel(v_s: float, v_lead: float, s_gap: float) -> float:
    """IDM longitudinal acceleration (Treiber 2000, same as highway_env)."""
    s = max(float(s_gap), 0.1)
    dv = float(v_s) - float(v_lead)
    s_star = (IDM_S0 + v_s * IDM_T
              + v_s * dv / (2.0 * (IDM_A_MAX * IDM_B) ** 0.5))
    a = IDM_A_MAX * (1.0 - (v_s / IDM_V0) ** IDM_DELTA - (s_star / s) ** 2)
    return float(np.clip(a, -IDM_ACC_MAX, IDM_ACC_MAX))


def _pidm_sv_accel(Xe: float, Ye: float, psi_e: float, ve: float,
                   Xs: float, Ys: float, vs: float,
                   style: dict) -> float:
    """
    P-IDM acceleration for the SV, parameterised by a PIDM_STYLES entry.

    The SV picks the EV as its leader only when the EV's predicted lateral
    position at pidm_T_pred seconds ahead is within pidm_coop_threshold of
    the SV lane centre (LOWER_Y).
    """
    v0      = style["v0"]
    a_max   = style["a_max"]
    b       = style["b"]
    s0      = style["s0"]
    T       = style["T"]
    delta   = style["delta"]
    T_pred  = style["pidm_T_pred"]
    coop_th = style["pidm_coop_threshold"]

    # Predicted EV lateral position
    Y_e_pred = Ye + T_pred * ve * float(np.sin(psi_e))
    ev_lateral_close = abs(Y_e_pred - LOWER_Y) < coop_th
    ev_ahead = Xe > Xs

    if ev_lateral_close and ev_ahead:
        s_gap  = max(Xe - Xs, 0.1)
        dv     = float(vs - ve)
        s_star = (s0 + vs * T
                  + vs * dv / (2.0 * max(a_max * b, 1e-9) ** 0.5))
        return float(np.clip(
            a_max * (1.0 - (vs / max(v0, 1e-3)) ** delta
                     - (s_star / s_gap) ** 2),
            -IDM_ACC_MAX, IDM_ACC_MAX))
    else:
        return float(np.clip(
            a_max * (1.0 - (vs / max(v0, 1e-3)) ** delta),
            -IDM_ACC_MAX, IDM_ACC_MAX))


def _bicycle_step(X: float, Y: float, psi: float, v: float,
                  a: float, delta: float) -> tuple:
    """
    One DT forward-Euler step of the kinematic bicycle model.
    Linearised around heading — identical to highway_env's _ego_step_bicycle.
    """
    X_n   = X   + DT * (v * np.cos(psi) - v * np.sin(psi) * delta)
    Y_n   = Y   + DT * (v * np.sin(psi) + v * np.cos(psi) * delta)
    psi_n = psi + DT * v / LR * delta
    v_n   = max(0.0, v + DT * float(a))
    return float(X_n), float(Y_n), float(psi_n), float(v_n)


def _relative_state(Xe: float, Ye: float, psi_e: float, ve: float,
                    Xs: float, Ys: float, vs: float) -> np.ndarray:
    """
    Compute relative joint state z = [ΔX, ΔY, ψ_e, v_e, v_s].
    (ΔX, ΔY) is the SV position expressed in the EV body frame
    (matches highway_env's _ev_frame_relative convention).
    """
    dx = Xs - Xe
    dy = Ys - Ye
    c, s = np.cos(psi_e), np.sin(psi_e)
    return np.array([c * dx + s * dy,    # longitudinal gap in EV frame
                     -s * dx + c * dy,   # lateral gap in EV frame
                     psi_e, ve, vs], dtype=float)


# ══════════════════════════════════════════════════════════════════════════════
# MPC (SLSQP)
# ══════════════════════════════════════════════════════════════════════════════

def _mpc_cost(U_flat: np.ndarray,
              X0: float, Y0: float, psi0: float, v0: float,
              X_obs: float, Y_obs: float, y_target: float) -> float:
    """
    MPC objective function.
    U_flat: 1-D array of length 2*N_HORIZON with interleaved [a_k, delta_k].
    """
    X, Y, psi, v = float(X0), float(Y0), float(psi0), float(v0)
    cost = 0.0
    for k in range(N_HORIZON):
        a = float(U_flat[2 * k])
        d = float(U_flat[2 * k + 1])
        X, Y, psi, v = _bicycle_step(X, Y, psi, v, a, d)
        # Tracking
        cost += Q_Y * (Y - y_target) ** 2 + Q_PSI * psi ** 2
        # Effort
        cost += R_A * a ** 2 + R_D * d ** 2
        # Soft obstacle avoidance: penalise interior of ellipse
        h_obs = (X - X_obs) ** 2 / R_A_OBS ** 2 + (Y - Y_obs) ** 2 / R_B_OBS ** 2 - 1.0
        if h_obs < 0.0:
            cost += P_OBS * h_obs ** 2
    return cost


_BOUNDS: list = [(A_MIN, A_MAX), (D_MIN, D_MAX)] * N_HORIZON


def solve_mpc(X0: float, Y0: float, psi0: float, v0: float,
              X_obs: float, Y_obs: float, y_target: float,
              U_warm: np.ndarray | None = None) -> tuple:
    """
    Solve the MPC optimisation.

    Returns
    -------
    a_cmd     : float  — first-step acceleration command
    delta_cmd : float  — first-step steering command
    U_opt     : ndarray shape (2*N_HORIZON,) — full optimal sequence for warm-start
    """
    if U_warm is None:
        U0 = np.zeros(2 * N_HORIZON)
    else:
        # Shift warm start: drop first control pair, append zeros
        U0 = np.concatenate([U_warm[2:], np.zeros(2)])

    result = minimize(
        _mpc_cost, U0,
        args=(X0, Y0, psi0, v0, X_obs, Y_obs, y_target),
        method="SLSQP",
        bounds=_BOUNDS,
        options={"maxiter": 100, "ftol": 1e-6},
    )
    lo = np.array([b[0] for b in _BOUNDS])
    hi = np.array([b[1] for b in _BOUNDS])
    U_opt = np.clip(result.x, lo, hi)
    return float(U_opt[0]), float(U_opt[1]), U_opt


# ══════════════════════════════════════════════════════════════════════════════
# Simulation state
# ══════════════════════════════════════════════════════════════════════════════

class _Sim:
    """All mutable state for a single episode."""

    __slots__ = ["Xe", "Ye", "psi_e", "ve",
                 "Xs", "Ys", "vs",
                 "X_obs", "Y_obs", "t",
                 "_pidm_style", "_pidm_style_name"]

    def __init__(self, v_e0: float, v_s0: float, gap_x: float, obs_dist: float,
                 pidm_style: str = "conservative") -> None:
        self.Xe    = 20.0
        self.Ye    = UPPER_Y
        self.psi_e = 0.0
        self.ve    = float(v_e0)

        self.Xs    = 20.0 - float(gap_x)   # SV starts gap_x m behind EV
        self.Ys    = LOWER_Y
        self.vs    = float(v_s0)

        self.X_obs = 20.0 + float(obs_dist)
        self.Y_obs = UPPER_Y

        self.t = 0.0
        self._pidm_style_name = pidm_style
        self._pidm_style      = PIDM_STYLES[pidm_style]

    def _sv_accel(self) -> float:
        """P-IDM accel for SV — style chosen at episode construction."""
        return _pidm_sv_accel(
            self.Xe, self.Ye, self.psi_e, self.ve,
            self.Xs, self.Ys, self.vs, self._pidm_style)

    def step(self, a: float, delta: float) -> tuple:
        """
        Advance simulation by DT.

        Returns
        -------
        z_curr : ndarray (5,) — relative state before the step
        z_next : ndarray (5,) — relative state after the step
        """
        z_curr = _relative_state(
            self.Xe, self.Ye, self.psi_e, self.ve,
            self.Xs, self.Ys, self.vs)

        a_sv = self._sv_accel()

        # EV kinematic bicycle update
        self.Xe, self.Ye, self.psi_e, self.ve = _bicycle_step(
            self.Xe, self.Ye, self.psi_e, self.ve, a, delta)

        # SV straight-line IDM update (SV stays in lower lane)
        self.Xs += DT * self.vs
        self.vs  = max(0.0, self.vs + DT * a_sv)
        self.t  += DT

        z_next = _relative_state(
            self.Xe, self.Ye, self.psi_e, self.ve,
            self.Xs, self.Ys, self.vs)
        return z_curr, z_next


# ══════════════════════════════════════════════════════════════════════════════
# Rendering helpers (showcase only)
# ══════════════════════════════════════════════════════════════════════════════

def _draw_vehicle_box(ax, cx: float, cy: float, yaw: float,
                      color: str, label: str,
                      L: float = 4.5, W: float = 2.0) -> None:
    """Draw a filled rotated rectangle representing a vehicle."""
    corners = np.array([[-L/2, -W/2], [L/2, -W/2],
                         [L/2,  W/2], [-L/2,  W/2], [-L/2, -W/2]])
    R = np.array([[np.cos(yaw), -np.sin(yaw)],
                  [np.sin(yaw),  np.cos(yaw)]])
    pts = corners @ R.T + np.array([cx, cy])
    ax.fill(pts[:, 0], pts[:, 1], color=color, alpha=0.65, zorder=3)
    ax.plot(pts[:, 0], pts[:, 1], color="black", lw=1, zorder=4)
    ax.text(cx, cy, label, ha="center", va="center",
            fontsize=8, color="white", fontweight="bold", zorder=5)


# ══════════════════════════════════════════════════════════════════════════════
# Showcase
# ══════════════════════════════════════════════════════════════════════════════

def showcase() -> None:
    """
    Run one episode: print state to console, then replay as a blocking animation.
    Prompts the user to confirm before proceeding to data collection.
    """
    print("\n" + "=" * 62)
    print("SHOWCASE MODE  (simulating …)")
    print("=" * 62)

    sim    = _Sim(v_e0=10.0, v_s0=12.0, gap_x=6.0, obs_dist=15.0, pidm_style="conservative")
    U_warm = None
    consec = 0

    # ── Phase 1: simulate and collect frames ──────────────────────────────────
    Frame = dict   # type alias for clarity
    frames: list = []

    for step in range(MAX_STEPS):
        Xe0, Ye0, psi0, ve0 = sim.Xe, sim.Ye, sim.psi_e, sim.ve
        Xs0, Ys0, vs0       = sim.Xs, sim.Ys, sim.vs
        X_obs0, Y_obs0      = sim.X_obs, sim.Y_obs

        a_cmd, delta_cmd, U_warm = solve_mpc(
            Xe0, Ye0, psi0, ve0,
            sim.X_obs, sim.Y_obs, LOWER_Y, U_warm)

        z_curr, _ = sim.step(a_cmd, delta_cmd)

        # Console output
        print(f"\nstep={step:3d}  t={step * DT:.1f} s")
        print(f"  EV state : X={Xe0:8.2f}  Y={Ye0:+6.2f}  "
              f"psi={psi0:+7.3f} rad  v={ve0:5.2f} m/s")
        print(f"  Control  : a={a_cmd:+6.3f} m/s²  delta={delta_cmd:+6.3f} rad")
        print(f"  SV state : X={Xs0:8.2f}  Y={Ys0:+6.2f}  v={vs0:5.2f} m/s")
        print(f"  z (rel)  : ΔX={z_curr[0]:+7.3f}  ΔY={z_curr[1]:+7.3f}  "
              f"ψ={z_curr[2]:+6.3f}  v_e={z_curr[3]:.2f}  v_s={z_curr[4]:.2f}")

        # Save frame (post-step positions from sim, pre-step EV pose for drawing)
        frames.append({
            "t":     step * DT,
            "Xe":    Xe0, "Ye": Ye0, "psi_e": psi0,
            "Xs":    Xs0, "Ys": Ys0,
            "vs":    vs0,
            "X_obs": X_obs0, "Y_obs": Y_obs0,
            "hist_xe": [f["Xe"] for f in frames],
            "hist_ye": [f["Ye"] for f in frames],
            "hist_xs": [f["Xs"] for f in frames],
            "hist_ys": [f["Ys"] for f in frames],
        })

        if abs(sim.Ye - LOWER_Y) < DONE_BAND:
            consec += 1
        else:
            consec = 0
        if consec >= DONE_CONSEC:
            print(f"\n  → Lane change complete at step {step}, t={sim.t:.1f} s")
            break

    # ── Phase 2: replay as animation (blocking — works with any backend) ──────
    print(f"\nSimulation done ({len(frames)} frames). Opening animation …")

    X_obs_val = frames[0]["X_obs"]
    Y_obs_val = frames[0]["Y_obs"]
    all_xe = [f["Xe"] for f in frames]
    all_xs = [f["Xs"] for f in frames]
    xmin = min(min(all_xe), min(all_xs)) - 10
    xmax = X_obs_val + 12
    ymin, ymax = LOWER_Y - 2.0, UPPER_Y + 2.0

    fig, ax = plt.subplots(figsize=(14, 4))

    def _update(i: int):
        fr = frames[i]
        ax.cla()

        # Road background
        ax.add_patch(patches.Rectangle(
            (xmin, LOWER_Y - LW / 2), xmax - xmin, 2 * LW,
            facecolor="#c8c8c8", edgecolor="none", alpha=0.35, zorder=0))
        for y_line, ls in [(UPPER_Y, "--"), (LOWER_Y, "--"), (0.0, "-")]:
            ax.plot([xmin, xmax], [y_line, y_line],
                    color="white", lw=1.5 if ls == "--" else 0.8,
                    ls=ls, alpha=0.7, zorder=1)

        # Trajectory history
        hx, hy = fr["hist_xe"], fr["hist_ye"]
        sx, sy = fr["hist_xs"], fr["hist_ys"]
        if len(hx) > 1:
            ax.plot(hx, hy, color="royalblue",  lw=1.5, alpha=0.55, label="EV path", zorder=2)
            ax.plot(sx, sy, color="darkorange", lw=1.5, ls="--", alpha=0.55, label="SV path", zorder=2)

        # Vehicles
        _draw_vehicle_box(ax, fr["Xe"], fr["Ye"], fr["psi_e"], "royalblue",  "EV")
        _draw_vehicle_box(ax, fr["Xs"], fr["Ys"], 0.0,         "darkorange", "SV")

        # Obstacle
        ax.add_patch(patches.Ellipse(
            (X_obs_val, Y_obs_val), 2 * R_A_OBS, 2 * R_B_OBS,
            facecolor="crimson", edgecolor="darkred", lw=2, alpha=0.55, zorder=3))
        ax.plot(X_obs_val, Y_obs_val, "r*", markersize=12, zorder=4, label="Obstacle")

        ax.set_xlim([xmin, xmax])
        ax.set_ylim([ymin, ymax])
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.set_title(
            f"t = {fr['t']:.1f} s   "
            f"Y_e = {fr['Ye']:+.2f} m   "
            f"SV style = conservative")
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()

    anim = FuncAnimation(fig, _update, frames=len(frames),
                         interval=100, repeat=False)
    plt.show()   # blocks until the animation window is closed

    # ── SV velocity plot ──────────────────────────────────────────────────────
    t_arr  = np.array([f["t"]  for f in frames])
    vs_arr = np.array([f["vs"] for f in frames])

    fig2, ax2 = plt.subplots(figsize=(9, 3.5))
    ax2.plot(t_arr, vs_arr, color="darkorange", lw=2.0, label="SV speed")
    _v0 = PIDM_STYLES["conservative"]["v0"]
    ax2.axhline(_v0, color="gray", lw=1.0, ls="--", label=f"v₀ = {_v0} m/s  (P-IDM conservative)")
    ax2.set_xlabel("t  [s]")
    ax2.set_ylabel("v_s  [m/s]")
    ax2.set_title("SV longitudinal velocity  (showcase episode)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    plt.show()   # blocks until this window is closed

    ans = input("\nShowcase complete. MPC looks correct? (y/n): ").strip().lower()
    if ans != "y":
        print("Exiting. Tune MPC parameters and re-run.")
        sys.exit(0)

    print("Confirmed. Proceeding to data collection…\n")


# ══════════════════════════════════════════════════════════════════════════════
# Data collection
# ══════════════════════════════════════════════════════════════════════════════

def _run_episode_data(v_e0: float, v_s0: float,
                      gap_x: float, obs_dist: float,
                      pidm_style: str = "conservative") -> list:
    """
    Run one data-collection episode (no rendering).

    Returns
    -------
    List of (z_k, u_k, z_{k+1}) tuples, each a pair of ndarray(5,) and ndarray(2,).
    """
    sim        = _Sim(v_e0, v_s0, gap_x, obs_dist, pidm_style=pidm_style)
    U_warm     = None
    transitions: list = []
    consec     = 0

    for _ in range(MAX_STEPS):
        a, delta, U_warm = solve_mpc(
            sim.Xe, sim.Ye, sim.psi_e, sim.ve,
            sim.X_obs, sim.Y_obs, LOWER_Y, U_warm)

        z_curr, z_next = sim.step(a, delta)
        transitions.append((
            z_curr.copy(),
            np.array([a, delta], dtype=float),
            z_next.copy(),
        ))

        if abs(sim.Ye - LOWER_Y) < DONE_BAND:
            consec += 1
        else:
            consec = 0
        if consec >= DONE_CONSEC:
            break

    return transitions


def collect_data() -> None:
    """
    Collect N_EPISODES episodes with randomised initial conditions and save
    transition tuples to training_data/transitions.npz.
    """
    rng = np.random.default_rng(seed=42)

    all_z:      list = []
    all_u:      list = []
    all_z_next: list = []
    n_success = 0

    print("=" * 62)
    print(f"DATA COLLECTION  ({N_EPISODES} episodes)")
    print("=" * 62)

    for ep in range(N_EPISODES):
        # Randomise initial conditions
        v_e0     = float(rng.uniform(8.0,  12.0))
        v_s0     = float(rng.uniform(10.0, 15.0))
        gap_x    = float(rng.uniform(4.0,   8.0))
        obs_dist = float(rng.uniform(12.0, 18.0))
        # Randomly select P-IDM style for this episode
        pidm_style = PIDM_STYLE_NAMES[int(rng.integers(len(PIDM_STYLE_NAMES)))]

        trans = _run_episode_data(v_e0, v_s0, gap_x, obs_dist, pidm_style=pidm_style)

        if trans:
            n_success += 1
            for z, u, zn in trans:
                all_z.append(z)
                all_u.append(u)
                all_z_next.append(zn)

        if (ep + 1) % 50 == 0:
            print(f"  Episode {ep + 1:4d}/{N_EPISODES}  "
                  f"[{pidm_style:>12s}]  "
                  f"transitions collected: {len(all_z)}")

    # Save
    os.makedirs("training_data", exist_ok=True)
    savepath = os.path.join("training_data", "transitions.npz")

    Z      = np.array(all_z,      dtype=float)   # (N, 5)
    U      = np.array(all_u,      dtype=float)   # (N, 2)
    Z_next = np.array(all_z_next, dtype=float)   # (N, 5)

    np.savez(savepath, z=Z, u=U, z_next=Z_next)

    print(f"\nCollected {len(all_z)} transitions from {n_success} episodes. "
          f"Saved to {savepath}")
    if len(all_z) > 0:
        print(f"  z      shape: {Z.shape}")
        print(f"  u      shape: {U.shape}")
        print(f"  z_next shape: {Z_next.shape}")


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    showcase()
    collect_data()
