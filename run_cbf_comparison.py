"""
Run lane-change test comparing BASELINE and PROPOSED CBF controllers.

The baseline CBF uses an exogenous model with constant-velocity prediction.
The proposed CBF uses a physics-based interaction-aware joint EV-SV model.

Usage:
    python run_cbf_comparison.py

FIXES vs original:
  1. Added sv_H_pred and sv_L_F_H collection — these are the predicted-position
     barrier and its L_F term, which diverge between methods from step 1.
     (h_curr alone looks identical early on because it's current-position only.)
  2. diagnostic plots now use series["sv_constraint_residual"] as fallback
     when diagnostics dict residual is NaN, so plots are never blank.
  3. Added sv_H_pred and sv_L_F_H comparison panel to show early divergence.
"""

import json
import os
import time

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import highway_env_LC  # required to register custom envs


def run_episode_with_diagnostics(
    cbf_type: str = "baseline",
    max_steps: int = 300,
    sleep_s: float = 0.0,
    render: bool = False,
    verbose: bool = True,
    seed: int | None = None,
    use_dt_cbf: bool = False,
    extra_config: dict | None = None,
    nn_model_path: str | None = None,
):
    """
    Run a single episode and collect diagnostic + trajectory data.

    Returns:
        diagnostics:      dict with per-step constraint/control arrays
        series:           dict with trajectory arrays for plotting
        obstacle_params:  dict with environment parameters
    """
    render_mode = "human" if render else None

    config = {"cbf_type": cbf_type, "use_dt_cbf": use_dt_cbf}
    if extra_config:
        config.update(extra_config)
    if nn_model_path:
        config["nn_model_path"] = nn_model_path
    env = gym.make("highway-env-lc-test-v0", render_mode=render_mode, config=config)

    sim_freq = env.unwrapped.config.get("simulation_frequency", 1)
    dt = 1.0 / sim_freq

    if verbose:
        cbf_mode = "DT-CBF" if use_dt_cbf else "CT-CBF"
        print(f"\n=== Running {cbf_type.upper()} ({cbf_mode}) ===")
        print(f"simulation_frequency = {sim_freq} Hz, dt = {dt:.3f} s")

    obs, info = env.reset(seed=seed)

    env_unwrapped = env.unwrapped
    env_config    = env_unwrapped.config
    road          = env_unwrapped.road

    obstacle_params = {
        "moose_X":      float(getattr(env_unwrapped, "moose_X", 0.0)),
        "moose_Y":      float(getattr(env_unwrapped, "moose_Y", 0.0)),
        "r_a":          float(env_config.get("cbf_r_a_obs", 2.0)),
        "r_b":          float(env_config.get("cbf_r_b_obs", 2.0)),
        "cbf_r_a_sv":   float(env_config.get("cbf_r_a_sv",  4.5)),
        "cbf_r_b_sv":   float(env_config.get("cbf_r_b_sv",  2.5)),
        "clf_kappa_y":  float(env_config.get("clf_kappa_y",  1.5)),
        "clf_kappa_psi":float(env_config.get("clf_kappa_psi",1.5)),
        "qp_H_a":       float(env_config.get("qp_H_a",      1.0)),
        "qp_H_delta":   float(env_config.get("qp_H_delta",  1.0)),
        "qp_p_y":       float(env_config.get("qp_p_y",     25.0)),
        "qp_p_psi":     float(env_config.get("qp_p_psi",   15.0)),
    }

    # ── diagnostic arrays ────────────────────────────────────────────────────
    diagnostics = {k: [] for k in [
        "t", "a_cmd", "delta_cmd", "h_curr",
        "w_lead", "A_H0", "A_H1", "b_H",
        "lhs", "rhs", "residual", "active_flag",
    ]}

    # ── trajectory arrays ────────────────────────────────────────────────────
    ego_trajs = {k: [] for k in [
        "t", "x", "y", "vx", "vy", "speed", "lane", "heading",
        "delta", "a", "reward", "qp_feasible",
        "h_curr",           # current-position barrier (same geometry for both)
        "sv_H_pred",        # FIX: predicted-position barrier (differs from step 1)
        "sv_L_F_H",         # FIX: L_F H_pred (key term: dH/dvs * omega * a_IDM)
        "sv_constraint_active", "sv_constraint_residual",
        "pred_omega", "pred_a_idm", "pred_s_gap",
        "pidm_ev_close", "pidm_a_idm", "pidm_Y_e_pred",
        "worst_case_k", "worst_case_H",
    ]}
    sv_trajs = {k: [] for k in ["t", "x", "y", "vx", "vy", "speed"]}

    for step in range(max_steps):
        # ── Pre-step state at t = step*dt: read BEFORE env.step() ────────────
        # QP is solved inside env.step() using this state, so commands belong
        # at the same timestamp as the state they were computed from.
        ego      = env_unwrapped.vehicle
        vehicles = list(road.vehicles) if road is not None else []
        x_e,  y_e = ego.position
        heading_e  = float(getattr(ego, "heading", 0.0))
        speed_e    = float(getattr(ego, "speed",   0.0))
        lane_e     = ego.lane_index[2]
        x_sv_pre = y_sv_pre = speed_sv_pre = heading_sv_pre = np.nan
        for _veh in vehicles:
            if _veh is ego:
                continue
            x_sv_pre, y_sv_pre = _veh.position
            heading_sv_pre = float(getattr(_veh, "heading", 0.0))
            speed_sv_pre   = float(getattr(_veh, "speed",   0.0))
            break

        action = env.action_space.sample()   # ignored by env; QP decides control
        obs, reward, terminated, truncated, info = env.step(action)

        done  = terminated or truncated
        # Commands and diagnostics are computed from the pre-step state.
        # t_sim = step*dt aligns them with the state they acted on.
        t_sim = step * dt

        # ── read diagnostic attributes ────────────────────────────────────
        a_cmd     = getattr(ego, "a_cmd",    np.nan)
        delta_cmd = getattr(ego, "delta_cmd", np.nan)
        h_curr    = getattr(env_unwrapped, "last_h_curr", np.nan)

        if cbf_type == "proposed":
            w_lead   = getattr(env_unwrapped, "last_w_lead",        np.nan)
            A_H      = getattr(env_unwrapped, "last_A_H",           None)
            A_H0     = A_H[0] if A_H is not None else np.nan
            A_H1     = A_H[1] if A_H is not None else np.nan
            b_H      = getattr(env_unwrapped, "last_b_H",           np.nan)
            lhs      = getattr(env_unwrapped, "last_hocbf_lhs",     np.nan)
            rhs      = getattr(env_unwrapped, "last_hocbf_rhs",     np.nan)
            residual = getattr(env_unwrapped, "last_hocbf_residual", np.nan)
        else:
            w_lead   = np.nan
            A_H0     = np.nan
            A_H1     = np.nan
            b_H      = np.nan
            lhs      = getattr(env_unwrapped, "last_baseline_cbf_lhs",      np.nan)
            rhs      = getattr(env_unwrapped, "last_baseline_cbf_rhs",      np.nan)
            residual = getattr(env_unwrapped, "last_baseline_cbf_residual", np.nan)

        active_flag  = getattr(env_unwrapped, "last_sv_constraint_active", False)
        qp_feasible  = getattr(env_unwrapped, "last_qp_solved",            True)

        diagnostics["t"].append(t_sim)
        diagnostics["a_cmd"].append(a_cmd)
        diagnostics["delta_cmd"].append(delta_cmd)
        diagnostics["h_curr"].append(h_curr)
        diagnostics["w_lead"].append(w_lead)
        diagnostics["A_H0"].append(A_H0)
        diagnostics["A_H1"].append(A_H1)
        diagnostics["b_H"].append(b_H)
        diagnostics["lhs"].append(lhs)
        diagnostics["rhs"].append(rhs)
        diagnostics["residual"].append(residual)
        diagnostics["active_flag"].append(active_flag)

        # ── ego trajectory: pre-step state + commands at t = step*dt ─────────
        ego_trajs["t"].append(t_sim)
        ego_trajs["x"].append(x_e)
        ego_trajs["y"].append(y_e)
        ego_trajs["vx"].append(speed_e * np.cos(heading_e))
        ego_trajs["vy"].append(speed_e * np.sin(heading_e))
        ego_trajs["speed"].append(speed_e)
        ego_trajs["lane"].append(lane_e)
        ego_trajs["heading"].append(heading_e)
        ego_trajs["delta"].append(delta_cmd)
        ego_trajs["a"].append(a_cmd)
        ego_trajs["reward"].append(reward)
        ego_trajs["qp_feasible"].append(qp_feasible)
        ego_trajs["h_curr"].append(h_curr)
        # FIX: collect predicted-position barrier and its L_F term from info dict
        ego_trajs["sv_H_pred"].append(info.get("sv_H_pred", np.nan))
        ego_trajs["sv_L_F_H"].append(info.get("sv_L_F_H",  np.nan))
        ego_trajs["sv_constraint_active"].append(active_flag)
        ego_trajs["sv_constraint_residual"].append(
            getattr(env_unwrapped, "last_sv_constraint_residual", np.nan))
        ego_trajs["pred_omega"].append(
            getattr(env_unwrapped, "last_pred_omega", np.nan))
        ego_trajs["pred_a_idm"].append(
            getattr(env_unwrapped, "last_pred_a_idm", np.nan))
        ego_trajs["pred_s_gap"].append(
            getattr(env_unwrapped, "last_pred_s_gap", np.nan))
        ego_trajs["pidm_ev_close"].append(
            getattr(env_unwrapped, "last_pidm_ev_close", False))
        ego_trajs["pidm_a_idm"].append(
            getattr(env_unwrapped, "last_pidm_a_idm", np.nan))
        ego_trajs["pidm_Y_e_pred"].append(
            getattr(env_unwrapped, "last_pidm_Y_e_pred", np.nan))
        ego_trajs["worst_case_k"].append(
            getattr(env_unwrapped, "last_worst_case_step", np.nan))
        ego_trajs["worst_case_H"].append(
            getattr(env_unwrapped, "last_worst_case_H", np.nan))

        # ── SV trajectory: pre-step state at t = step*dt ─────────────────────
        sv_trajs["t"].append(t_sim)
        sv_trajs["x"].append(x_sv_pre)
        sv_trajs["y"].append(y_sv_pre)
        sv_trajs["vx"].append(speed_sv_pre * np.cos(heading_sv_pre) if not np.isnan(speed_sv_pre) else np.nan)
        sv_trajs["vy"].append(speed_sv_pre * np.sin(heading_sv_pre) if not np.isnan(speed_sv_pre) else np.nan)
        sv_trajs["speed"].append(speed_sv_pre)

        if verbose and (step % 20 == 0 or done):
            res_str = f"{residual:.4f}" if not np.isnan(residual) else "nan"
            print(f"  [{cbf_type.upper()}] step={step:3d} t={t_sim:.2f}s "
                  f"x={x_e:.1f} y={y_e:.2f} delta={delta_cmd} "
                  f"active={active_flag} residual={res_str}")

        if render:
            env.render()
            time.sleep(sleep_s)

        if done:
            if verbose:
                print(f"  [{cbf_type.upper()}] Episode ended at step {step}")
            break

    env.close()

    for k in diagnostics:
        diagnostics[k] = np.array(diagnostics[k])

    series = {
        "t":       np.array(ego_trajs["t"]),
        "x":       np.array(ego_trajs["x"]),
        "y":       np.array(ego_trajs["y"]),
        "vx":      np.array(ego_trajs["vx"]),
        "vy":      np.array(ego_trajs["vy"]),
        "speed":   np.array(ego_trajs["speed"]),
        "lane":    np.array(ego_trajs["lane"]),
        "heading": np.array(ego_trajs["heading"]),
        "delta":   np.array(ego_trajs["delta"],   dtype=float),
        "a":       np.array(ego_trajs["a"],        dtype=float),
        "qp_feasible":          np.array(ego_trajs["qp_feasible"], dtype=bool),
        "h_curr":               np.array(ego_trajs["h_curr"],      dtype=float),
        "sv_H_pred":            np.array(ego_trajs["sv_H_pred"],   dtype=float),  # FIX
        "sv_L_F_H":             np.array(ego_trajs["sv_L_F_H"],    dtype=float),  # FIX
        "sv_constraint_active": np.array(ego_trajs["sv_constraint_active"], dtype=bool),
        "sv_constraint_residual": np.array(ego_trajs["sv_constraint_residual"], dtype=float),
        "pred_omega":  np.array(ego_trajs["pred_omega"],  dtype=float),
        "pred_a_idm":  np.array(ego_trajs["pred_a_idm"],  dtype=float),
        "pred_s_gap":  np.array(ego_trajs["pred_s_gap"],  dtype=float),
        "pidm_ev_close": np.array(ego_trajs["pidm_ev_close"], dtype=bool),
        "pidm_a_idm":    np.array(ego_trajs["pidm_a_idm"],    dtype=float),
        "pidm_Y_e_pred": np.array(ego_trajs["pidm_Y_e_pred"], dtype=float),
        "worst_case_k": np.array(ego_trajs["worst_case_k"], dtype=float),
        "worst_case_H": np.array(ego_trajs["worst_case_H"], dtype=float),
        "x_sv":    np.array(sv_trajs["x"],   dtype=float),
        "y_sv":    np.array(sv_trajs["y"],   dtype=float),
        "vx_sv":   np.array(sv_trajs["vx"],  dtype=float),
        "vy_sv":   np.array(sv_trajs["vy"],  dtype=float),
        "speed_sv":np.array(sv_trajs["speed"], dtype=float),
    }

    return diagnostics, series, obstacle_params


def save_diagnostics_csv(diagnostics, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    pd.DataFrame({k: diagnostics[k] for k in diagnostics}).to_csv(filepath, index=False)
    print(f"Diagnostics saved to '{filepath}'")


def plot_comparison(baseline_series, proposed_series, baseline_obstacle_params,
                    robust_series=None):
    from matplotlib.patches import Polygon, Rectangle

    plt.rcParams.update({
        "font.size": 18, "axes.labelsize": 20, "axes.titlesize": 20,
        "legend.fontsize": 16, "xtick.labelsize": 16, "ytick.labelsize": 16,
        "axes.linewidth": 2.0,
    })
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    blue, orange, purple, green = colors[0], colors[1], colors[3], colors[2]
    trajlw, roadlw, vehlw = 3.5, 3.0, 2.5

    def _beautify(ax, xlabel=None, ylabel=None, title=None, equal=False):
        if xlabel: ax.set_xlabel(xlabel)
        if ylabel: ax.set_ylabel(ylabel)
        if title:  ax.set_title(title)
        if equal:  ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)
        ax.tick_params(direction="in", length=6, width=1.5)
        for sp in ax.spines.values(): sp.set_linewidth(roadlw)

    def _lane_geometry(bs, ps):
        all_lanes = np.concatenate([bs["lane"], ps["lane"]])
        centers = {}
        for lid in np.unique(all_lanes):
            ys = np.concatenate([bs["y"][bs["lane"]==lid], ps["y"][ps["lane"]==lid]])
            if ys.size: centers[lid] = np.mean(ys)
        lw = abs(sorted(centers.values())[1] - sorted(centers.values())[0]) \
             if len(centers) >= 2 else 3.5
        return centers, lw

    def _draw_road(ax, x0, x1, centers, lw):
        for c in centers.values():
            ax.add_patch(Rectangle((x0, c-lw/2), x1-x0, lw,
                                   facecolor="lightgray", edgecolor="none", alpha=0.2))
            ax.plot([x0, x1], [c, c], "--", color="0.7", lw=1.5)

    def _draw_vehicle(ax, x, y, yaw, color, lw, length=4.5, width=2.0):
        body  = np.array([[-length/2,-width/2],[-length/2,width/2],
                           [length/2, width/2],[ length/2,-width/2]])
        arrow = np.array([[length/2, 0],[length/2-0.6, width/2*0.6],
                           [length/2-0.6,-width/2*0.6]])
        R = np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        for pts, fc, ec, al in [(body, color, color, 0.7), (arrow, "k", "k", 0.8)]:
            ax.add_patch(Polygon(pts @ R.T + [x,y], closed=True,
                                 facecolor=fc, edgecolor=ec, alpha=al, linewidth=lw))

    centers, lw = _lane_geometry(baseline_series, proposed_series)
    x_all = np.concatenate([baseline_series["x"], baseline_series["x_sv"],
                             proposed_series["x"],  proposed_series["x_sv"]])
    y_all = np.concatenate([baseline_series["y"], baseline_series["y_sv"],
                             proposed_series["y"],  proposed_series["y_sv"]])
    xmin = np.nanmin(x_all) - 5;  xmax = np.nanmax(x_all) + 5
    ymin = np.nanmin(y_all) - 0.5*lw;  ymax = np.nanmax(y_all) + 0.5*lw

    moose_X = baseline_obstacle_params["moose_X"]
    moose_Y = baseline_obstacle_params["moose_Y"]
    ra, rb  = baseline_obstacle_params["r_a"], baseline_obstacle_params["r_b"]
    theta   = np.linspace(0, 2*np.pi, 100)
    ex, ey  = moose_X + ra*np.cos(theta), moose_Y + rb*np.sin(theta)

    os.makedirs("fig", exist_ok=True)

    traj_items = [
        ("baseline", baseline_series, "Baseline CBF: trajectory"),
        ("proposed", proposed_series, "Nominal proposed ICBF: trajectory"),
    ]
    if robust_series is not None:
        traj_items.append(("robust", robust_series, "Robust proposed ICBF: trajectory"))
    for tag, ser, title in traj_items:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        _draw_road(ax, xmin, xmax, centers, lw)
        feas = ser.get("qp_feasible", np.ones(len(ser["x"]), dtype=bool))
        label = "EV (feasible)"
        ax.plot(ser["x"][feas],  ser["y"][feas],  color=blue,   lw=trajlw, label=label)
        if np.any(~feas):
            ax.plot(ser["x"][~feas], ser["y"][~feas], color="red", lw=trajlw,
                    linestyle=":", label="EV (infeasible)")
        ax.plot(ser["x_sv"], ser["y_sv"], color=orange, lw=trajlw, ls="--", label="SV")
        _draw_vehicle(ax, ser["x"][0],  ser["y"][0],  ser["heading"][0],  blue, vehlw)
        _draw_vehicle(ax, ser["x"][-1], ser["y"][-1], ser["heading"][-1], blue, vehlw)
        ax.fill(ex, ey, color="#FF6B6B", alpha=0.4, edgecolor="darkred", lw=2, ls="--")
        ax.plot(moose_X, moose_Y, "r*", markersize=20)
        _beautify(ax, r"$X$ [m]", r"$Y$ [m]", title, equal=True)
        ax.set_xlim([xmin, xmax]);  ax.set_ylim([ymin, ymax])
        ax.legend(loc="best", frameon=True)
        plt.tight_layout()
        plt.savefig(f"fig/cbf_traj_{tag}.png", dpi=300, bbox_inches="tight")
        print(f"Saved fig/cbf_traj_{tag}.png")

    # Steering comparison
    fig, ax = plt.subplots(figsize=(8, 4.0))
    ax.step(baseline_series["t"], baseline_series["delta"], where="post",
            label="Baseline", color=blue,   lw=trajlw)
    ax.step(proposed_series["t"],  proposed_series["delta"],  where="post",
            label="Nominal proposed", color=purple, lw=trajlw, ls="--")
    if robust_series is not None:
        ax.step(robust_series["t"], robust_series["delta"], where="post",
                label="Robust proposed", color=green, lw=trajlw, ls=":")
    _beautify(ax, r"$t$ [s]", r"$\delta_e$ [rad]", "EV steering angle")
    ax.legend(loc="best", frameon=True)
    plt.tight_layout()
    plt.savefig("fig/cbf_steering_comparison.png", dpi=300, bbox_inches="tight")
    print("Saved fig/cbf_steering_comparison.png")
    plt.show()


def plot_sv_constraint_diagnostics(baseline_series, proposed_series,
                                   baseline_diagnostics=None, proposed_diagnostics=None,
                                   robust_series=None, robust_diagnostics=None):
    fig, axes = plt.subplots(4, 2, figsize=(14, 14))
    fig.suptitle("SV Constraint Diagnostics: Baseline vs Nominal vs Robust",
                 fontsize=14, fontweight="bold")

    t_b = np.array(baseline_series["t"])
    t_p = np.array(proposed_series["t"])
    t_r = np.array(robust_series["t"]) if robust_series is not None else np.array([])
    has_robust = robust_series is not None

    def _get(diag, series, key_diag, key_series, t):
        if diag is not None:
            v = diag.get(key_diag, None)
            if v is not None:
                arr = np.array(v, dtype=float)
                if not np.all(np.isnan(arr)):
                    return arr
        return np.array(series.get(key_series, [np.nan]*len(t)), dtype=float)

    # Row 0: current-position H (same geometry, diverges AFTER steering differs)
    ax = axes[0, 0]
    ax.plot(t_b, np.array(baseline_series["h_curr"], dtype=float), "b-", lw=1.5, label="Baseline")
    ax.plot(t_p, np.array(proposed_series["h_curr"],  dtype=float), "r-", lw=1.5, label="Nominal")
    if has_robust:
        ax.plot(t_r, np.array(robust_series["h_curr"], dtype=float), "g-", lw=1.5, label="Robust")
    ax.axhline(0, color="k", ls="--", lw=0.8, alpha=0.5)
    ax.set(xlabel="t [s]", ylabel="H_curr", title="Current-position barrier (diverges late)")
    ax.legend();  ax.grid(True, alpha=0.3)

    # FIX Row 0 col 1: predicted-position H — diverges from step 1
    ax = axes[0, 1]
    ax.plot(t_b, np.array(baseline_series.get("sv_H_pred", [np.nan]*len(t_b)), dtype=float),
            "b-", lw=1.5, label="Baseline")
    ax.plot(t_p, np.array(proposed_series.get("sv_H_pred",  [np.nan]*len(t_p)), dtype=float),
            "r-", lw=1.5, label="Nominal")
    if has_robust:
        ax.plot(t_r, np.array(robust_series.get("sv_H_pred", [np.nan]*len(t_r)), dtype=float),
                "g-", lw=1.5, label="Robust")
    ax.axhline(0, color="k", ls="--", lw=0.8, alpha=0.5)
    ax.set(xlabel="t [s]", ylabel="H_pred", title="Predicted-position barrier (diverges from t=0)")
    ax.legend();  ax.grid(True, alpha=0.3)

    # Row 1: L_F H_pred — the key term that differs (dH/dvs * omega * a_IDM)
    ax = axes[1, 0]
    ax.plot(t_b, np.array(baseline_series.get("sv_L_F_H", [np.nan]*len(t_b)), dtype=float),
            "b-", lw=1.5, label="Baseline (omega=0)")
    ax.plot(t_p, np.array(proposed_series.get("sv_L_F_H",  [np.nan]*len(t_p)), dtype=float),
            "r-", lw=1.5, label="Nominal (omega>0)")
    if has_robust:
        ax.plot(t_r, np.array(robust_series.get("sv_L_F_H", [np.nan]*len(t_r)), dtype=float),
                "g-", lw=1.5, label="Robust (omega>0)")
    ax.set(xlabel="t [s]", ylabel="L_F H_pred",
           title="L_F H_pred: differs via dH/dv_s · omega · a_IDM")
    ax.legend();  ax.grid(True, alpha=0.3)

    # Row 1 col 1: omega (proposed only)
    ax = axes[1, 1]
    ax.plot(t_b, np.array(baseline_series.get("pred_omega", [np.nan]*len(t_b)), dtype=float),
            "b-", lw=1.5, label="Baseline (always 0)")
    ax.plot(t_p, np.array(proposed_series.get("pred_omega",  [np.nan]*len(t_p)), dtype=float),
            "r-", lw=1.5, label="Nominal")
    if has_robust:
        ax.plot(t_r, np.array(robust_series.get("pred_omega", [np.nan]*len(t_r)), dtype=float),
                "g-", lw=1.5, label="Robust")
    ax.set(xlabel="t [s]", ylabel="omega_pred", title="Predictive gate omega")
    ax.legend();  ax.grid(True, alpha=0.3)

    # Row 2: residual
    ax = axes[2, 0]
    res_b = _get(baseline_diagnostics, baseline_series, "residual", "sv_constraint_residual", t_b)
    res_p = _get(proposed_diagnostics, proposed_series,  "residual", "sv_constraint_residual", t_p)
    ax.plot(t_b, res_b, "b-", lw=1.5, label="Baseline")
    ax.plot(t_p, res_p, "r-", lw=1.5, label="Nominal")
    if has_robust:
        res_r = _get(robust_diagnostics, robust_series, "residual", "sv_constraint_residual", t_r)
        ax.plot(t_r, res_r, "g-", lw=1.5, label="Robust")
    ax.axhline(0, color="k", ls="--", lw=0.8, alpha=0.5)
    ax.set(xlabel="t [s]", ylabel="Residual", title="Constraint residual (LHS - RHS >= 0)")
    ax.legend();  ax.grid(True, alpha=0.3)

    # Row 2 col 1: constraint active flag
    ax = axes[2, 1]
    act_b = np.array(baseline_series.get("sv_constraint_active", [False]*len(t_b)), dtype=bool)
    act_p = np.array(proposed_series.get("sv_constraint_active",  [False]*len(t_p)), dtype=bool)
    ax.fill_between(t_b, 0, act_b.astype(float), alpha=0.3, color="blue",  step="post", label=f"Baseline ({act_b.sum()} steps)")
    ax.fill_between(t_p, 0, act_p.astype(float), alpha=0.3, color="red",   step="post", label=f"Nominal ({act_p.sum()} steps)")
    if has_robust:
        act_r = np.array(robust_series.get("sv_constraint_active", [False]*len(t_r)), dtype=bool)
        ax.fill_between(t_r, 0, act_r.astype(float), alpha=0.3, color="green", step="post", label=f"Robust ({act_r.sum()} steps)")
    ax.set(xlabel="t [s]", ylabel="Active (1=yes)", title="Constraint active flag", ylim=[-0.1, 1.3])
    ax.legend();  ax.grid(True, alpha=0.3)

    # Row 3: steering
    ax = axes[3, 0]
    ax.plot(t_b, np.array(baseline_series["delta"], dtype=float), "b-", lw=1.5, label="Baseline")
    ax.plot(t_p, np.array(proposed_series["delta"],  dtype=float), "r-", lw=1.5, label="Nominal")
    if has_robust:
        ax.plot(t_r, np.array(robust_series["delta"], dtype=float), "g-", lw=1.5, label="Robust")
    ax.axhline(0, color="k", ls="--", lw=0.8, alpha=0.5)
    ax.set(xlabel="t [s]", ylabel="delta [rad]", title="Steering control")
    ax.legend();  ax.grid(True, alpha=0.3)

    # Row 3 col 1: P-IDM diagnostics — SV braking signal
    ax = axes[3, 1]
    pidm_close_b = np.array(baseline_series.get("pidm_ev_close", [False]*len(t_b)), dtype=bool)
    pidm_close_p = np.array(proposed_series.get("pidm_ev_close",  [False]*len(t_p)), dtype=bool)
    pidm_aidm_b  = np.array(baseline_series.get("pidm_a_idm", [np.nan]*len(t_b)), dtype=float)
    pidm_aidm_p  = np.array(proposed_series.get("pidm_a_idm",  [np.nan]*len(t_p)), dtype=float)
    ax.fill_between(t_b, 0, pidm_close_b.astype(float), alpha=0.25, color="blue",
                    step="post", label=f"Baseline in-window ({pidm_close_b.sum()})")
    ax.fill_between(t_p, 0, pidm_close_p.astype(float), alpha=0.25, color="red",
                    step="post", label=f"Nominal in-window ({pidm_close_p.sum()})")
    if has_robust:
        pidm_close_r = np.array(robust_series.get("pidm_ev_close", [False]*len(t_r)), dtype=bool)
        pidm_aidm_r  = np.array(robust_series.get("pidm_a_idm", [np.nan]*len(t_r)), dtype=float)
        ax.fill_between(t_r, 0, pidm_close_r.astype(float), alpha=0.25, color="green",
                        step="post", label=f"Robust in-window ({pidm_close_r.sum()})")
    ax2 = ax.twinx()
    ax2.plot(t_b, pidm_aidm_b, "b--", lw=1.5, label="Base SV a_IDM")
    ax2.plot(t_p, pidm_aidm_p, "r--", lw=1.5, label="Nom SV a_IDM")
    if has_robust:
        ax2.plot(t_r, pidm_aidm_r, "g--", lw=1.5, label="Rob SV a_IDM")
    ax2.set_ylabel("SV a_IDM [m/s²]", fontsize=10)
    ax2.legend(fontsize=9, loc="lower right")
    ax.set(xlabel="t [s]", ylabel="EV in coop window",
           title="P-IDM: SV braking signal (fill=EV in window, dashed=SV accel)")
    ax.set_ylim(-0.1, 1.3)
    ax.legend(fontsize=9, loc="upper right");  ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs("fig", exist_ok=True)
    plt.savefig("fig/sv_constraint_diagnostics.png", dpi=150, bbox_inches="tight")
    print("Saved fig/sv_constraint_diagnostics.png")
    plt.show()


def plot_worst_case_k(baseline_series, proposed_series, robust_series=None):
    """Plot worst-case rollout step k* and its barrier value H(k*) over time."""
    t_b = np.array(baseline_series["t"])
    t_p = np.array(proposed_series["t"])
    wk_b = np.array(baseline_series.get("worst_case_k", [np.nan]*len(t_b)), dtype=float)
    wk_p = np.array(proposed_series.get("worst_case_k",  [np.nan]*len(t_p)), dtype=float)
    wH_b = np.array(baseline_series.get("worst_case_H", [np.nan]*len(t_b)), dtype=float)
    wH_p = np.array(proposed_series.get("worst_case_H",  [np.nan]*len(t_p)), dtype=float)
    has_robust = robust_series is not None
    if has_robust:
        t_r  = np.array(robust_series["t"])
        wk_r = np.array(robust_series.get("worst_case_k", [np.nan]*len(t_r)), dtype=float)
        wH_r = np.array(robust_series.get("worst_case_H", [np.nan]*len(t_r)), dtype=float)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    fig.suptitle("Worst-case rollout evaluation point k* over simulation",
                 fontsize=13, fontweight="bold")

    ax = axes[0]
    ax.step(t_b, wk_b, where="post", color="blue",  lw=2.0, label="Baseline")
    ax.step(t_p, wk_p, where="post", color="red",   lw=2.0, label="Nominal proposed", ls="--")
    if has_robust:
        ax.step(t_r, wk_r, where="post", color="green", lw=2.0, label="Robust proposed", ls=":")
    ax.set_ylabel("k* (worst-case step index)")
    ax.set_title("k* = argmin_k H_k along rollout  (lower = danger earlier)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.step(t_b, wH_b, where="post", color="blue",  lw=2.0, label="Baseline")
    ax.step(t_p, wH_p, where="post", color="red",   lw=2.0, label="Nominal proposed", ls="--")
    if has_robust:
        ax.step(t_r, wH_r, where="post", color="green", lw=2.0, label="Robust proposed", ls=":")
    ax.axhline(0, color="k", ls="--", lw=0.8, alpha=0.5)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("H(k*)")
    ax.set_title("H at worst-case eval point  (more negative = tighter constraint)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs("fig", exist_ok=True)
    plt.savefig("fig/worst_case_k.png", dpi=150, bbox_inches="tight")
    print("Saved fig/worst_case_k.png")
    plt.show()


def save_series_to_csv(series, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    pd.DataFrame(series).to_csv(filepath, index=False)
    print(f"Series saved to '{filepath}'")


def plot_nn_vs_pidm_rollout(proposed_series, nn_proposed_series=None):
    """
    Side-by-side comparison of NN rollout vs P-IDM rollout for the nominal
    proposed method:
      - worst_case_k  : which rollout step was the most dangerous
      - worst_case_H  : barrier value at that step
    Saved to fig/nn_rollout_diagnostics.png.
    """
    if nn_proposed_series is None:
        return
    os.makedirs("fig", exist_ok=True)
    t_pidm = np.array(proposed_series["t"])
    t_nn   = np.array(nn_proposed_series["t"])
    wk_pidm = np.array(proposed_series.get("worst_case_k", [np.nan]*len(t_pidm)), dtype=float)
    wk_nn   = np.array(nn_proposed_series.get("worst_case_k", [np.nan]*len(t_nn)), dtype=float)
    wH_pidm = np.array(proposed_series.get("worst_case_H", [np.nan]*len(t_pidm)), dtype=float)
    wH_nn   = np.array(nn_proposed_series.get("worst_case_H", [np.nan]*len(t_nn)), dtype=float)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    fig.suptitle("NN rollout vs P-IDM rollout — Nominal Proposed",
                 fontsize=13, fontweight="bold")

    ax = axes[0]
    ax.step(t_pidm, wk_pidm, where="post", color="red",  lw=2.0, label="P-IDM rollout", ls="--")
    ax.step(t_nn,   wk_nn,   where="post", color="blue", lw=2.0, label="NN rollout")
    ax.set_ylabel("k* (worst-case step index)")
    ax.set_title("k* = argmin_k H_k along rollout")
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.step(t_pidm, wH_pidm, where="post", color="red",  lw=2.0, label="P-IDM rollout", ls="--")
    ax.step(t_nn,   wH_nn,   where="post", color="blue", lw=2.0, label="NN rollout")
    ax.axhline(0, color="k", ls="--", lw=0.8, alpha=0.5)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("H(k*)")
    ax.set_title("H at worst-case eval point  (more negative = tighter constraint)")
    ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("fig/nn_rollout_diagnostics.png", dpi=150, bbox_inches="tight")
    print("Saved fig/nn_rollout_diagnostics.png")
    plt.show()


def main():
    max_steps  = 100
    seed       = 123
    use_dt_cbf = False

    NN_MODEL_PATH = "training_data/nn_world_model.pt"
    if not os.path.isfile(NN_MODEL_PATH):
        print(f"WARNING: NN model not found at '{NN_MODEL_PATH}'. "
              "Run train_nn_model.py first. Falling back to P-IDM rollout.")
        NN_MODEL_PATH = None

    print("=" * 70)
    print("BASELINE vs NOMINAL PROPOSED vs ROBUST PROPOSED CBF COMPARISON")
    print("=" * 70)

    # ── Phase 1: Baseline (constant-velocity SV, no NN) ─────────────────────
    print("\n--- PHASE 1: Baseline ---")
    base_diag, base_series, base_params = run_episode_with_diagnostics(
        cbf_type="baseline", max_steps=max_steps, seed=seed,
        render=False, verbose=True,
        nn_model_path=None)           # baseline never uses NN
    save_diagnostics_csv(base_diag, "data/log_data/baseline_diagnostics.csv")
    save_series_to_csv(base_series,  "data/log_data/baseline_series.csv")

    # ── Phase 2: Nominal Proposed — NN rollout, no observer tightening ────────
    print("\n--- PHASE 2: Nominal Proposed ---")
    prop_diag, prop_series, prop_params = run_episode_with_diagnostics(
        cbf_type="proposed", max_steps=max_steps, seed=seed,
        render=False, verbose=True, use_dt_cbf=use_dt_cbf,
        extra_config={"proposed_cbf_mode": "nominal"},
        nn_model_path=NN_MODEL_PATH)
    save_diagnostics_csv(prop_diag, "data/log_data/proposed_diagnostics.csv")
    save_series_to_csv(prop_series,  "data/log_data/proposed_series.csv")

    # ── Phase 3: Robust Proposed — NN rollout + gate-free observer tightening ─
    print("\n--- PHASE 3: Robust Proposed ---")
    robu_diag, robu_series, robu_params = run_episode_with_diagnostics(
        cbf_type="proposed", max_steps=max_steps, seed=seed,
        render=False, verbose=True, use_dt_cbf=use_dt_cbf,
        extra_config={"proposed_cbf_mode": "robust"},
        nn_model_path=NN_MODEL_PATH)
    save_diagnostics_csv(robu_diag, "data/log_data/robust_diagnostics.csv")
    save_series_to_csv(robu_series,  "data/log_data/robust_series.csv")

    # ── Metadata ─────────────────────────────────────────────────────────────
    os.makedirs("data/log_data", exist_ok=True)
    with open("data/log_data/obstacle_metadata.json", "w") as f:
        json.dump({k: float(v) for k, v in {
            "moose_X": base_params["moose_X"], "moose_Y": base_params["moose_Y"],
            "moose_r_a": base_params["r_a"],   "moose_r_b": base_params["r_b"],
            "sv_r_a": base_params["cbf_r_a_sv"], "sv_r_b": base_params["cbf_r_b_sv"],
            "clf_kappa_y": base_params["clf_kappa_y"],
            "clf_kappa_psi": base_params["clf_kappa_psi"],
            "qp_H_a": base_params["qp_H_a"], "qp_H_delta": base_params["qp_H_delta"],
            "qp_p_y": base_params["qp_p_y"], "qp_p_psi": base_params["qp_p_psi"],
            "nn_model_used": NN_MODEL_PATH is not None,
        }.items()}, f, indent=2)

    # ── Summary ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY")
    print(f"NN model: {'loaded from ' + str(NN_MODEL_PATH) if NN_MODEL_PATH else 'NOT loaded (P-IDM fallback)'}")
    print("=" * 70)
    for tag, diag, series in [("Baseline",         base_diag, base_series),
                               ("Nominal Proposed", prop_diag, prop_series),
                               ("Robust Proposed",  robu_diag, robu_series)]:
        n = len(diag["t"])
        act = int(np.sum(np.array(series["sv_constraint_active"], dtype=bool)))
        print(f"\n{tag}:  {n} steps,  constraint active {act}/{n} steps")
        print(f"  mean h_curr:    {np.nanmean(diag['h_curr'].astype(float)):.3f}")
        print(f"  min  h_curr:    {np.nanmin(diag['h_curr'].astype(float)):.3f}")
        print(f"  mean residual:  {np.nanmean(diag['residual'].astype(float)):.3f}")
        if tag in ("Nominal Proposed", "Robust Proposed"):
            print(f"  mean omega:     {np.nanmean(np.array(series['pred_omega'], dtype=float)):.3f}")

    # ── Plots ────────────────────────────────────────────────────────────────
    print("\n--- Plots ---")
    plot_comparison(base_series, prop_series, base_params, robust_series=robu_series)
    plot_sv_constraint_diagnostics(base_series, prop_series, base_diag, prop_diag,
                                   robust_series=robu_series, robust_diagnostics=robu_diag)
    plot_worst_case_k(base_series, prop_series, robust_series=robu_series)

    print("\nDone. Figures saved to fig/")


if __name__ == "__main__":
    main()
