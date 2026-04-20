"""
Lane-change CBF environment — velocity-aware predicted-position barrier.

STAGE 1 MODIFICATION: Nonlinear Joint Rollout
----------------------------------------------
Previously, the predicted positions used a linear extrapolation:
    dX_pred = dX + T*(v_s*cos(psi_e) - v_e)   # constant-velocity assumption
    dY_pred = dY + T*(-v_s*sin(psi_e))

The key weakness: v_s is held constant over the horizon, so the SV's
P-IDM deceleration response only enters through dH/dv_s * omega * a_IDM
at the CURRENT instant — a first-order approximation of the full braking
trajectory.

Stage 1 replaces linear extrapolation with N_ROLLOUT Euler steps of the
full joint dynamics:
    EV  : bicycle model under u=0 (zero accel, zero steer) or CLF nominal
    SV  : P-IDM (proposed) or constant-velocity (baseline)

ROLLOUT EVALUATION MODE  (rollout_eval_mode)
--------------------------------------------
"endpoint"  [default]:
    Evaluate H at the FIXED terminal state after all N rollout steps.
    T_eval = n_rollout / sim_freq (e.g. 2.5 s).
    The original Stage 1 behaviour — cheap, stable, no search required.
    Equivalent to linear extrapolation but SV speed now reflects P-IDM
    braking accumulated over the full horizon.

"worst_case"  [approximation of Breeden & Panagou M*]:
    Run all N rollout steps and record H_k at every step k.
    Select the state k* where H_k is MINIMUM (most dangerous moment).
    Use that state as the CBF evaluation point.
    T_eval = k* / sim_freq  (<= n_rollout / sim_freq).

    Connection to Breeden & Panagou 2022:
      M* = argmax_{tau} h(tau, p(tau))  [worst violation along path]
      We approximate this as  k* = argmin_k H_k  (same concept, discrete).
      We do NOT include their margin term m(R-t) — just use the worst-case
      geometry as the evaluation point.  This is strictly cheaper and keeps
      the CBF structure identical; only the evaluation state changes.

    Proposed vs Baseline under worst_case:
      Proposed  : P-IDM => SV brakes => gap grows => H_k rises over time
                  => worst-case k* occurs EARLY (before gap opens)
                  => H at k* less negative than baseline => less conservative
      Baseline  : constant-v => gap stays small or closes
                  => worst-case k* may be later, H more negative => tighter

WHY ALL PREVIOUS VERSIONS GAVE IDENTICAL RESULTS
-------------------------------------------------
Every previous barrier was position-only:
    H = a_s*(Xe-Xs)^2 + b_s*(Ye-Ys)^2 - 1

Consequence: dH/dv_s = 0.
Therefore: L_F H = grad_H @ F contains grad_H[3]*F[3] = 0 * omega*a_IDM = 0.
omega never appears in L_F H regardless of its value.
The constraint L_F H + L_G H @ u >= -kappa*H is IDENTICAL for proposed and baseline.
"""

import os
import numpy as np
from scipy.optimize import minimize
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.road.road import RoadNetwork
from highway_env.road.lane import StraightLane, LineType, AbstractLane
from highway_env.road.regulation import RegulatedRoad
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.controller import ControlledVehicle


# ── NN world-model loader (module-level so lane_change_env.py can be imported without torch) ──

def load_nn_world_model(path: str):
    """
    Load the trained MLP world model and normalisation statistics.

    Architecture (must match train_nn_model.py):
        concat(z, u)  →  Linear(7→128) → LayerNorm → ReLU → Linear(128→128) → LayerNorm → ReLU → Linear(128→5)

    Parameters
    ----------
    path : str
        Path to the checkpoint saved by train_nn_model.py.

    Returns
    -------
    model     : torch.nn.Module in eval() mode
    z_mean    : np.ndarray(5,)  — relative-state input mean
    z_std     : np.ndarray(5,)  — relative-state input std
    u_mean    : np.ndarray(2,)  — control input mean
    u_std     : np.ndarray(2,)  — control input std
    znext_mean: np.ndarray(5,)  — relative-state output mean
    znext_std : np.ndarray(5,)  — relative-state output std
    """
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required to use the NN world model. "
            "Install it with: pip install torch"
        ) from exc

    class _NNWorldModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(7, 128), nn.LayerNorm(128), nn.ReLU(),
                nn.Linear(128, 128), nn.LayerNorm(128), nn.ReLU(),
                nn.Linear(128, 5),
            )

        def forward(self, x):
            return self.net(x)

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = _NNWorldModel()
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    def _to_np(key):
        v = ckpt[key]
        return v.numpy().astype(np.float32) if hasattr(v, "numpy") else np.array(v, dtype=np.float32)

    return (
        model,
        _to_np("z_mean"),  _to_np("z_std"),
        _to_np("u_mean"),  _to_np("u_std"),
        _to_np("znext_mean"), _to_np("znext_std"),
    )


class LaneChangeTestEnv(AbstractEnv):

    # Each preset fully characterises a driver type:
    #   a_max, b, s0, T, delta  — IDM kinematic params
    #   pidm_T_pred             — how far ahead SV predicts EV lateral position
    #                             larger => detects merge intent earlier => more cooperative
    #   pidm_coop_threshold     — lateral distance (m) within which SV counts EV as a leader
    #                             larger => SV yields even when EV is still far from its lane
    #
    # Mismatch test: set sv_idm_style != joint_model_idm_style.
    # The proposed method uses joint_model_idm_style for its internal rollout;
    # the actual SV uses sv_idm_style.  Safety degrades when the joint model
    # over-estimates SV cooperation (joint=aggressive, sv=conservative).
    IDM_PRESETS = {
        "conservative": {"a_max": 2.0, "b": 3.0, "s0": 10.0, "T": 1.5, "delta": 4.0, "v0": 10.0,
                         "pidm_T_pred": 1.0, "pidm_coop_threshold": 1.0},
        "normal":       {"a_max": 4.0, "b": 5.0, "s0": 10.0, "T": 1.5, "delta": 4.0, "v0": 10.0,
                         "pidm_T_pred": 2.0, "pidm_coop_threshold": 2.0},
        "aggressive":   {"a_max": 6.0, "b": 6.0, "s0": 10.0, "T": 1.5, "delta": 4.0, "v0": 10.0,
                         "pidm_T_pred": 4.0, "pidm_coop_threshold": 3.0},
    }

    @classmethod
    def default_config(cls) -> dict:
        config = super().default_config()
        config.update({
            "cbf_r_a_sv": 4.5,  "cbf_r_b_sv": 2.5,
            "cbf_r_a_obs": 2.5, "cbf_r_b_obs": 2.5,
            "clf_kappa_y": 1.5, "clf_kappa_psi": 1.5,
            "qp_H_a": 1.0, "qp_H_delta": 1.0,
            "qp_p_y": 25.0, "qp_p_psi": 15.0,
            # CT-CBF class-K gains
            "kappa_H_sv":  5,   # SV predicted-position barrier
            "kappa_H_obs": 5,   # moose barrier
            # Prediction horizon for the velocity-aware SV barrier.
            # H_pred is evaluated at positions predicted T_pred seconds ahead.
            # For Stage 1, this is the total rollout duration = n_rollout / sim_freq.
            "cbf_T_pred": 2.5,    # [s]
            # ---------------------------------------------------------------
            # STAGE 1: Nonlinear rollout parameters
            # n_rollout: number of Euler steps for _rollout_joint().
            #   Total horizon = n_rollout * (1 / simulation_frequency) seconds.
            #   e.g. n_rollout=25 with sim_freq=10 => T=2.5s, same as cbf_T_pred.
            # ---------------------------------------------------------------
            "n_rollout": 20,
            # EV control used inside the nonlinear rollout (Stage 1):
            #   "zero"    — zero acceleration and zero steering (coast straight)
            #   "clf"     — raw CLF nominal steering toward y_target (no safety filter).
            #   "clf_obs_cf" — CLF + moose CBF closed-form nominal controller.
            #               SV CBF is NOT enforced during the rollout — the EV
            #               merges freely (moose-aware) without avoiding the SV.
            #               Worst-case evaluation scans SV CBF only (H_sv at each
            #               step k), so k* reflects the most dangerous EV-SV
            #               geometry along an uninhibited merge path.
            #               Proposed: P-IDM brakes → gap opens along path → k*
            #               early, H_sv mild → outer QP feasible.
            #               Baseline: constant-v SV → gap closes → H_sv at k*
            #               deeply negative → outer QP infeasible.
            #               O(1) arithmetic per step, no solver.
            "rollout_ev_mode": "clf",
            # ---------------------------------------------------------------
            # ROLLOUT EVALUATION MODE — where along the rollout to evaluate H:
            #   "endpoint"   — use the fixed terminal state after all N steps.
            #                  Original Stage 1 behaviour. Cheap and stable.
            #
            #   "worst_case" — scan all N steps, pick state k* with minimum H
            #                  (most dangerous predicted moment along trajectory).
            #                  Approximates M* from Breeden & Panagou 2022.
            #                  No extra compute: rollout already runs N steps.
            #                  T_eval = k*/sim_freq  (<= n_rollout/sim_freq).
            # ---------------------------------------------------------------
            "rollout_eval_mode": "worst_case",
            # ---------------------------------------------------------------
            # FULL PCBF (Option 3 — Breeden & Panagou 2022):
            #   If True, propagate the rollout Jacobian dz_{k*}/dz_0 forward
            #   through every step from 0 to k*, then compute:
            #
            #     g_H = (dH/dz_{k*}) @ J_{k*}          [shape: (7,)]
            #
            #   and use it at the CURRENT state z_0 to form:
            #
            #     L_F H = g_H @ F(z_0)   (correct drift term)
            #     L_G H = g_H @ G(z_0)   (correct input sensitivity)
            #
            #   This is the proper d/dt H(z_{k*}(z_0(t))) Lie derivative.
            #   QP stays linear in u because g_H and J are precomputed constants;
            #   only G(z_0) (a function of the known current state) multiplies u.
            #
            #   Cost: 7 * 2 * k* extra step evaluations (numerical Jacobian via
            #   central differences). With k*<=25 this is at most ~350 evaluations,
            #   each just arithmetic — negligible vs SLSQP overhead.
            # IDM model
            "idm_s_min": 0.1,
            "sv_idm_style":          "conservative",  # "normal", "conservative", "aggressive", or "custom"
            "sv_idm_comfort_acc_max": None, "sv_idm_comfort_acc_min": None,
            "sv_idm_distance_wanted": None, "sv_idm_time_wanted":     None,
            "sv_idm_delta":           None,
            # P-IDM (Predictive IDM) -- Brito et al. 2022.
            # PIDM params are now per-driver-type (pulled from IDM_PRESETS).
            # sv_idm_style controls the ACTUAL SV (both IDM kinematic + PIDM params).
            # Override any single PIDM param independently (takes precedence over preset):
            "sv_pidm_T_pred":           None,   # None => use sv_idm_style preset value
            "sv_pidm_coop_threshold":   None,
            "use_pidm":            True,
            "observation": {
                "type": "Kinematics", "vehicles_count": 2,
                "features": ["presence","x","y","vx","vy","cos_h","sin_h"],
                "absolute": True, "flatten": False,
            },
            "action": {
                "type": "ContinuousAction",
                "longitudinal": True, "lateral": True, "dynamical": True,
                "acceleration_range": [-float("inf"), float("inf")],
                "steering_range":     [-float("inf"), float("inf")],
            },
            "simulation_frequency": 10, "policy_frequency": 10,
            "duration": 1.6, "controlled_vehicles": 1, "spawn_probability": 0.0,
            "screen_width": 800, "screen_height": 300, "scaling": 6.0,
            "collision_reward": -10, "high_speed_reward": 1, "arrived_reward": 0,
            "reward_speed_range": [6.5, 9.5], "normalize_reward": False,
            "offroad_terminal": False,
            "terminate_on_crash": False,
            "cbf_type":    "proposed",
            "a_min": -6.0, "a_max": 6.0,
            "delta_min": -1.8, "delta_max": 1.8,
            "ev_base_speed": 10.0, "sv_base_speed": 12.0,
            "back_gap_min": 8.0, "back_gap_max": 8.0,
            "moose_x": None, "moose_dx": 6, "moose_y": 2.1, "moose_lane": "upper",
            "qp_w_smooth_a": 0.0, "qp_w_smooth_delta": 0.0,
            "moose_use_slack":     False,
            "moose_slack_penalty": 500.0,
            # Whether to enforce actuator bounds [a_min,a_max] x [delta_min,delta_max]
            # in the QP.  Set to False to allow unconstrained control inputs.
            "enforce_input_bounds": True,
            "use_predictive_cbf":          True,
            "baseline_use_predictive_cbf": True,
            # proposed_cbf_mode:
            #   "nominal" -- use existing nominal CBF with joint_model_idm_style (default)
            #   "robust"  -- use Das & Burdick disturbance-observer CBF
            #                Estimates IDM mismatch online from observed SV accel,
            #                tightens CBF constraint by observer error bound.
            "proposed_cbf_mode": "nominal",
            # Robust CBF observer/bound params (used when proposed_cbf_mode="robust")
            "robust_lambda_s": 10.0,   # observer gain lambda_s
            "robust_delta_b":  0.5,   # |Delta_theta| <= delta_b  (m/s^2) — tune to realistic mismatch
            "robust_delta_L":  0.5,   # |dDelta/dt|   <= delta_L  (m/s^3)
            # Cap on the tightening term |nabla_vs H|*e_bar to prevent over-conservatism.
            # Set to None to disable.  Reasonable value: 0.5 * kappa_H_sv * |H_nom|.
            "robust_tightening_cap": 2.0,
            # Path to NN world model checkpoint (train_nn_model.py output).
            # If set and file exists, NN rollout replaces P-IDM rollout.
            "nn_model_path": None,
        })
        return config

    # ================================================================
    # Road / vehicle setup
    # ================================================================

    def _make_road(self) -> None:
        road = RegulatedRoad(network=RoadNetwork(), np_random=self.np_random,
                             record_history=True)
        w = AbstractLane.DEFAULT_WIDTH
        lane1 = StraightLane(np.array([-300,  w/2]), np.array([300,  w/2]),
                             line_types=(LineType.STRIPED, LineType.STRIPED), speed_limit=5.0)
        lane2 = StraightLane(np.array([-300, -w/2]), np.array([300, -w/2]),
                             line_types=(LineType.STRIPED, LineType.STRIPED), speed_limit=5.0)
        road.network.add_lane("S", "E", lane1)
        road.network.add_lane("S", "E", lane2)
        self.road             = road
        self.upper_lane_index = ("S", "E", 0)
        self.lower_lane_index = ("S", "E", 1)
        self.upper_center_y   = lane1.position(0.0, 0.0)[1]
        self.lower_center_y   = lane2.position(0.0, 0.0)[1]
        self.lane_width       = w

    def _make_vehicles(self) -> None:
        self.road.vehicles = []
        self.controlled_vehicles = []
        x_ego   = 20.0
        gap_min = float(self.config.get("back_gap_min", 4.0))
        gap_max = float(self.config.get("back_gap_max", 5.0))
        if gap_max < gap_min:
            gap_min, gap_max = gap_max, gap_min
        back_gap = float(self.np_random.uniform(gap_min, gap_max))

        ego = ControlledVehicle.make_on_lane(
            road=self.road, lane_index=self.upper_lane_index, longitudinal=x_ego,
            speed=float(self.config.get("ev_base_speed", 5.0)) + self.np_random.normal(0, 1.0))
        ego.vy = 0.0;  ego.delta_cmd = 0.0;  ego.a_cmd = 0.0

        other = IDMVehicle.make_on_lane(
            road=self.road, lane_index=self.lower_lane_index,
            longitudinal=x_ego - back_gap,
            speed=float(self.config.get("sv_base_speed", 5.0)) + self.np_random.normal(0.5, 0.3))
        other.randomize_behavior()
        other.enable_lane_change   = False
        other.target_lane_index    = self.lower_lane_index
        other.preferred_lane_index = self.lower_lane_index

        self.road.vehicles      += [ego, other]
        self.vehicle             = ego
        self.controlled_vehicles = [ego]
        self.subject_vehicle     = other

    def _reset(self) -> None:
        self._make_road()
        self._make_vehicles()
        self.lr = 1.5
        try:
            self.v_const = float(self.vehicle.lane.speed_limit)
        except Exception:
            self.v_const = 5.0
        self.mid_y = 0.5 * (self.upper_center_y + self.lower_center_y)

        self.cbf_r_a_sv  = float(self.config.get("cbf_r_a_sv",  4.5))
        self.cbf_r_b_sv  = float(self.config.get("cbf_r_b_sv",  2.5))
        self.cbf_r_a_obs = float(self.config.get("cbf_r_a_obs", 2.0))
        self.cbf_r_b_obs = float(self.config.get("cbf_r_b_obs", 2.0))
        self.a_s     = 1.0 / self.cbf_r_a_sv**2
        self.b_s     = 1.0 / self.cbf_r_b_sv**2
        self.a_s_obs = 1.0 / self.cbf_r_a_obs**2
        self.b_s_obs = 1.0 / self.cbf_r_b_obs**2

        self.kappa_y     = float(self.config.get("clf_kappa_y",   1.5))
        self.kappa_psi   = float(self.config.get("clf_kappa_psi", 1.5))
        self.H_a         = float(self.config.get("qp_H_a",      1.0))
        self.H_delta     = float(self.config.get("qp_H_delta",  1.0))
        self.p_y         = float(self.config.get("qp_p_y",     25.0))
        self.p_psi       = float(self.config.get("qp_p_psi",   15.0))
        self.kappa_H_sv  = float(self.config.get("kappa_H_sv",  1.2))
        self.kappa_H_obs = float(self.config.get("kappa_H_obs", 1.2))
        self.cbf_T_pred  = float(self.config.get("cbf_T_pred",  1.5))

        self.n_rollout           = int(self.config.get("n_rollout",           25))
        self.rollout_ev_mode     = str(self.config.get("rollout_ev_mode",    "zero")).lower()
        self.rollout_eval_mode   = str(self.config.get("rollout_eval_mode",  "endpoint")).lower()

        # Jacobian validity for each rollout_ev_mode:
        #
        #   "zero"    : π(z_k) = 0   — trivially smooth, Jacobian always valid.
        #   "clf"     : π(z_k) = clip(formula(z_k), δ_min, δ_max)
        #               Smooth except at the two clip boundaries.

        ego = self.vehicle
        mx = self.config.get("moose_x", None)
        self.moose_X = (float(ego.position[0]) + float(self.config.get("moose_dx", 10.0))
                        if mx is None else float(mx))
        my = self.config.get("moose_y", None)
        if my is None:
            ml = str(self.config.get("moose_lane", "upper")).lower()
            self.moose_Y = self.lower_center_y if ml == "lower" else self.upper_center_y
        else:
            self.moose_Y = float(my)

        self.a_min     = float(self.config.get("a_min",     -6.0))
        self.a_max     = float(self.config.get("a_max",      6.0))
        self.delta_min = float(self.config.get("delta_min", -2.0))
        self.delta_max = float(self.config.get("delta_max",  2.0))

        self.idm_s_min        = float(self.config.get("idm_s_min",        0.1))
        self.use_pidm         = bool(self.config.get("use_pidm",           True))

        # ---- SV actual PIDM params (from sv_idm_style preset, overrideable) ----
        sv_style = str(self.config.get("sv_idm_style", "normal")).lower()
        sv_p     = self.IDM_PRESETS.get(sv_style, self.IDM_PRESETS["normal"])
        self.sv_pidm_T_pred         = float(self.config["sv_pidm_T_pred"]
                                            if self.config.get("sv_pidm_T_pred") is not None
                                            else sv_p["pidm_T_pred"])
        self.sv_pidm_coop_threshold = float(self.config["sv_pidm_coop_threshold"]
                                            if self.config.get("sv_pidm_coop_threshold") is not None
                                            else sv_p["pidm_coop_threshold"])
        # ---- SV actual IDM acceleration params (separate from joint model) ----
        # These are used for the real-world SV update; joint model uses self.idm_*.
        self.sv_idm_a_max  = float(sv_p["a_max"])
        self.sv_idm_b      = float(sv_p["b"])
        self.sv_idm_delta_ = float(sv_p["delta"])
        self.sv_idm_s0     = float(sv_p["s0"])
        self.sv_idm_T      = float(sv_p["T"])
        self.sv_idm_v0     = float(sv_p.get("v0", 12.0))
        self.sv_idm_s_min  = float(self.config.get("sv_idm_s_min",  self.idm_s_min))
        self.sv_idm_acc_max = float(self.config.get("sv_idm_acc_max", 6.0))

        self.moose_use_slack       = bool(self.config.get("moose_use_slack",      True))
        self.moose_slack_penalty   = float(self.config.get("moose_slack_penalty", 500.0))
        self.enforce_input_bounds  = bool(self.config.get("enforce_input_bounds",  True))
        self.use_predictive_cbf          = bool(self.config.get("use_predictive_cbf",          True))
        self.baseline_use_predictive_cbf = bool(self.config.get("baseline_use_predictive_cbf", False))
        self.proposed_cbf_mode = str(self.config.get("proposed_cbf_mode", "nominal")).lower()
        self.robust_lambda_s   = float(self.config.get("robust_lambda_s", 5.0))
        self.robust_delta_b    = float(self.config.get("robust_delta_b",  1.0))
        self.robust_delta_L    = float(self.config.get("robust_delta_L",  0.5))
        _cap = self.config.get("robust_tightening_cap", 2.0)
        self.robust_tightening_cap = float(_cap) if _cap is not None else np.inf
        # Robust observer state (CF only; re-initialized at each gate activation)
        self._robust_xi_s_cf       = 0.0   # car-following observer state (separate from free-flow)
        self._robust_t_cf          = 0.0   # time since CF observer was last initialized

        # ── NN world model (optional) ──────────────────────────────────────────
        self._nn_model = None
        self._nn_norm  = None   # dict: z_mean/std, u_mean/std, zn_mean/std
        _nn_path = self.config.get("nn_model_path", None)
        if _nn_path and os.path.isfile(_nn_path):
            try:
                (self._nn_model,
                 _z_mean, _z_std, _u_mean, _u_std,
                 _zn_mean, _zn_std) = load_nn_world_model(_nn_path)
                self._nn_norm = dict(
                    z_mean=_z_mean,     z_std=_z_std,
                    u_mean=_u_mean,     u_std=_u_std,
                    zn_mean=_zn_mean,   zn_std=_zn_std,
                )
            except Exception as _nn_err:
                import warnings
                warnings.warn(f"Failed to load NN world model from '{_nn_path}': {_nn_err}")

        self._last_a_cbf             = 0.0
        self._last_delta_cbf         = 0.0
        self.last_qp_solved          = None
        self.last_h_curr             = None
        self.last_sv_constraint_active   = None
        self.last_sv_constraint_residual = None
        self.last_w_lead               = 0.0
        self.last_A_H                  = np.zeros(2)
        self.last_b_H                  = 0.0
        self.last_pred_omega           = 0.0
        self.last_pred_a_idm           = 0.0
        self.last_pred_s_gap           = 0.0
        self.last_hocbf_lhs            = 0.0
        self.last_hocbf_rhs            = 0.0
        self.last_hocbf_residual       = 0.0
        self.last_baseline_cbf_lhs     = 0.0
        self.last_baseline_cbf_rhs     = 0.0
        self.last_baseline_cbf_residual = 0.0
        self.last_pidm_ev_close         = False
        self.last_pidm_a_idm            = 0.0
        self.last_pidm_Y_e_pred         = 0.0
        # Stage 1 diagnostics
        self.last_vs_rollout_end        = 0.0
        self.last_vs_rollout_baseline   = 0.0
        self.last_rollout_T             = 0.0
        # worst_case diagnostics (also populated for endpoint, = N)
        self.last_worst_case_step       = 0
        self.last_worst_case_H          = 0.0
        # Full PCBF diagnostics
        self.last_pcbf_g_H              = np.zeros(7)  # propagated gradient g_H = dH/dz_{k*} @ J_{k*}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # Reset robust observer state each episode
        _sv = getattr(self, "subject_vehicle", None)
        vs0 = float(getattr(_sv, "speed", 0.0)) if _sv is not None else 0.0
        self._robust_xi_s_cf       = self.robust_lambda_s * vs0
        self._robust_t_cf          = 0.0
        return self.observation_type.observe(), {}

    # ================================================================
    # Basic helpers
    # ================================================================

    def _wrap_to_pi(self, a: float) -> float:
        return float((float(a) + np.pi) % (2.0 * np.pi) - np.pi)

    def _idm_accel(self, s: float, v_s: float, v_e: float) -> float:
        s  = max(float(s), self.idm_s_min)
        dv = float(v_s - v_e)
        s_star = (self.sv_idm_s0 + v_s * self.sv_idm_T
                  + v_s * dv / (2.0 * np.sqrt(self.sv_idm_a_max * self.sv_idm_b)))
        return float(np.clip(
            self.sv_idm_a_max * (1.0 - (v_s/self.sv_idm_v0)**self.sv_idm_delta_ - (s_star/s)**2),
            -self.sv_idm_acc_max, self.sv_idm_acc_max))

    def _pidm_sv_accel(self, Xe, Ye, ve, psi_e, Xs, Ys, vs, delta_e=0.0,
                       T_pred=None, coop_threshold=None, use_sv_params=True):
        """
        P-IDM: SV selects EV as leader only when EV predicted lateral
        position at T_pidm ahead is within pidm_coop_threshold of SV lane.
        Always uses sv_idm_* acceleration parameters.
        """
        t_p  = self.sv_pidm_T_pred         if T_pred         is None else float(T_pred)
        c_th = self.sv_pidm_coop_threshold if coop_threshold is None else float(coop_threshold)

        a_max   = self.sv_idm_a_max
        b       = self.sv_idm_b
        delta_  = self.sv_idm_delta_
        s0      = self.sv_idm_s0
        T_idm   = self.sv_idm_T
        v0      = self.sv_idm_v0
        s_min   = self.sv_idm_s_min
        acc_max = self.sv_idm_acc_max

        Y_e_pred = Ye + t_p * ve * float(np.sin(psi_e))
        ev_lateral_close = abs(Y_e_pred - self.lower_center_y) < c_th
        ev_ahead = Xe > Xs
        if ev_lateral_close and ev_ahead:
            s_gap  = max(Xe - Xs, s_min)
            dv     = float(vs - ve)
            s_star = (s0 + vs * T_idm
                      + vs * dv / (2.0 * np.sqrt(max(a_max * b, 1e-9))))
            return float(np.clip(
                a_max * (1.0 - (vs / max(v0, 1e-3))**delta_ - (s_star / s_gap)**2),
                -acc_max, acc_max))
        else:
            return float(np.clip(
                a_max * (1.0 - (vs / max(v0, 1e-3))**delta_),
                -acc_max, acc_max))

    def _ego_step_bicycle(self, X, Y, psi, v, a, delta, dt):
        X_new   = X   + dt * (v * np.cos(psi) - v * np.sin(psi) * delta)
        Y_new   = Y   + dt * (v * np.sin(psi) + v * np.cos(psi) * delta)
        psi_new = self._wrap_to_pi(psi + dt * (v / self.lr) * delta)
        v_new   = max(0.0, v + dt * a)
        return X_new, Y_new, psi_new, v_new

    def _ev_frame_relative(self, X_e, Y_e, psi_e, X_s, Y_s):
        dx = X_s - X_e;  dy = Y_s - Y_e
        c  = np.cos(psi_e);  s = np.sin(psi_e)
        return c*dx + s*dy, -s*dx + c*dy   # (DeltaX, DeltaY)

    # ================================================================
    # STAGE 1: Nonlinear Joint Rollout
    #
    # _step_joint: single Euler step of the joint (EV+SV) system.
    #   z = [xe, ye, psi, ve, xs, ys, vs]  (7-vector)
    #   Returns z_next (7-vector).
    #   Used both in the forward rollout and in numerical Jacobian evaluation.
    #
    # _rollout_joint: runs N steps forward, selects eval point (endpoint or
    #   worst_case), and optionally propagates the rollout Jacobian.
    #
    # _compute_rollout_jacobian: propagates J = dz_{k*}/dz_0 via central-
    #   difference step Jacobians along the stored trajectory. Returns g_H,
    #   the full propagated gradient ready for L_F H and L_G H at z_0.
    # ================================================================

    def _compute_rollout_ev_control(self, z: np.ndarray) -> np.ndarray:
        """
        Compute the EV rollout control [a_nom, delta_nom] from the current
        joint state z = [xe, ye, psi, ve, xs, ys, vs] according to
        self.rollout_ev_mode.  Used by the NN rollout path.
        """
        xe, ye, psi, ve = float(z[0]), float(z[1]), float(z[2]), float(z[3])
        if self.rollout_ev_mode == "zero":
            return np.zeros(2, dtype=float)
        elif self.rollout_ev_mode == "clf":
            y_target = self.lower_center_y
            ye_err   = ye - y_target
            delta_nom = float(np.clip(
                -(self.kappa_y * ye_err + self.kappa_psi * psi) / max(ve, 0.1),
                self.delta_min, self.delta_max))
            return np.array([0.0, delta_nom], dtype=float)
        else:
            return np.zeros(2, dtype=float)

    def _nn_step_joint(self, z_abs: np.ndarray, u: np.ndarray) -> np.ndarray:
        """
        Single joint step using the trained NN world model.

        EV kinematics are computed with the exact bicycle model (NN is NOT used
        for EV).  The NN predicts the next relative state z_rel_next from which
        the SV absolute position/speed are reconstructed.

        Parameters
        ----------
        z_abs : np.ndarray(7,)  [xe, ye, psi, ve, xs, ys, vs]
        u     : np.ndarray(2,)  [a_e, delta_e]  — EV control for this step

        Returns
        -------
        z_abs_next : np.ndarray(7,)
        """
        import torch
        xe, ye, psi, ve, xs, ys, vs = (float(z_abs[i]) for i in range(7))
        dt = 1.0 / float(self.config["simulation_frequency"])
        assert self._nn_model is not None, "_nn_step_joint called with no NN model"
        assert self._nn_norm is not None, "_nn_step_joint called with no NN norm stats"
        nn  = self._nn_norm

        # 1. Relative state z_rel = [DeltaX_body, DeltaY_body, psi, ve, vs]
        dX_body, dY_body = self._ev_frame_relative(xe, ye, psi, xs, ys)
        z_rel = np.array([dX_body, dY_body, psi, ve, vs], dtype=np.float32)

        # 2. Normalise
        u_f32 = np.array(u, dtype=np.float32)
        z_rel_n = (z_rel - nn["z_mean"]) / nn["z_std"]
        u_n     = (u_f32  - nn["u_mean"]) / nn["u_std"]
        xu_n    = np.concatenate([z_rel_n, u_n]).reshape(1, -1)   # (1, 7)

        # 3. NN forward pass
        with torch.no_grad():
            xu_t = torch.from_numpy(xu_n.astype(np.float32))
            y_n  = self._nn_model(xu_t).squeeze(0).cpu().numpy()  # (5,)

        # 4. Denormalise to get z_rel_next = [DX_n, DY_n, psi_n_nn, ve_n_nn, vs_n]
        z_rel_next = (y_n * nn["zn_std"] + nn["zn_mean"]).astype(float)
        dX_n   = float(z_rel_next[0])
        dY_n   = float(z_rel_next[1])
        vs_n   = max(0.0, float(z_rel_next[4]))

        # 5. EV next state: EXACT bicycle model (NN must not overwrite EV state)
        xe_n, ye_n, psi_n, ve_n = self._ego_step_bicycle(
            xe, ye, psi, ve, float(u[0]), float(u[1]), dt)

        # 6. Reconstruct SV absolute position from body-frame offsets at next EV state
        c_n = np.cos(psi_n);  s_n = np.sin(psi_n)
        xs_n = xe_n + c_n * dX_n - s_n * dY_n
        ys_n = ye_n + s_n * dX_n + c_n * dY_n

        return np.array([xe_n, ye_n, psi_n, ve_n, xs_n, ys_n, vs_n], dtype=float)

    def _compute_rollout_jacobian(self,
                                  trajectory: list,
                                  eval_k: int,
                                  eps: float = 1e-5) -> np.ndarray:
        """
        Propagate the rollout Jacobian  J_{k*} = dz_{k*}/dz_0  forward
        through steps 0 -> eval_k using central-difference step Jacobians.

        At each step k, compute A_k = df_k/dz_{k-1} numerically:
            A_k[:, i] = (_step_joint(z + eps*e_i) - _step_joint(z - eps*e_i)) / (2*eps)

        Then accumulate: J_k = A_k @ J_{k-1},  J_0 = I_7.

        Finally compute and return:
            g_H = (dH/dz_{k*}) @ J_{k*}     [shape: (7,)]

        where dH/dz is the analytical gradient of H = a_s*dX^2 + b_s*dY^2 - 1
        evaluated at z_{k*}.

        g_H is the correct propagated gradient: the sensitivity of H(z_{k*})
        to a perturbation of the INITIAL state z_0. It is used at z_0 to form:
            L_F H = g_H @ F(z_0)
            L_G H = g_H @ G(z_0)
        preserving linearity of the QP in u.
        """
        nz = 7
        J  = np.eye(nz, dtype=float)   # J_0 = I

        for k in range(eval_k):
            z_k = trajectory[k]        # pre-step state at iteration k
            A_k = np.empty((nz, nz), dtype=float)
            # Open-loop Jacobian: fix control at unperturbed trajectory state
            u_k = self._compute_rollout_ev_control(z_k)
            for i in range(nz):
                z_p = z_k.copy(); z_p[i] += eps
                z_m = z_k.copy(); z_m[i] -= eps
                A_k[:, i] = (self._nn_step_joint(z_p, u_k)
                             - self._nn_step_joint(z_m, u_k)) / (2.0 * eps)
            J = A_k @ J   # J_k = A_k @ J_{k-1}

        # Analytical gradient dH/dz at z_{k*}
        z_e  = trajectory[eval_k]
        xe_e, ye_e, psi_e, ve_e, xs_e, ys_e, vs_e = z_e
        c    = np.cos(psi_e);  s = np.sin(psi_e)
        dx_a = xs_e - xe_e;    dy_a = ys_e - ye_e   # absolute difference
        dX   = c * dx_a + s * dy_a                   # body-frame longitudinal gap
        dY   = -s * dx_a + c * dy_a                  # body-frame lateral gap

        dH_dxe  =  2*self.a_s*dX*(-c)           + 2*self.b_s*dY*(s)
        dH_dye  =  2*self.a_s*dX*(-s)           + 2*self.b_s*dY*(-c)
        dH_dpsi = (2*self.a_s*dX*(-s*dx_a + c*dy_a)
                   + 2*self.b_s*dY*(-c*dx_a - s*dy_a))
        dH_dve  = 0.0
        dH_dxs  =  2*self.a_s*dX*(c)            + 2*self.b_s*dY*(-s)
        dH_dys  =  2*self.a_s*dX*(s)            + 2*self.b_s*dY*(c)
        dH_dvs  = 0.0

        grad_H = np.array([dH_dxe, dH_dye, dH_dpsi, dH_dve,
                            dH_dxs, dH_dys, dH_dvs], dtype=float)

        # g_H = grad_H @ J  maps z_0 perturbations to H perturbations
        return grad_H @ J   # shape: (7,)


    #
    #   "endpoint"   — always use the terminal state (step N).
    #                  T_eval = N * dt.
    #
    #   "worst_case" — scan H at every step; return the state at step k*
    #                  where H_k is minimum (most dangerous moment).
    #                  T_eval = k* * dt  (<= N * dt).
    #                  Approximates M* from Breeden & Panagou 2022.
    #
    # In both modes the full N-step rollout always runs — worst_case adds
    # only a per-step H evaluation and argmin, negligible overhead.
    #
    # Returns the same tuple as before so step() is minimally changed:
    #   (xe_eval, ye_eval, psi_eval, ve_eval,
    #    xs_eval, ys_eval, vs_eval, T_eval)
    # where *_eval refers to the selected evaluation state.
    # Self attributes last_worst_case_step and last_worst_case_H are set.
    # ================================================================

    # ================================================================
    # Runs N steps via _step_joint, selects eval point, optionally
    # propagates the rollout Jacobian for full PCBF.
    # ================================================================

    def _rollout_joint(self, Xe, Ye, psi_e, ve, Xs, Ys, vs):
        """
        Forward rollout of the joint EV+SV system via NN world model.

        Runs N steps, selects the worst-case or endpoint evaluation point,
        propagates the rollout Jacobian for full PCBF.

        Returns
        -------
        xe_e, ye_e, psi_e_, ve_e, xs_e, ys_e, vs_e : eval-point state scalars
        T_eval  : time to eval point (s)
        g_H     : np.ndarray(7) — propagated gradient (dH/dz_{k*}) @ J_{k*}
        """
        dt = 1.0 / self.config["simulation_frequency"]
        N  = self.n_rollout
        z0 = np.array([float(Xe), float(Ye), float(psi_e), float(ve),
                       float(Xs), float(Ys), float(vs)], dtype=float)

        # ---- NN rollout ----
        def _run_traj():
            traj = [z0.copy()]
            z = z0.copy()
            for _ in range(N):
                u_ev = self._compute_rollout_ev_control(z)
                z = self._nn_step_joint(z, u_ev)
                traj.append(z.copy())
            return traj

        trajectories = [_run_traj()]

        # ---- Select worst-case evaluation point ----
        if self.rollout_eval_mode == "worst_case":
            # k=0 is the current state; it is handled by the separate sv0 one-step
            # guard (sv0_H, sv0_L_F, sv0_L_G) which enforces H >= 0 at z_0.
            # The predictive scan starts at k=1 to avoid redundancy with that guard.
            best_H    = np.inf;  best_k = 1
            for k in range(1, len(trajectories[0])):
                zk = trajectories[0][k]
                xe_k, ye_k, psi_k, _, xs_k, ys_k, _ = zk
                dXk, dYk = self._ev_frame_relative(xe_k, ye_k, psi_k, xs_k, ys_k)
                Hk = self.a_s * dXk**2 + self.b_s * dYk**2 - 1.0
                if Hk < best_H:
                    best_H = Hk;  best_k = k
            eval_k    = best_k
            trajectory = trajectories[0]
            self.last_worst_case_step = best_k
            self.last_worst_case_H    = best_H
        else:   # "endpoint"
            trajectory = trajectories[0]
            eval_k = N
            z_e    = trajectory[N]
            dXe, dYe = self._ev_frame_relative(z_e[0], z_e[1], z_e[2], z_e[4], z_e[5])
            self.last_worst_case_step = N
            self.last_worst_case_H    = self.a_s * dXe**2 + self.b_s * dYe**2 - 1.0

        z_eval = trajectory[eval_k]
        T_eval = eval_k * dt
        xe_e, ye_e, psi_e_, ve_e, xs_e, ys_e, vs_e = z_eval

        g_H = self._compute_rollout_jacobian(trajectory, eval_k)
        self.last_pcbf_g_H = g_H

        return xe_e, ye_e, psi_e_, ve_e, xs_e, ys_e, vs_e, T_eval, g_H

    # ================================================================
    # Full PCBF Lie derivatives (Option 3)
    #
    # Given g_H = (dH/dz_{k*}) @ J_{k*}  [propagated gradient, shape (7,)]
    # and current state z_0, compute:
    #
    #   L_F H = g_H @ F(z_0)
    #   L_G H = g_H @ G(z_0)    [shape: (2,)]
    #
    # This is the correct d/dt H(z_{k*}(z_0(t))) Lie derivative.
    # QP stays linear because g_H is a precomputed constant and only
    # G(z_0) (a function of the known current state) multiplies u.
    #
    # Continuous-time joint dynamics at z_0:
    #   ẋe = ve*cos(psi) + delta*(-ve*sin(psi))   [G[0,1] = -ve*sin(psi)]
    #   ẏe = ve*sin(psi) + delta*(ve*cos(psi))    [G[1,1] =  ve*cos(psi)]
    #   ψ̇  = delta*(ve/lr)                        [G[2,1] =  ve/lr     ]
    #   v̇e = a_e                                  [G[3,0] =  1         ]
    #   ẋs = vs
    #   ẏs = 0
    #   v̇s = omega * a_idm(z_0)
    # ================================================================

    def _pcbf_lie_derivatives(self, g_H: np.ndarray,
                               Xe, Ye, psi_e, ve, Xs, Ys, vs,
                               omega: float) -> tuple:
        """
        Correct L_F H and L_G H from propagated gradient g_H at current z_0.

        Parameters
        ----------
        g_H   : shape (7,), propagated gradient (dH/dz_{k*}) @ J_{k*}
        omega : 1.0 (proposed) or 0.0 (baseline)

        Returns
        -------
        L_F_H : float
        L_G_H : np.ndarray(2) — [coeff for a_e, coeff for delta_e]
        """
        c  = np.cos(psi_e);  s = np.sin(psi_e)

        dt = 1.0 / float(self.config["simulation_frequency"])
        z_abs_curr = np.array([Xe, Ye, psi_e, ve, Xs, Ys, vs], dtype=float)

        # ── F_theta(z_0) = (f_theta(z, 0) − z_abs) / dt ────────────────────
        # _nn_step_joint enforces exact bicycle for EV rows and NN for SV rows,
        # so the full 7-vector is consistent with the CT embedding definition.
        # u=0 is the correct linearisation point throughout the CT embedding.
        # When omega=0 (baseline, no NN), use pure bicycle + constant-velocity SV.
        if float(omega) != 0.0:
            _z_next_F = self._nn_step_joint(z_abs_curr, np.zeros(2))
            F_theta = (_z_next_F - z_abs_curr) / dt
        else:
            # Baseline: no NN interaction; pure bicycle kinematics for EV,
            # constant-velocity straight-line for SV (vs_dot = 0).
            F_theta = np.array([ve*c, ve*s, 0.0, 0.0, vs, 0.0, 0.0], dtype=float)

        # ── G_theta(z_0): full NN Jacobian w.r.t. u in absolute coordinates ──
        # Finite-difference: perturb each control dimension independently.
        # eps_u is in raw (unnormalised) control space.
        # This includes SV rows [4,5,6] which are zero in the physics-only G.
        # When omega=0 (baseline, no NN loaded), fall back to physics-only G.
        eps_u = 1e-4
        G_theta_abs = np.zeros((7, 2), dtype=float)
        if float(omega) != 0.0:
            for j in range(2):
                u_plus  = np.zeros(2, dtype=float); u_plus[j]  =  eps_u
                u_minus = np.zeros(2, dtype=float); u_minus[j] = -eps_u
                z_plus  = self._nn_step_joint(z_abs_curr, u_plus)
                z_minus = self._nn_step_joint(z_abs_curr, u_minus)
                G_theta_abs[:, j] = (z_plus - z_minus) / (2.0 * eps_u * dt)
        else:
            # Physics-only bicycle kinematics (SV rows remain zero for baseline)
            G_theta_abs[0, 1] = -ve * s    # ẋe / delta_e
            G_theta_abs[1, 1] =  ve * c    # ẏe / delta_e
            G_theta_abs[2, 1] =  ve / self.lr   # ψ̇  / delta_e
            G_theta_abs[3, 0] =  1.0       # v̇e / a_e

        # Lie derivatives using NN-based F and G
        L_F_H = float(g_H @ F_theta)
        L_G_H = g_H @ G_theta_abs   # shape (2,): now includes SV reaction to u
        return L_F_H, L_G_H


    # ================================================================
    # *** CORE: CT-CBF for SV ***
    # ================================================================

    # ================================================================
    # Robust CBF: Das & Burdick disturbance-observer correction
    # ================================================================
    def _robust_cbf_correction(self,
                                vs: float,
                                dX_T: float, dY_T: float,
                                psi_T: float, vs_T: float,
                                T_actual: float,
                                a_idm_nom: float,
                                omega_pidm: float,
                                g_H: np.ndarray,
                                gate_free: bool = False) -> tuple:
        """
        Compute the uncertainty-compensated Lie derivative correction and the
        tightening margin for the robust predictive CBF constraint.

        Implements Algorithm 1 (Section 6) of the paper:
          - Step 1: update observer xi_s  =>  Delta_hat
          - Step 2: evaluate error bound  e_bar(t)
          - Step 5: compute sigma and compensated L_F correction

        gate_free : bool
            When True (NN active), the observer runs unconditionally at every
            step with no gate/reset logic.  a_idm_nom must be the NN-predicted
            SV acceleration (F_vs_nom) passed from step().

        Returns
        -------
        delta_LF : float
            Compensation to add to L_F H_pred:  sigma * Delta_hat
        tightening : float
            Margin to add to RHS:                |sigma| * e_bar
        """
        lam  = self.robust_lambda_s
        db   = self.robust_delta_b
        dL   = self.robust_delta_L
        dt   = 1.0 / float(self.config.get("simulation_frequency", 10))

        Delta_hat = 0.0   # initialised here; overwritten in active branches below

        if gate_free:
            # ── NN mode: observer runs unconditionally, no gate / reset logic ──
            Delta_hat = lam * vs - self._robust_xi_s_cf
            F_vs_nom  = a_idm_nom   # NN-predicted SV accel passed from step()
            self._robust_xi_s_cf += dt * lam * (F_vs_nom + Delta_hat)
            self._robust_t_cf    += dt
        else:
            raise RuntimeError("_robust_cbf_correction: gate_free=False path is no longer supported")

        # ── Error bound e_bar(t) — uses CF observer time, not global time ──
        ss    = dL / max(lam, 1e-9)
        e_bar = (db - ss) * np.exp(-lam * self._robust_t_cf) + ss
        e_bar = max(e_bar, 0.0)

        # ── Sigma: v_s sensitivity of H at eval point ──
        sigma = float(g_H[6])

        delta_LF   =  sigma * Delta_hat
        tightening = abs(sigma) * e_bar
        tightening = min(tightening, self.robust_tightening_cap)

        return delta_LF, tightening

    def _ct_cbf_sv(self, dX, dY, v_e, v_s, psi_e, omega, Y_e,
                   T_override=None, pred_override=None, pcbf_g_H=None):
        """
        Returns (H_pred, 0.0, zeros(2)) — the predicted-position barrier only.

        Lie derivatives are always computed via _pcbf_lie_derivatives() at the
        call site, so L_F_H and L_G_H are not computed here.

        T_override: forces T (used for T=0 guard CBF).
        omega: 1.0 (proposed, P-IDM), 0.0 (baseline).
        """
        lr = self.lr

        if pred_override is not None:
            dX_pred  = float(pred_override['dX_T'])
            dY_pred  = float(pred_override['dY_T'])
        else:
            c  = np.cos(psi_e);  s = np.sin(psi_e)
            if T_override is not None:
                T = float(T_override)
            else:
                T = self.cbf_T_pred if float(omega) > 0.0 else 0.0
            dX_pred = dX + T * (v_s * c - v_e)
            dY_pred = dY + T * (-v_s * s)

        H_pred = self.a_s * dX_pred**2 + self.b_s * dY_pred**2 - 1.0
        # Always return h_only style: Lie derivatives are always computed via
        # _pcbf_lie_derivatives(g_H, ...) at the call site, never from here.
        return float(H_pred), 0.0, np.zeros(2, dtype=float)

    # ================================================================
    # CT-CBF for static moose
    # ================================================================

    def _ct_cbf_obs(self, X_e, Y_e, psi_e, v_e):
        dx    = X_e - self.moose_X;  dy = Y_e - self.moose_Y
        H_val = self.a_s_obs * dx**2 + self.b_s_obs * dy**2 - 1.0
        dH_dX = 2.0 * self.a_s_obs * dx
        dH_dY = 2.0 * self.b_s_obs * dy
        c = np.cos(psi_e);  s = np.sin(psi_e)
        L_F_H = dH_dX * v_e * c + dH_dY * v_e * s
        L_G_H = np.array([0.0, dH_dX*(-v_e*s) + dH_dY*(v_e*c)], dtype=float)
        return float(H_val), float(L_F_H), L_G_H

    # ================================================================
    # CLF helpers
    # ================================================================

    def _clf_terms(self, Y_e, psi_e, v_e, Y_target):
        ye      = Y_e - Y_target
        L_fVy   = 2.0 * ye * v_e * np.sin(psi_e)
        L_gVy   = 2.0 * ye * v_e * np.cos(psi_e)
        alpha_y = self.kappa_y * ye**2
        L_fVpsi   = 0.0
        L_gVpsi   = 2.0 * psi_e * (v_e / self.lr)
        alpha_psi = self.kappa_psi * psi_e**2
        return L_fVy, L_gVy, alpha_y, L_fVpsi, L_gVpsi, alpha_psi

    # ================================================================
    # QP
    # ================================================================

    def _solve_full_qp(self,
                       L_fVy, L_gVy, alpha_y,
                       L_fVpsi, L_gVpsi, alpha_psi,
                       sv_H, sv_L_F, sv_L_G,
                       obs_H, obs_L_F, obs_L_G,
                       a_prev, delta_prev,
                       sv0_H=None, sv0_L_F=None, sv0_L_G=None,
                       sv_robust_tightening=0.0,
                       sv0_robust_tightening=0.0):    # eq. 15 guard tightening
        w_sa = float(self.config.get("qp_w_smooth_a",     0.0))
        w_sd = float(self.config.get("qp_w_smooth_delta", 0.0))
        use_slack   = self.moose_use_slack
        p_slack_obs = self.moose_slack_penalty

        if use_slack:
            def obj(zv):
                a, d, dy, dp, s_obs = zv
                return (self.H_a * a**2       + w_sa*(a - a_prev)**2
                        + self.H_delta * d**2  + w_sd*(d - delta_prev)**2
                        + self.p_y * dy**2     + self.p_psi * dp**2
                        + p_slack_obs * s_obs**2)
        else:
            def obj(zv):
                a, d, dy, dp = zv
                return (self.H_a * a**2       + w_sa*(a - a_prev)**2
                        + self.H_delta * d**2  + w_sd*(d - delta_prev)**2
                        + self.p_y * dy**2     + self.p_psi * dp**2)

        rhs_sv  = -self.kappa_H_sv  * float(sv_H)  - float(sv_L_F) + float(sv_robust_tightening)
        rhs_obs = -self.kappa_H_obs * float(obs_H) - float(obs_L_F)
        sv_g0,  sv_g1  = float(sv_L_G[0]),  float(sv_L_G[1])
        obs_g0, obs_g1 = float(obs_L_G[0]), float(obs_L_G[1])
        has_sv0 = sv0_H is not None
        if has_sv0:
            # eq. 15: rhs includes + tau_0 tightening (sv0_robust_tightening)
            rhs_sv0 = (-self.kappa_H_sv * float(sv0_H)
                       - float(sv0_L_F)
                       + float(sv0_robust_tightening))
            sv0_g0, sv0_g1 = float(sv0_L_G[0]), float(sv0_L_G[1])

        a_lo = self.a_min     if self.enforce_input_bounds else -np.inf
        a_hi = self.a_max     if self.enforce_input_bounds else  np.inf
        d_lo = self.delta_min if self.enforce_input_bounds else -np.inf
        d_hi = self.delta_max if self.enforce_input_bounds else  np.inf

        if use_slack:
            constraints = [
                {"type": "ineq",
                 "fun": lambda zv: -L_fVy   - L_gVy  *zv[1] - alpha_y   + zv[2]},
                {"type": "ineq",
                 "fun": lambda zv: -L_fVpsi - L_gVpsi*zv[1] - alpha_psi + zv[3]},
                {"type": "ineq", "fun": lambda zv: zv[2]},
                {"type": "ineq", "fun": lambda zv: zv[3]},
                {"type": "ineq",
                 "fun": lambda zv: sv_g0*zv[0] + sv_g1*zv[1] - rhs_sv},
                {"type": "ineq",
                 "fun": lambda zv: obs_g0*zv[0] + obs_g1*zv[1] + zv[4] - rhs_obs},
                {"type": "ineq", "fun": lambda zv: zv[4]},
            ]
            if has_sv0:
                constraints.append(
                    {"type": "ineq",
                     "fun": lambda zv: sv0_g0*zv[0] + sv0_g1*zv[1] - rhs_sv0})
            bounds = [(a_lo, a_hi), (d_lo, d_hi),
                      (-np.inf, np.inf), (-np.inf, np.inf), (0.0, np.inf)]
            x0 = np.array([a_prev, delta_prev, 0.0, 0.0, 0.0], dtype=float)
        else:
            constraints = [
                {"type": "ineq",
                 "fun": lambda zv: -L_fVy   - L_gVy  *zv[1] - alpha_y   + zv[2]},
                {"type": "ineq",
                 "fun": lambda zv: -L_fVpsi - L_gVpsi*zv[1] - alpha_psi + zv[3]},
                {"type": "ineq", "fun": lambda zv: zv[2]},
                {"type": "ineq", "fun": lambda zv: zv[3]},
                {"type": "ineq",
                 "fun": lambda zv: sv_g0*zv[0] + sv_g1*zv[1] - rhs_sv},
                {"type": "ineq",
                 "fun": lambda zv: obs_g0*zv[0] + obs_g1*zv[1] - rhs_obs},
            ]
            if has_sv0:
                constraints.append(
                    {"type": "ineq",
                     "fun": lambda zv: sv0_g0*zv[0] + sv0_g1*zv[1] - rhs_sv0})
            bounds = [(a_lo, a_hi), (d_lo, d_hi),
                      (-np.inf, np.inf), (-np.inf, np.inf)]
            x0 = np.array([a_prev, delta_prev, 0.0, 0.0], dtype=float)
        try:
            res = minimize(obj, x0, method="SLSQP", bounds=bounds,
                           constraints=constraints,
                           options={"maxiter": 200, "ftol": 1e-6})
            if res.success:
                return res.x, True
        except Exception:
            pass
        return None, False

    # ================================================================
    # Main step
    # ================================================================

    def step(self, action):
        cbf_type = str(self.config.get("cbf_type", "proposed"))
        ego      = self.vehicle
        sv       = getattr(self, "subject_vehicle", None)

        terminate_on_crash = self.config.get("terminate_on_crash", True)
        if ego is None or sv is None or (terminate_on_crash and ego.crashed):
            obs = self.observation_type.observe()
            return obs, 0.0, self._is_terminated(), self._is_truncated(), {}

        Xe    = float(ego.position[0]);  Ye    = float(ego.position[1])
        psi_e = float(getattr(ego, "heading", 0.0))
        ve    = float(getattr(ego, "speed",   self.v_const))
        Xs    = float(sv.position[0]);   Ys    = float(sv.position[1])
        vs    = float(getattr(sv, "speed",   0.0))

        y_target   = self.lower_center_y
        dt         = 1.0 / self.config["simulation_frequency"]
        a_prev     = float(getattr(self, "_last_a_cbf",    0.0))
        delta_prev = float(getattr(self, "_last_delta_cbf", 0.0))

        dx_sv    = Xe - Xs;  dy_sv = Ye - Ys
        h_sv_now = self.a_s * dx_sv**2 + self.b_s * dy_sv**2 - 1.0
        self.last_h_curr = float(h_sv_now)

        DX_b, DY_b = self._ev_frame_relative(Xe, Ye, psi_e, Xs, Ys)

        L_fVy, L_gVy, alpha_y, L_fVpsi, L_gVpsi, alpha_psi = \
            self._clf_terms(Ye, psi_e, ve, y_target)

        omega = (1.0 if cbf_type == "proposed" else 0.0)

        # ================================================================
        # Precompute nonlinear rollout BEFORE QP solve.
        # Eval point selected by rollout_eval_mode ("endpoint" or "worst_case").
        # pred_override is precomputed constants — QP stays linear in u.
        # ================================================================

        sv_robust_tightening   = 0.0   # overridden in robust proposed branch
        _sv0_robust_tightening  = 0.0   # overridden in robust proposed branch
        pred_override_main     = None
        rollout_vs_end         = vs
        rollout_g_H            = None   # proposed: g_H from NN rollout

        if cbf_type == "proposed" and self.use_predictive_cbf:
            (Xe_T, Ye_T, psi_T, ve_T,
             Xs_T, Ys_T, vs_T, T_act, g_H) = self._rollout_joint(
                Xe, Ye, psi_e, ve, Xs, Ys, vs)

            dX_T, dY_T = self._ev_frame_relative(Xe_T, Ye_T, psi_T, Xs_T, Ys_T)
            pred_override_main = {
                'dX_T': dX_T, 'dY_T': dY_T,
                'psi_T': psi_T, 've_T': ve_T, 'vs_T': vs_T,
                'Xe_T': Xe_T,  'Xs_T': Xs_T,  'Ye_T': Ye_T,
                'T_actual': T_act,
            }
            rollout_vs_end = vs_T
            rollout_g_H    = g_H

        self.last_vs_rollout_end      = rollout_vs_end
        self.last_vs_rollout_baseline = vs
        self.last_rollout_T           = (pred_override_main['T_actual']
                                         if pred_override_main is not None else 0.0)

        # ================================================================
        # Analytic guard at k=0: g_H_curr = dH/dz_0  (J_0 = I)
        # Used for one-step guards in both proposed and baseline paths.
        # ================================================================
        _c0, _s0 = np.cos(psi_e), np.sin(psi_e)
        _dx_a0, _dy_a0 = Xs - Xe, Ys - Ye
        g_H_curr = np.array([
            2*self.a_s*DX_b*(-_c0) + 2*self.b_s*DY_b*(_s0),
            2*self.a_s*DX_b*(-_s0) + 2*self.b_s*DY_b*(-_c0),
            2*self.a_s*DX_b*(-_s0*_dx_a0 + _c0*_dy_a0) + 2*self.b_s*DY_b*(-_c0*_dx_a0 - _s0*_dy_a0),
            0.0,
            2*self.a_s*DX_b*(_c0) + 2*self.b_s*DY_b*(-_s0),
            2*self.a_s*DX_b*(_s0) + 2*self.b_s*DY_b*(_c0),
            0.0], dtype=float)

        # ================================================================
        # Build CBF constraints
        # ================================================================

        if cbf_type == "proposed" and not self.use_predictive_cbf:
            sv_H, sv_L_F, sv_L_G    = self._ct_cbf_sv(
                DX_b, DY_b, ve, vs, psi_e, 1.0, Ye, T_override=0.0)
            sv0_H, sv0_L_F, sv0_L_G = None, None, None

        elif cbf_type == "proposed":
            # Main: rollout-evaluated (endpoint or worst_case), NN SV
            sv_H, sv_L_F, sv_L_G    = self._ct_cbf_sv(
                DX_b, DY_b, ve, vs, psi_e, 1.0, Ye,
                pred_override=pred_override_main)
            # FULL PCBF (Option 3): correct Lie derivatives via rollout Jacobian
            if rollout_g_H is not None:
                sv_L_F, sv_L_G = self._pcbf_lie_derivatives(
                    rollout_g_H, Xe, Ye, psi_e, ve, Xs, Ys, vs, omega=1.0)
            # Guard: analytic k=0 barrier with NN Lie derivatives.
            # sv0_H uses body-frame (DX_b, DY_b) — same as g_H_curr.
            sv0_H = float(self.a_s * DX_b**2 + self.b_s * DY_b**2 - 1.0)
            sv0_L_F, sv0_L_G = self._pcbf_lie_derivatives(
                g_H_curr, Xe, Ye, psi_e, ve, Xs, Ys, vs, omega=1.0)
            # ----------------------------------------------------------------
            # Robust CBF (proposed_cbf_mode="robust"):
            #   Apply Das & Burdick observer correction to L_F H and tighten.
            # ----------------------------------------------------------------
            sv_robust_tightening = 0.0
            if self.proposed_cbf_mode == "robust" and pred_override_main is not None:
                _pr = pred_override_main
                # [F_theta(z)]_{v_s}: NN-predicted SV acceleration at u=0.
                # u=0 is the CT linearisation point for F_theta throughout the
                # embedding: F_theta(z) = (f_theta(z_rel, 0) - z_rel) / T_s.
                # Using u=0 here is consistent with the Lemma 1 error bound.
                _z_abs_curr  = np.array([Xe, Ye, psi_e, ve, Xs, Ys, vs], dtype=float)
                _dt_obs      = 1.0 / float(self.config["simulation_frequency"])
                _z_nn_next   = self._nn_step_joint(_z_abs_curr, np.zeros(2))
                _a_nom       = (_z_nn_next[6] - vs) / _dt_obs
                delta_LF, sv_robust_tightening = self._robust_cbf_correction(
                    vs           = vs,
                    dX_T         = float(_pr["dX_T"]),
                    dY_T         = float(_pr["dY_T"]),
                    psi_T        = float(_pr["psi_T"]),
                    vs_T         = float(_pr["vs_T"]),
                    T_actual     = float(_pr["T_actual"]),
                    a_idm_nom    = _a_nom,
                    omega_pidm   = 0.0,
                    g_H          = rollout_g_H,
                    gate_free    = True,
                )
                sv_L_F = float(sv_L_F) + delta_LF   # compensate nominal LF

                # ── Robust guard (eq. 15): tighten sv0 one-step guard ────────
                # sigma_0 = g_H_curr[6]: v_s sensitivity of H^curr at k=0 (J_0=I).
                # Delta_hat and e_bar are read from the observer state AFTER
                # _robust_cbf_correction has already stepped xi_s_cf and t_cf
                # for this time step — consistent with delta_LF above.
                _lam     = self.robust_lambda_s
                _db      = self.robust_delta_b
                _dL      = self.robust_delta_L
                # Post-update Delta_hat
                _Delta_hat_0 = _lam * vs - self._robust_xi_s_cf
                # Post-update error bound
                _ss      = _dL / max(_lam, 1e-9)
                _e_bar_0 = (_db - _ss) * np.exp(-_lam * self._robust_t_cf) + _ss
                _e_bar_0 = max(_e_bar_0, 0.0)
                # sigma_0 from current-state gradient (g_H_curr, not rollout_g_H)
                _sigma_0 = float(g_H_curr[6])
                # Tightening margin capped at robust_tightening_cap
                _tau_0   = abs(_sigma_0) * _e_bar_0
                _tau_0   = min(_tau_0, self.robust_tightening_cap)
                # Apply compensation and tightening to guard
                sv0_L_F  = float(sv0_L_F) + _sigma_0 * _Delta_hat_0
                _sv0_robust_tightening = float(_tau_0)

        elif cbf_type == "baseline" and self.baseline_use_predictive_cbf:
            # Linear extrapolation (no rollout), omega=0: no IDM credit.
            sv_H, sv_L_F, sv_L_G    = self._ct_cbf_sv(
                DX_b, DY_b, ve, vs, psi_e, 0.0, Ye,
                pred_override=None)
            sv_L_F, sv_L_G = self._pcbf_lie_derivatives(
                g_H_curr, Xe, Ye, psi_e, ve, Xs, Ys, vs, omega=0.0)
            # Guard: analytic k=0 barrier.
            # sv0_H uses body-frame (DX_b, DY_b) — same as g_H_curr.
            sv0_H = float(self.a_s * DX_b**2 + self.b_s * DY_b**2 - 1.0)
            sv0_L_F, sv0_L_G = self._pcbf_lie_derivatives(
                g_H_curr, Xe, Ye, psi_e, ve, Xs, Ys, vs, omega=0.0)
        else:
            sv_H, sv_L_F, sv_L_G    = self._ct_cbf_sv(
                DX_b, DY_b, ve, vs, psi_e, 0.0, Ye)
            sv0_H, sv0_L_F, sv0_L_G = None, None, None

        obs_H, obs_L_F, obs_L_G = self._ct_cbf_obs(Xe, Ye, psi_e, ve)

        z_sol, solved = self._solve_full_qp(
            L_fVy, L_gVy, alpha_y,
            L_fVpsi, L_gVpsi, alpha_psi,
            sv_H, sv_L_F, sv_L_G,
            obs_H, obs_L_F, obs_L_G,
            a_prev, delta_prev,
            sv0_H=sv0_H, sv0_L_F=sv0_L_F, sv0_L_G=sv0_L_G,
            sv_robust_tightening=sv_robust_tightening,
            sv0_robust_tightening=_sv0_robust_tightening,
        )
        self.last_qp_solved = bool(solved)

        if z_sol is None:
            a_cbf, delta_cbf = 0.0, 0.0
        else:
            a_cbf, delta_cbf = float(z_sol[0]), float(z_sol[1])
            self._last_a_cbf, self._last_delta_cbf = a_cbf, delta_cbf

        sv_lhs      = float(sv_L_G[0]*a_cbf + sv_L_G[1]*delta_cbf + sv_L_F)
        sv_rhs      = float(-self.kappa_H_sv * sv_H)
        sv_residual = sv_lhs - sv_rhs
        self.last_sv_constraint_residual = sv_residual
        self.last_sv_constraint_active   = bool(abs(sv_residual) < 1e-3)

        omega_now = (1.0 if cbf_type == "proposed" else 0.0)

        _c   = np.cos(psi_e);  _s = np.sin(psi_e)
        _u1  = _c*DX_b - _s*DY_b
        _sgap = max(-float(_u1), self.idm_s_min)
        _aidm = self._idm_accel(_sgap, vs, ve)
        _Y_e_pred   = Ye + self.sv_pidm_T_pred * ve * float(np.sin(psi_e))
        _pidm_close = abs(_Y_e_pred - self.lower_center_y) < self.sv_pidm_coop_threshold
        _pidm_aidm  = (self._idm_accel(max(Xe-Xs, self.idm_s_min), vs, ve)
                       if (_pidm_close and Xe > Xs) else
                       float(np.clip(self.sv_idm_a_max*(1-(vs/max(self.sv_idm_v0,1e-3))**self.sv_idm_delta_),
                                     -self.sv_idm_acc_max, self.sv_idm_acc_max)))

        self.last_h_curr                = float(h_sv_now)
        self.last_w_lead                = omega_now
        self.last_A_H                   = sv_L_G
        self.last_b_H                   = float(-sv_L_F - self.kappa_H_sv*sv_H)
        self.last_pred_omega            = omega_now
        self.last_pred_a_idm            = float(_aidm)
        self.last_pidm_ev_close         = bool(_pidm_close)
        self.last_pidm_a_idm            = float(_pidm_aidm)
        self.last_pidm_Y_e_pred         = float(_Y_e_pred)
        self.last_pred_s_gap            = float(_sgap)
        self.last_hocbf_lhs             = sv_lhs
        self.last_hocbf_rhs             = sv_rhs
        self.last_hocbf_residual        = sv_residual
        self.last_baseline_cbf_lhs      = sv_lhs
        self.last_baseline_cbf_rhs      = sv_rhs
        self.last_baseline_cbf_residual = sv_residual

        X_new, Y_new, psi_new, v_new = self._ego_step_bicycle(
            Xe, Ye, psi_e, ve, a_cbf, delta_cbf, dt)
        self.vehicle.position  = np.array([X_new, Y_new])
        self.vehicle.heading   = psi_new
        self.vehicle.speed     = v_new
        self.vehicle.a_cmd     = a_cbf
        self.vehicle.delta_cmd = delta_cbf

        if Y_new >= self.mid_y:
            self.vehicle.lane_index = self.upper_lane_index
            self.vehicle.lane = self.road.network.get_lane(self.upper_lane_index)
        else:
            self.vehicle.lane_index = self.lower_lane_index
            self.vehicle.lane = self.road.network.get_lane(self.lower_lane_index)

        for vehicle in self.road.vehicles:
            if vehicle is ego:
                continue
            if vehicle is getattr(self, "subject_vehicle", None):
                if cbf_type == "baseline":
                    # Baseline CBF assumes constant SV velocity — hold speed.
                    vehicle.action = {"acceleration": 0.0, "steering": 0.0}
                elif self.use_pidm:
                    a_pidm = self._pidm_sv_accel(
                        Xe, Ye, ve, psi_e,
                        float(vehicle.position[0]), float(vehicle.position[1]),
                        float(vehicle.speed), delta_cbf,
                        T_pred=self.sv_pidm_T_pred,
                        coop_threshold=self.sv_pidm_coop_threshold,
                        use_sv_params=True)
                    vehicle.action = {"acceleration": a_pidm, "steering": 0.0}
                else:
                    vehicle.act()
            else:
                vehicle.act()
            vehicle.step(dt)
            if vehicle.speed < 0.0:
                vehicle.speed = 0.0

        for i, vehicle in enumerate(self.road.vehicles):
            for other in self.road.vehicles[i + 1:]:
                vehicle.handle_collisions(other, dt)

        self.time  += dt
        self.steps += 1

        obs        = self.observation_type.observe()
        terminated = self._is_terminated()
        truncated  = self._is_truncated()

        info = {
            "crashed":   bool(getattr(ego, "crashed", False)),
            "cbf_type":  cbf_type,
            "qp_solved": bool(self.last_qp_solved),
            "pre_Xe": Xe, "pre_Ye": Ye, "pre_ve": ve, "pre_vs": vs,
            "DeltaY_body": float(DY_b),
            "omega_pred":  omega_now,
            "u_star":      [a_cbf, delta_cbf],
            "h_sv_now":    float(h_sv_now),
            "sv_H_pred":   float(sv_H),
            "sv_H_curr":   float(sv0_H) if sv0_H is not None else float(h_sv_now),
            "sv_L_F_H":    float(sv_L_F),
            "sv_L_G_H":    sv_L_G.tolist(),
            "sv_residual": sv_residual,
            "sv_constraint_active": bool(self.last_sv_constraint_active),
            "pidm_ev_close": bool(_pidm_close),
            "pidm_a_idm":    float(_pidm_aidm),
            "pidm_Y_e_pred": float(_Y_e_pred),
            # PIDM parameter transparency
            "sv_pidm_T_pred":           float(self.sv_pidm_T_pred),
            "sv_pidm_coop_threshold":   float(self.sv_pidm_coop_threshold),
            # Stage 1 diagnostics
            "rollout_vs_end":    float(rollout_vs_end),
            "rollout_vs_start":  float(vs),
            "rollout_vs_delta":  float(rollout_vs_end - vs),   # negative = SV braked (proposed)
            "rollout_T":         float(self.last_rollout_T),
            "rollout_eval_mode": self.rollout_eval_mode,
            # worst_case diagnostics (equals N and terminal H for "endpoint" mode)
            "worst_case_step": int(self.last_worst_case_step),
            "worst_case_H":    float(self.last_worst_case_H),
            # Full PCBF diagnostics
            "pcbf_g_H_norm": float(np.linalg.norm(rollout_g_H)) if rollout_g_H is not None else 0.0,
        }
        self.vehicle.vy = float(v_new * np.sin(psi_new))
        return obs, 0.0, terminated, truncated, info

    # ================================================================
    # Boilerplate
    # ================================================================

    def _reward(self, action) -> float:
        return 0.0

    def _spawn_vehicle(self, *args, **kwargs):
        return None

    def _clear_vehicles(self) -> None:
        return None

    def _is_terminated(self) -> bool:
        ego = self.vehicle
        if ego is None:
            return True
        if ego.position[0] >= 300:
            return True
        if self.config.get("terminate_on_crash", True) and ego.crashed:
            return True
        return False

    def _is_truncated(self) -> bool:
        return self.time >= self.config["duration"]