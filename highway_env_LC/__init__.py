from gymnasium.envs.registration import register

# Unified test env (SV is IDM, EV is CBF-controlled)
# Use config={"cbf_type": "proposed"} or "baseline" to select controller
register(
    id="highway-env-lc-test-v0",
    entry_point="highway_env_LC.envs.lane_change_env:LaneChangeTestEnv",
)