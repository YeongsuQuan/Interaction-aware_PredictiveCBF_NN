# Import envs conditionally to avoid dependency issues
# Test env requires qpsolvers
try:
    from highway_env_LC.envs.lane_change_env import LaneChangeTestEnv
except ImportError as e:
    # qpsolvers not available, skip test env import
    print(f"[WARN] Could not import LaneChangeTestEnv: {e}")
    LaneChangeTestEnv = None


__all__ = [
    # Custom lane-change environments
    "LaneChangeTestEnv",  # CBF-controlled test environment
]