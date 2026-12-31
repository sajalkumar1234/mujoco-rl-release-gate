"""MuJoCo Sim-to-Sim Reality Gap & Hardware-Health Release Gate Bench (Unitree Go1)."""

from .config import (
    ARENA_XML_PATH,
    FOOT_GEOM_NAMES,
    Go1HardwareSpec,
    HOME_JOINT_POS,
    JOINT_NAMES,
    PROJECT_ROOT,
    StressScenario,
)
from .brax_export import export_brax_ppo_params_to_npz
from .interactive_viewer import (
    InteractiveEpisodeStepper,
    ViewerEpisode,
    launch_interactive_viewer,
)
from .policies import (
    FragileHighGainPolicy,
    LocomotionPolicy,
    MujocoPlaygroundMLPPolicy,
    SmoothTrotPolicy,
    VibratingPenguinPolicy,
    save_mlp_checkpoint,
)
from .release_gate import (
    GateResult,
    GateThresholds,
    ReleaseGateEvaluator,
    ReleaseVerdict,
    compute_hardware_metrics,
)
from .rl_trainer import (
    RLTrainConfig,
    TrainingHistory,
    naive_rl_config,
    production_dr_rl_config,
    train_ars_policy,
)
from .sim import EpisodeTrace, Go1EvalSim

__all__ = [
    "ARENA_XML_PATH",
    "EpisodeTrace",
    "FOOT_GEOM_NAMES",
    "FragileHighGainPolicy",
    "GateResult",
    "GateThresholds",
    "Go1EvalSim",
    "Go1HardwareSpec",
    "HOME_JOINT_POS",
    "InteractiveEpisodeStepper",
    "JOINT_NAMES",
    "LocomotionPolicy",
    "MujocoPlaygroundMLPPolicy",
    "PROJECT_ROOT",
    "RLTrainConfig",
    "ReleaseGateEvaluator",
    "ReleaseVerdict",
    "SmoothTrotPolicy",
    "StressScenario",
    "TrainingHistory",
    "VibratingPenguinPolicy",
    "ViewerEpisode",
    "compute_hardware_metrics",
    "export_brax_ppo_params_to_npz",
    "launch_interactive_viewer",
    "naive_rl_config",
    "production_dr_rl_config",
    "save_mlp_checkpoint",
    "train_ars_policy",
]
