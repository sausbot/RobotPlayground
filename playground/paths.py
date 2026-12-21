"""Locations of third-party models and policies (fetched by scripts/setup_third_party.sh)."""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
THIRD_PARTY = ROOT / "third_party"

MENAGERIE = THIRD_PARTY / "mujoco_menagerie"

UNITREE_RL_GYM = THIRD_PARTY / "unitree_rl_gym"
G1_XML = UNITREE_RL_GYM / "resources/robots/g1_description/g1_12dof.xml"
G1_POLICY = UNITREE_RL_GYM / "deploy/pre_train/g1/motion.pt"
G1_CONFIG = UNITREE_RL_GYM / "deploy/deploy_mujoco/configs/g1.yaml"

_PLAYGROUND = THIRD_PARTY / "mujoco_playground/rss2025/mujoco_playground"
GO1_XML = _PLAYGROUND / "_src/locomotion/go1/xmls/go1_mjx_feetonly.xml"
GO1_POLICY = _PLAYGROUND / "experimental/sim2sim/onnx/go1_policy.onnx"
GO1_MESHES = MENAGERIE / "unitree_go1/assets"

UR5E_XML = MENAGERIE / "universal_robots_ur5e/ur5e.xml"
X2_XML = MENAGERIE / "skydio_x2/x2.xml"
