"""Joint limits and dynamics of the sim-ready URDFs against i2rt/robot_models/motor_params.yml.

Generated gripper URDFs are held to the generator by test_gripper_urdf_mjcf_alignment.py; these tests check every URDF
in scope, generated or hand-kept, and the README tables, against the params file.
"""

import dataclasses
import os
import re
import runpy
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from i2rt.robot_models.motor_params import (
    JointDynamics,
    arm_joint,
    gripper_finger,
    linkage_ratio,
    load_params,
    transmission_ratio,
)
from i2rt.robots.utils import ArmType, GripperType, _load_arm_config, _load_gripper_config

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "robot_models")
FINGERS = ("joint7", "joint8")
SIDES = ("left_", "right_")
FINGERS_7DOF = ("joint8", "joint9")
ARMS = {f"arm/{a.family}/v{a.version}/{a.family}.urdf": a for a in ArmType if a != ArmType.NO_ARM}
# URDF -> (gripper its fingers are, arm its arm joints are, joint-name prefixes, (leader, follower))
MODELS = {
    **{urdf: ("linear_4310", a, ("",), FINGERS_7DOF if "7dof" in urdf else FINGERS) for urdf, a in ARMS.items()},
    "gripper/linear_4310/linear_4310.urdf": ("linear_4310", None, ("",), FINGERS),
    "gripper/crank_4310/crank_4310.urdf": ("crank_4310", None, ("",), FINGERS),
    "gripper/flexible_4310/flexible_4310.urdf": ("flexible_4310", None, ("",), ("tip1", "tip2")),
    "station/yam_station_linear_4310_d405/yam_station_linear_4310_d405.urdf": (
        "linear_4310",
        ArmType.YAM,
        SIDES,
        FINGERS,
    ),
    "station/yam_station_crank_4310_d405/yam_station_crank_4310_d405.urdf": (
        "crank_4310",
        ArmType.YAM,
        SIDES,
        FINGERS,
    ),
    "station/yambox_linear_4310_d405_mf118/yambox_linear_4310_d405_mf118.urdf": (
        "linear_4310",
        ArmType.YAM,
        SIDES,
        FINGERS,
    ),
}


def _expected(model: str) -> dict[str, JointDynamics]:
    """Every movable joint of ``model``; the follower finger moves through the coupling, so it carries no dynamics."""
    gripper, arm, prefixes, (leader, follower) = MODELS[model]
    names = [f"joint{i}" for i in range(1, len(_load_arm_config(arm).motor_list) + 1)] if arm else []
    joints = {name: arm_joint(arm, name) for name in names}
    joints[leader] = gripper_finger(gripper)
    joints[follower] = dataclasses.replace(joints[leader], damping=0.0, friction=0.0, armature=0.0)
    return {prefix + name: dyn for prefix in prefixes for name, dyn in joints.items()}


@pytest.mark.parametrize(
    ("gripper", "n", "values"),
    [
        ("linear_4310", 138.3, (968.2, 0.1302, 58.92, 9.09, 32.14)),
        ("flexible_4310", 138.3, (968.2, 0.1302, 58.92, 9.09, 32.14)),
        ("crank_4310", 41.58, (291.1, 0.4331, 5.33, 2.73, 2.90)),
    ],
)
def test_gripper_values_reflect_the_motor(gripper: str, n: float, values: tuple[float, ...]) -> None:
    """The reflected finger values, recomputed from the params file and the gripper configs, at 3-4 digits."""
    assert transmission_ratio(gripper) == pytest.approx(n, rel=1e-3)
    assert dataclasses.astuple(gripper_finger(gripper)) == pytest.approx(values, rel=2e-3)


def test_joint6_values_reflect_the_motor_through_the_linkage() -> None:
    """The 7-DOF arms' joint6 at mid-range, recomputed from the params file and the arm config, at 3-4 digits."""
    for arm in (ArmType.YAM_7DOF_LEFT, ArmType.YAM_7DOF_RIGHT):
        assert linkage_ratio(arm, "joint6") == pytest.approx(1.253, rel=1e-3)
        values = (8.771, 14.37, 0.004836, 0.08232, 0.002638)
        assert dataclasses.astuple(arm_joint(arm, "joint6")) == pytest.approx(values, rel=2e-3)


@pytest.mark.parametrize("model", MODELS)
def test_urdf_limits_and_dynamics_match_the_params(model: str) -> None:
    path = os.path.join(MODELS_DIR, model)
    with open(path) as f:
        text = f.read()
    assert 'effort="1"' not in text and 'velocity="1"' not in text, "placeholder limit left"
    movable = [j for j in ET.fromstring(text).iter("joint") if j.get("type") != "fixed"]
    expected = _expected(model)
    assert sorted(j.get("name") for j in movable) == sorted(expected)
    for joint in movable:
        limit, dynamics, want = joint.find("limit"), joint.find("dynamics"), expected[joint.get("name")]
        name = joint.get("name")
        assert float(limit.get("effort")) > 0 and float(limit.get("velocity")) > 0, name
        assert float(dynamics.get("damping")) >= 0 and float(dynamics.get("friction")) >= 0, name
        got = [float(el.get(field)) for el, field in ((limit, "effort"), (limit, "velocity"))]
        got += [float(dynamics.get(field)) for field in ("damping", "friction")]
        assert got == pytest.approx(dataclasses.astuple(want)[:4], rel=1e-8), name


@pytest.mark.parametrize(
    "model", [m for m in MODELS if m.startswith("arm/")] + ["gripper/flexible_4310/flexible_4310.urdf"]
)
def test_mjcf_torque_range_is_the_urdf_effort(model: str) -> None:
    """The MJCFs that limit a joint's torque (``actuatorfrcrange``) limit it to the URDF's effort."""
    path = os.path.join(MODELS_DIR, model)
    names = {"tip1": "joint7", "tip2": "joint8"}  # flexible_4310's URDF is the ONShape export
    joints = [j for j in ET.parse(path).iter("joint") if j.get("type") != "fixed"]
    efforts = {names.get(j.get("name"), j.get("name")): float(j.find("limit").get("effort")) for j in joints}
    limited = [j for j in ET.parse(path.replace(".urdf", ".xml")).iter("joint") if j.get("range")]
    assert limited
    for joint in limited:
        effort = efforts[joint.get("name")]
        assert [float(v) for v in joint.get("actuatorfrcrange").split()] == pytest.approx([-effort, effort])


@pytest.mark.parametrize("skill_root", [".agents", ".claude"])
def test_mjcf_generator_refuses_placeholder_effort(tmp_path: Path, skill_root: str) -> None:
    """The generator turns effort into the torque range, so an effort="1" URDF must not come out as ±1 N·m."""
    script = os.path.join(MODELS_DIR, "../..", skill_root, "skills/align-urdf-mjcf/scripts/urdf_to_arm_mjcf.py")
    with open(os.path.join(MODELS_DIR, "arm/yam/v1/yam.urdf")) as f:
        placeholder = re.sub(r'effort="[^"]*"', 'effort="1"', f.read())
    urdf = tmp_path / "yam.urdf"
    urdf.write_text(placeholder)
    with pytest.raises(ValueError, match="joint1, joint2, joint3, joint4, joint5, joint6 have no real"):
        runpy.run_path(script)["generate"](str(urdf), "yam")


@pytest.mark.parametrize("model", [m for m in MODELS if "7dof_left" not in m])  # its README defers to the right's
def test_readme_gives_the_grip_cap_as_leader_effort(model: str) -> None:
    """``limit_gripper_force`` means the force of each finger on a linear gripper and the leader effort on a crank."""
    gripper = MODELS[model][0]
    *_, torque_map = GripperType(gripper).get_gripper_limiter_params(ArmType.YAM)
    crank_angle = load_params()["grippers"][gripper].get("crank_angle", 0.0)  # the linear map ignores the angle
    offset = _load_gripper_config(gripper, ArmType.YAM).limiter_params.get("motor_reading_offset", 0.0)
    torque = torque_map(current_angle=offset - crank_angle, gripper_force=50.0)  # get_yam_robot's cap
    with open(os.path.join(MODELS_DIR, os.path.dirname(model), "README.md")) as f:
        assert f"which is {torque * transmission_ratio(gripper):.0f} N of leader effort" in f.read()


@pytest.mark.parametrize("model", [m for m in MODELS if "7dof_left" not in m])  # its README defers to the right's
def test_readme_table_matches_the_params(model: str) -> None:
    """The README's "Joint limits and dynamics" table, one row per joint, at the 4 significant digits it shows."""
    with open(os.path.join(MODELS_DIR, os.path.dirname(model), "README.md")) as f:
        section = f.read().split("## Joint limits and dynamics\n", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| `([^`]+)` \|[^|]*\|(.*)\|$", section, re.M)
    expected = {name: dyn for name, dyn in _expected(model).items() if not name.startswith("right_")}
    assert sorted(name.replace("{side}_", "left_") for name, _ in rows) == sorted(expected)
    for name, cells in rows:
        got = [float(cell.split()[0]) for cell in cells.split("|")]
        want = dataclasses.astuple(expected[name.replace("{side}_", "left_")])
        assert got == pytest.approx(want, rel=1e-3), name
