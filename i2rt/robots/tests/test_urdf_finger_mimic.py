"""Every URDF with a pair of finger slides couples them with a ``<mimic>``, as the MJCFs do with ``<equality>``.

A finger pair is two prismatic joints on one parent link. One of them mimics the other so that the fingers move
equal and opposite -- their midpoint holds still at every opening -- and sweep their ranges together. Where the URDF
is hand-made and has a sibling MJCF that couples the fingers, the mimic must be that MJCF's joint equality, mapped as mjcf_to_urdf.py maps it: multiplier
``1/c1``, offset ``-c0/c1``. The two files are matched by child link / body name, because flexible_4310's ONShape
URDF names its finger joints ``tip1``/``tip2`` where its MJCF says ``joint7``/``joint8``.
"""

import glob
import os
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from i2rt import robot_models
from i2rt.robots.utils import GripperType

ROOT = os.path.dirname(robot_models.__file__)
OUT_OF_SCOPE = {"yumi/yumi.urdf"}  # a passive handheld device: nothing drives its fingers


def _vec(text: str) -> np.ndarray:
    return np.array([float(v) for v in text.split()])


def _rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return rz @ ry @ rx


def _finger_pairs(robot: ET.Element) -> list[list[ET.Element]]:
    by_parent: dict[str, list[ET.Element]] = {}
    for joint in robot.iter("joint"):
        if joint.get("type") == "prismatic":
            by_parent.setdefault(joint.find("parent").get("link"), []).append(joint)
    return [joints for joints in by_parent.values() if len(joints) == 2]


def _read(path: str) -> str:
    if not os.path.isfile(path):
        return ""
    with open(path) as f:
        return f.read()


def _parse(urdf: str) -> ET.Element:
    return ET.parse(os.path.join(ROOT, urdf)).getroot()


URDFS = sorted(os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, "**", "*.urdf"), recursive=True))
FINGERED = [u for u in URDFS if u not in OUT_OF_SCOPE and _finger_pairs(_parse(u))]
# The generated gripper URDFs' mimics are already checked against their MJCFs by test_gripper_urdf_mjcf_alignment,
# and the arm MJCFs do not model the fingers, so this leaves the hand-made URDFs whose MJCF couples the fingers.
GENERATED = {os.path.relpath(os.path.splitext(g.get_xml_path())[0] + ".urdf", ROOT) for g in GripperType}
GENERATED.discard("gripper/flexible_4310/flexible_4310.urdf")
WITH_EQUALITY = [
    u
    for u in FINGERED
    if u not in GENERATED and "<equality>" in _read(os.path.join(ROOT, os.path.splitext(u)[0] + ".xml"))
]


def _limits(joint: ET.Element) -> np.ndarray:
    limit = joint.find("limit")
    return np.array([float(limit.get("lower")), float(limit.get("upper"))])


def _slide(joint: ET.Element, q: float) -> np.ndarray:
    """The child frame's origin in the parent link's frame with ``joint`` at ``q``."""
    origin = joint.find("origin")
    rot = _rpy_to_matrix(*_vec(origin.get("rpy", "0 0 0")))
    return _vec(origin.get("xyz", "0 0 0")) + rot @ _vec(joint.find("axis").get("xyz")) * q


@pytest.mark.parametrize("urdf", FINGERED)
def test_finger_pairs_are_coupled(urdf: str) -> None:
    for pair in _finger_pairs(_parse(urdf)):
        names = [j.get("name") for j in pair]
        followers = [j for j in pair if j.find("mimic") is not None]
        assert len(followers) == 1, f"{urdf}: exactly one of {names} must carry a <mimic>"
        (follower,) = followers
        (leader,) = [j for j in pair if j is not follower]
        mimic = follower.find("mimic")
        assert mimic.get("joint") == leader.get("name"), f"{urdf}: {follower.get('name')} must mimic its pair"
        multiplier, offset = float(mimic.get("multiplier", "1")), float(mimic.get("offset", "0"))

        leader_q = np.linspace(*_limits(leader), 5)
        midpoints = [(_slide(leader, q) + _slide(follower, multiplier * q + offset)) / 2 for q in leader_q]
        np.testing.assert_allclose(
            midpoints, np.tile(midpoints[0], (5, 1)), atol=1e-6, err_msg=f"{urdf}: {names} do not move symmetrically"
        )
        np.testing.assert_allclose(
            np.sort(multiplier * _limits(leader) + offset),
            _limits(follower),
            atol=1e-9,
            err_msg=f"{urdf}: the mimic does not carry {names[0]}'s range onto {names[1]}'s",
        )


@pytest.mark.parametrize("urdf", WITH_EQUALITY)
def test_mimic_matches_the_mjcf_equality(urdf: str) -> None:
    robot = _parse(urdf)
    # compiled, not ET-parsed: the station MJCFs' comments hold "--", which MuJoCo accepts and expat does not
    model = mujoco.MjModel.from_xml_path(os.path.join(ROOT, os.path.splitext(urdf)[0] + ".xml"))
    body_of = [model.body(model.jnt_bodyid[j]).name for j in range(model.njnt)]
    link_of = {j.get("name"): j.find("child").get("link") for j in robot.iter("joint")}

    expected = {}
    for eq in range(model.neq):
        if model.eq_type[eq] == mujoco.mjtEq.mjEQ_JOINT:
            c0, c1 = model.eq_data[eq][:2]
            expected[body_of[model.eq_obj2id[eq]]] = (body_of[model.eq_obj1id[eq]], 1 / c1, -c0 / c1)
    actual = {
        link_of[j.get("name")]: (
            link_of[mimic.get("joint")],
            float(mimic.get("multiplier", "1")),
            float(mimic.get("offset", "0")),
        )
        for j in robot.iter("joint")
        if (mimic := j.find("mimic")) is not None
    }

    assert {k: v[0] for k, v in actual.items()} == {k: v[0] for k, v in expected.items()}
    for follower, (_, multiplier, offset) in expected.items():
        assert actual[follower][1:] == pytest.approx((multiplier, offset)), f"{urdf}: {follower}"
