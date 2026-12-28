import enum
import logging
import math
import os
import re
import tempfile
import time
import xml.etree.ElementTree as ET
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache, partial
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import mujoco
import numpy as np
import yaml

from i2rt.motor_drivers.dm_driver import DMChainCanInterface
from i2rt.robots.four_bar import FourBarLinkage

I2RT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config")

logger = logging.getLogger(__name__)

# Unloaded closing speed of a force-capped gripper, jaw opening in m/s; drive friction makes the real one lower.
# The jaws carry the rotor's inertia into the object, about 8 kg seen through the transmission, so a torque cap
# alone still overshoots on contact.
FORCE_CAPPED_GRIPPER_SPEED = 0.03


# ---------------------------------------------------------------------------
# Per-gripper hardware config — loaded from YAML at runtime.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _GripperHWConfig:
    mount_pos: str
    mount_quat: str
    mount_axis: str
    motor_type: str
    motor_kp: float
    motor_kd: float
    gripper_limits: Optional[tuple[float, float]]
    needs_calibration: bool
    motor_direction: int  # motor polarity for the gripper (+1 or -1)
    limiter_params: Optional[dict]  # raw limiter section from YAML
    # Where the gripper bolts *within* the mount frame. Identity on every YAM arm, whose last
    # joint is the tool roll and whose grippers therefore mount coaxially on it. An arm whose last
    # joint is a wrist pitch carries the gripper off that axis, which the mount pose cannot express
    # -- moving it would move the joint's axis line -- so the offset lives here instead.
    gripper_pos: Optional[str] = None
    gripper_quat: Optional[str] = None


@lru_cache(maxsize=None)
def _load_gripper_config(gripper_type_value: str, arm_type: "ArmType") -> _GripperHWConfig:
    """Load gripper hardware config from the YAML file for the given gripper type.

    Args:
        gripper_type_value: The gripper type string (e.g. "linear_4310").
        arm_type: The arm the gripper mounts on. Its family selects the per-arm mounting
            transform and its version selects ``last_joint_mount.<arm>.v<N>``. Only the
            mount transform is version-scoped; every other field is not.
    """
    arm_type_value = arm_type.family
    arm_version = arm_type.version
    config_path = os.path.join(_CONFIG_DIR, f"{gripper_type_value}.yml")
    logger.info(f"Loading gripper config from {config_path} (arm={arm_type_value})")
    with open(config_path) as f:
        raw = yaml.safe_load(f)

    # Support both legacy "joint6_mount" and new "last_joint_mount" key
    j_mount_raw = raw.get("last_joint_mount") or raw["joint6_mount"]

    # Per-arm mount transforms: if the mount section has arm sub-keys, select by arm_type.
    # Otherwise fall back to flat format for backward compatibility.
    if "pos" in j_mount_raw:
        # Legacy flat format
        j_mount = j_mount_raw
    else:
        # Per-arm format: pick the sub-key matching arm_type_value
        if arm_type_value not in j_mount_raw:
            raise ValueError(
                f"No mount transform for arm type {arm_type_value!r} in "
                f"{gripper_type_value}.yml. Available: {list(j_mount_raw.keys())}"
            )
        arm_mount = j_mount_raw[arm_type_value]
        if "pos" in arm_mount:
            # Legacy un-versioned per-arm block
            j_mount = arm_mount
        else:
            # Per-version format: the mount frame can differ between arm hardware revisions
            version_key = f"v{arm_version}"
            if version_key not in arm_mount:
                raise ValueError(
                    f"No mount transform for arm {arm_type_value!r} version {arm_version} "
                    f"({version_key!r}) in {gripper_type_value}.yml. "
                    f"Available versions: {list(arm_mount.keys())}"
                )
            j_mount = arm_mount[version_key]

    gripper_limits = raw.get("gripper_limits")
    if gripper_limits is not None:
        gripper_limits = tuple(gripper_limits)

    cfg = _GripperHWConfig(
        mount_pos=j_mount["pos"],
        mount_quat=j_mount["quat"],
        mount_axis=j_mount["axis"],
        motor_type=raw["motor_type"],
        motor_kp=float(raw["motor_kp"]),
        motor_kd=float(raw["motor_kd"]),
        gripper_limits=gripper_limits,
        needs_calibration=bool(raw["needs_calibration"]),
        motor_direction=int(raw.get("motor_direction", 1)),
        limiter_params=raw.get("limiter"),
        gripper_pos=j_mount.get("gripper_pos"),
        gripper_quat=j_mount.get("gripper_quat"),
    )

    logger.info(f"  motor_type:          {cfg.motor_type}")
    logger.info(f"  motor_kp:            {cfg.motor_kp}")
    logger.info(f"  motor_kd:            {cfg.motor_kd}")
    logger.info(f"  gripper_limits:      {cfg.gripper_limits}")
    logger.info(f"  needs_calibration:   {cfg.needs_calibration}")
    logger.info(f"  motor_direction:     {cfg.motor_direction}")
    logger.info(f"  limiter_params:      {cfg.limiter_params}")

    return cfg


# ---------------------------------------------------------------------------
# Per-arm hardware config — loaded from YAML at runtime.
# Only covers the arm joints; the gripper motor is appended at runtime, on gripper_can_id.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _ArmHWConfig:
    motor_list: tuple  # ((can_id, motor_type_str), ...) — one per arm joint
    directions: tuple  # motor polarity (+1 / -1), one per arm joint
    kp: np.ndarray  # position gain, one per arm joint
    kd: np.ndarray  # damping gain,  one per arm joint
    gravity_comp_factor: np.ndarray  # per-joint factor, one per arm joint
    grav_comp_kd: np.ndarray  # motor MIT-mode kd used only in grav-comp idle mode, one per arm joint
    coulomb_friction: np.ndarray  # per-joint Coulomb friction magnitude (Nm), one per arm joint
    # The gripper motor sits after the arm joints on the same chain. 0x07 on every six-joint YAM;
    # a seven-joint arm has already taken that id, so it declares its own.
    gripper_can_id: int = 0x07
    # Registers each arm motor must hold, {can_id: {register name: value}}, compared by the startup
    # config check. Arm motors only: the gripper is appended later and never appears here.
    motor_registers: Dict[int, Dict[str, float]] = field(default_factory=dict)
    # Joints driven through a linkage, {joint index: linkage}. Empty on a direct-drive arm.
    transmissions: Dict[int, FourBarLinkage] = field(default_factory=dict)
    # Arm7OSC keyword arguments for the OSC control modes, the YAML's `osc` section. Empty keeps its defaults.
    osc: Dict[str, Any] = field(default_factory=dict)


_ARM_CONFIG_RE = re.compile(r"^(?P<arm>.+)_v(?P<version>\d+)\.yml$")


def _available_arm_config_versions(arm: str) -> List[int]:
    """Config versions shipped for ``arm``, ascending."""
    return sorted(
        int(m.group("version"))
        for name in os.listdir(_CONFIG_DIR)
        if (m := _ARM_CONFIG_RE.match(name)) and m.group("arm") == arm
    )


@lru_cache(maxsize=None)
def _load_arm_config(arm_type: "ArmType") -> _ArmHWConfig:
    """Load arm hardware config from the YAML file for the given arm variant."""
    config_path = os.path.join(_CONFIG_DIR, f"{arm_type.family}_v{arm_type.version}.yml")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(
            f"No config for arm {arm_type.family!r} version {arm_type.version}: {config_path} does not exist. "
            f"Available versions for {arm_type.family!r}: {_available_arm_config_versions(arm_type.family)}"
        )
    logger.info(f"Loading arm config from {config_path}")
    with open(config_path) as f:
        raw = yaml.safe_load(f)

    motor_list = tuple(tuple(m) for m in raw["motor_list"])
    directions = tuple(raw["directions"])
    kp = np.array(raw["kp"], dtype=float)
    kd = np.array(raw["kd"], dtype=float)
    gravity_comp_factor = np.array(raw["gravity_comp_factor"], dtype=float)
    grav_comp_kd = np.array(raw["grav_comp_kd"], dtype=float)
    coulomb_friction = np.array(raw["coulomb_friction"], dtype=float)
    assert (coulomb_friction >= 0).all(), (
        f"coulomb_friction values must be non-negative in {config_path}: {coulomb_friction}"
    )
    gripper_can_id = int(raw.get("gripper_can_id", 0x07))
    # The YAML lists one value per arm joint; re-keyed by CAN id, which is how the check addresses motors.
    motor_registers: Dict[int, Dict[str, float]] = {}
    for name, values in raw.get("motor_registers", {}).items():
        assert len(values) == len(motor_list), (
            f"motor_registers.{name} needs one value per arm joint ({len(motor_list)}) in {config_path}: {values}"
        )
        for (can_id, _), value in zip(motor_list, values, strict=True):
            motor_registers.setdefault(int(can_id), {})[name] = float(value)
    transmissions: Dict[int, FourBarLinkage] = {}
    for joint, p in raw.get("transmissions", {}).items():
        idx = int(joint.removeprefix("joint")) - 1
        assert 0 <= idx < len(motor_list), f"transmissions.{joint} is not an arm joint in {config_path}"
        transmissions[idx] = FourBarLinkage(
            ground=float(p["ground"]),
            crank=float(p["crank"]),
            coupler=float(p["coupler"]),
            rocker=float(p["rocker"]),
            phase=math.radians(p["phase_deg"]),
            motor_range=(math.radians(p["motor_range_deg"][0]), math.radians(p["motor_range_deg"][1])),
            branch=int(p["branch"]),
            sign=int(p["sign"]),
        )
    osc = dict(raw.get("osc", {}))
    if "friction_ff" in osc:
        # A fraction of this file's kinetic_friction, which Arm7OSC otherwise takes as zero.
        osc["kinetic_friction"] = raw["kinetic_friction"]

    logger.info(f"  motor_list:          {motor_list}")
    logger.info(f"  directions:          {directions}")
    logger.info(f"  kp:                  {kp}")
    logger.info(f"  kd:                  {kd}")
    logger.info(f"  gravity_comp_factor: {gravity_comp_factor}")
    logger.info(f"  grav_comp_kd:        {grav_comp_kd}")
    logger.info(f"  coulomb_friction:    {coulomb_friction}")
    logger.info(f"  gripper_can_id:      {hex(gripper_can_id)}")
    logger.info(f"  motor_registers:     {motor_registers}")
    logger.info(f"  transmissions:       {transmissions}")
    logger.info(f"  osc:                 {osc}")

    return _ArmHWConfig(
        motor_list=motor_list,
        directions=directions,
        kp=kp,
        kd=kd,
        gravity_comp_factor=gravity_comp_factor,
        grav_comp_kd=grav_comp_kd,
        coulomb_friction=coulomb_friction,
        gripper_can_id=gripper_can_id,
        motor_registers=motor_registers,
        transmissions=transmissions,
        osc=osc,
    )


from i2rt.robot_models import (
    GRIPPER_CRANK_4310_PATH,
    GRIPPER_FLEXIBLE_4310_PATH,
    GRIPPER_LINEAR_3507_PATH,
    GRIPPER_LINEAR_4310_PATH,
    GRIPPER_NO_GRIPPER_PATH,
    GRIPPER_TEACHING_HANDLE_V1_PATH,
    GRIPPER_TEACHING_HANDLE_V2_PATH,
    get_arm_xml_path,
)


def _floats(text: str) -> np.ndarray:
    """Parse a whitespace-separated MJCF attribute (``pos``, ``quat``, ...) into an array."""
    return np.array([float(v) for v in text.split()])


def _fmt(values: np.ndarray) -> str:
    """Format an array back into an MJCF attribute, keeping full double precision."""
    return " ".join(f"{v:.17g}" for v in values)


def _compose_pose(
    outer_pos: np.ndarray, outer_quat: np.ndarray, inner_pos: np.ndarray, inner_quat: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Re-express an inner pose, given relative to a frame, in that frame's own parent."""
    rotated = np.zeros(3)
    mujoco.mju_rotVecQuat(rotated, inner_pos, outer_quat)
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, outer_quat, inner_quat)
    return outer_pos + rotated, quat


_JOINT_NUM_RE = re.compile(r"^joint(\d+)$")


def _renumber_gripper_joints(arm_root: ET.Element, grip_root: ET.Element, grip_body: ET.Element) -> None:
    """Continue the arm's joint numbering through the gripper's own joints, in place.

    Every gripper model numbers its fingers from a six-joint arm (``joint7``, ``joint8``). On an
    arm with seven joints those names collide with the arm's own ``joint7`` and MuJoCo rejects
    duplicate joint names outright, so they are renumbered as the gripper is merged. A no-op
    whenever the arm has six joints, which is every YAM.
    """
    arm_nums = [int(m.group(1)) for j in arm_root.iter("joint") if (m := _JOINT_NUM_RE.match(j.get("name", "")))]
    grip_joints = sorted(
        (j for j in grip_body.iter("joint") if _JOINT_NUM_RE.match(j.get("name", ""))),
        key=lambda j: int(_JOINT_NUM_RE.match(j.get("name")).group(1)),
    )
    if not arm_nums or not grip_joints:
        return

    renamed: Dict[str, str] = {}
    for offset, joint in enumerate(grip_joints, start=max(arm_nums) + 1):
        old, new = joint.get("name"), f"joint{offset}"
        if old != new:
            renamed[old] = new
            joint.set("name", new)
    if not renamed:
        return

    # <equality> couples the fingers by joint name, so it has to follow the rename.
    equality = grip_root.find("equality")
    for element in equality if equality is not None else ():
        for attr in ("joint1", "joint2"):
            if element.get(attr) in renamed:
                element.set(attr, renamed[element.get(attr)])
    logger.info(f"renumbered gripper joints to follow the arm: {renamed}")


def _find_deepest_body(element: ET.Element) -> ET.Element:
    """Return the deepest (leaf) body in a kinematic chain.

    Walks into the first child ``<body>`` at each level until no more child
    bodies exist, then returns that leaf body.  This is used to locate the
    arm's terminal mount body, into which the gripper is merged.
    """
    current = element
    while True:
        child_bodies = [c for c in current if c.tag == "body"]
        if not child_bodies:
            return current
        current = child_bodies[0]


def combine_arm_and_gripper_xml(
    arm_type: "ArmType",
    gripper_type: "GripperType",
    ee_mass: Optional[float] = None,
    ee_inertia: Optional[np.ndarray] = None,
) -> str:
    """Combine arm and gripper XML files into a single XML string.

    The arm's terminal body -- named ``gripper``, matching the URDF's last-joint
    child -- is the end-effector mount.  It is located dynamically via
    ``_find_deepest_body``; its ``pos``, ``quat``, and its own joint's ``axis``
    are set from the gripper type's per-arm YAML config, and the selected gripper
    model's own ``<body name="gripper">`` is *merged into* it rather than nested
    inside it (MuJoCo body names must be unique).  The gripper's children are
    transplanted under a ``<frame>`` carrying that body's ``pos``/``quat``, which
    applies exactly the transform the nested body used to.

    Two things vary by arm rather than by gripper.  ``last_joint_mount`` may carry
    a ``gripper_pos``/``gripper_quat`` offset, composed into that frame, for an arm
    whose last joint is a wrist pitch rather than the tool roll -- the gripper then
    mounts off the joint axis, which the mount pose itself cannot express.  And the
    gripper's joints are renumbered to follow the arm's count, since every gripper
    model names its fingers for a six-joint arm.

    Args:
        arm_type: ArmType enum value. Determines arm XML path and selects the
            correct per-arm mounting transform from the gripper's YAML config.
        gripper_type: GripperType enum value. Determines gripper XML path and
            mounting geometry from YAML config.
        ee_mass: Optional end-effector mass (kg) to override in gripper's inertial.
        ee_inertia: Optional end-effector inertia array. Expected as a flat array of
            10 elements: [ipos(3), quat(4), diaginertia(3)].

    Returns:
        Path to the combined XML file written to /tmp/.
    """
    arm_path = arm_type.get_xml_path()
    gripper_path = gripper_type.get_xml_path()

    arm_tree = ET.parse(arm_path)
    arm_root = arm_tree.getroot()

    # Set last-joint mounting geometry from gripper config (per-arm)
    cfg = _load_gripper_config(gripper_type.value, arm_type)
    worldbody = arm_root.find("worldbody")
    mount_body = _find_deepest_body(worldbody) if worldbody is not None else None
    if mount_body is not None:
        mount_body.set("pos", cfg.mount_pos)
        mount_body.set("quat", cfg.mount_quat)
        last_joint = mount_body.find("joint")
        if last_joint is not None:
            last_joint.set("axis", cfg.mount_axis)

    # Resolve arm mesh paths to absolute
    arm_dir = os.path.dirname(os.path.abspath(arm_path))
    arm_compiler = arm_root.find("compiler")
    arm_meshdir = arm_compiler.get("meshdir", "") if arm_compiler is not None else ""
    arm_asset = arm_root.find("asset")
    if arm_asset is not None:
        for child in arm_asset:
            if child.get("file") and not os.path.isabs(child.get("file")):
                abs_file = os.path.join(arm_dir, arm_meshdir, child.get("file"))
                child.set("file", os.path.abspath(abs_file))

    # Remove meshdir from compiler (all paths now absolute)
    if arm_compiler is not None and arm_compiler.get("meshdir"):
        del arm_compiler.attrib["meshdir"]

    # attempt to load gripper and attach gripper body if available
    if gripper_path:
        try:
            grip_tree = ET.parse(gripper_path)
            grip_root = grip_tree.getroot()
            grip_body = grip_root.find(".//body[@name='gripper']")
        except Exception:
            grip_root = None
            grip_body = None

        # merge assets (avoid duplicates), resolving gripper mesh paths to absolute
        if grip_root is not None:
            grip_dir = os.path.dirname(os.path.abspath(gripper_path))
            grip_compiler = grip_root.find("compiler")
            grip_meshdir = grip_compiler.get("meshdir", "") if grip_compiler is not None else ""

            grip_asset = grip_root.find("asset")
            if grip_asset is not None:
                if arm_asset is None:
                    arm_asset = ET.Element("asset")
                    worldbody = arm_root.find("worldbody")
                    if worldbody is not None:
                        arm_root.insert(list(arm_root).index(worldbody), arm_asset)
                    else:
                        arm_root.append(arm_asset)
                existing = {(c.tag, c.get("name")) for c in arm_asset}
                for child in grip_asset:
                    key = (child.tag, child.get("name"))
                    if key not in existing:
                        elem = deepcopy(child)
                        if elem.get("file") and not os.path.isabs(elem.get("file")):
                            abs_file = os.path.join(grip_dir, grip_meshdir, elem.get("file"))
                            elem.set("file", os.path.abspath(abs_file))
                        arm_asset.append(elem)
                        existing.add(key)

        if grip_root is not None and grip_body is not None:
            _renumber_gripper_joints(arm_root, grip_root, grip_body)

        # Merge the gripper into the arm's mount body. Both are named "gripper" (the arm's
        # mount mirrors the URDF's last-joint child), and MuJoCo body names must be unique, so the
        # gripper's children move into the mount body under a <frame> holding the gripper
        # body's own pos/quat -- the transform it previously supplied as a nested body.
        if grip_body is not None and mount_body is not None:
            grip_pos = grip_body.get("pos", "0 0 0")
            grip_quat = grip_body.get("quat", "1 0 0 0")
            if cfg.gripper_pos is not None or cfg.gripper_quat is not None:
                # Left-multiply the arm's own mount offset. Skipped entirely when the arm declares
                # none, so an arm without the key keeps the gripper's pose string byte for byte.
                pos, quat = _compose_pose(
                    _floats(cfg.gripper_pos or "0 0 0"),
                    _floats(cfg.gripper_quat or "1 0 0 0"),
                    _floats(grip_pos),
                    _floats(grip_quat),
                )
                grip_pos, grip_quat = _fmt(pos), _fmt(quat)
            frame = ET.Element("frame", {"pos": grip_pos, "quat": grip_quat})
            # MuJoCo does not apply an enclosing <frame> to an <inertial>, so that one element is
            # composed into the mount frame by hand below; everything else (geoms, sites, tip
            # bodies) is placed by the frame.
            frame.extend(deepcopy(child) for child in grip_body if child.tag != "inertial")
            if arm_root.find(".//geom[@group='3']") is None:
                # shortcut: an arm without hulls still collides through each link's whole visual mesh, whose
                # convex hull reaches the gripper body's hulls at valid wrist poses; the body stays non-colliding
                # there, as before hulls, until that arm gets hulls of its own. Its fingers still collide.
                for hull in frame.findall("geom[@group='3']"):
                    hull.set("contype", "0")
                    hull.set("conaffinity", "0")
            mount_body.append(frame)

            grip_inertial = grip_body.find("inertial")
            if grip_inertial is not None:
                # A body has at most one inertial: the gripper's real one, re-expressed in the
                # mount frame, replaces the mount's placeholder (mass=1e-6, which exists only so
                # the arm-only MJCF compiles).
                placeholder = mount_body.find("inertial")
                if placeholder is not None:
                    mount_body.remove(placeholder)
                merged = deepcopy(grip_inertial)
                pos, quat = _compose_pose(
                    _floats(grip_pos),
                    _floats(grip_quat),
                    _floats(grip_inertial.get("pos", "0 0 0")),
                    _floats(grip_inertial.get("quat", "1 0 0 0")),
                )
                merged.set("pos", _fmt(pos))
                merged.set("quat", _fmt(quat))
                mount_body.insert(0, merged)

        # merge optional top-level sections (equality, contact) from gripper
        if grip_root is not None:
            for section_tag in ("equality", "contact"):
                grip_section = grip_root.find(section_tag)
                if grip_section is None:
                    continue
                arm_section = arm_root.find(section_tag)
                if arm_section is None:
                    arm_section = ET.SubElement(arm_root, section_tag)
                for child in grip_section:
                    arm_section.append(deepcopy(child))

    # apply end-effector overrides (mass/inertia) to the merged gripper body
    if (ee_mass is not None or ee_inertia is not None) and mount_body is not None:
        # ipos/quat are read as the merged gripper body's own (i.e. the mount) frame, matching
        # how the URDF expresses its ``gripper`` link inertial.
        inertial = mount_body.find("inertial")
        if inertial is None:
            inertial = ET.SubElement(mount_body, "inertial")

        if ee_mass is not None:
            inertial.set("mass", str(float(ee_mass)))

        if ee_inertia is not None:
            arr = np.asarray(ee_inertia).ravel()
            ipos = " ".join(str(float(x)) for x in arr[:3])
            inertial.set("pos", ipos)  # MJCF <inertial> uses "pos"; "ipos" is not a valid attribute
            quat = " ".join(str(float(x)) for x in arr[3:7])
            inertial.set("quat", quat)
            diagin = " ".join(str(float(x)) for x in arr[-3:])
            inertial.set("diaginertia", diagin)

    # write combined xml to /tmp/ and return filepath
    out_path = tempfile.NamedTemporaryFile(
        suffix=".xml", prefix=f"i2rt_{arm_type.value}_{gripper_type.value}_", delete=False, dir="/tmp"
    ).name
    arm_tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


# Arm variant -> (model/config family, hardware revision). The family is the on-disk name --
# robot_models/arm/<family>/v<N>/, config/<family>_v<N>.yml, last_joint_mount.<family>.v<N> --
# and a bare variant name is revision 1. A new hardware revision ships as its own variant
# (e.g. "yam_ultra_2"), registered here once its model dir and config exist.
_ARM_VARIANTS: Dict[str, Tuple[str, int]] = {
    "yam": ("yam", 1),
    "yam_pro": ("yam_pro", 1),
    "yam_ultra": ("yam_ultra", 1),
    "yam_ultra_2": ("yam_ultra", 2),
    "big_yam": ("big_yam", 1),
    # The 7-DOF arm's two sides are separate families, not one family plus a side: each has its own
    # model dir, config and mount block, so each is its own ArmType with nothing to disambiguate.
    "yam_7dof_left": ("yam_7dof_left", 1),
    "yam_7dof_right": ("yam_7dof_right", 1),
}


class ArmType(enum.Enum):
    YAM = "yam"
    YAM_PRO = "yam_pro"
    YAM_ULTRA = "yam_ultra"
    YAM_ULTRA_2 = "yam_ultra_2"
    BIG_YAM = "big_yam"
    YAM_7DOF_LEFT = "yam_7dof_left"
    YAM_7DOF_RIGHT = "yam_7dof_right"
    NO_ARM = "no_arm"

    @classmethod
    def from_string_name(cls, name: str) -> "ArmType":
        try:
            return cls(name)
        except ValueError:
            raise ValueError(
                f"Unknown arm type: {name}, arm has to be one of the following: {ArmType.available_arms()}"
            ) from None

    @classmethod
    def available_arms(cls) -> List[str]:
        return [arm.value for arm in cls]

    def _variant(self) -> Tuple[str, int]:
        """This member's ``(family, revision)`` pair, or a message naming the missing half.

        A variant lives in two hand-maintained places -- the enum member and the _ARM_VARIANTS
        entry -- so a half-registration is the likely mistake; a bare KeyError would not say which
        half is missing, and it fires inside test_arm_variant_registry's set comprehension where
        that test's own diagnostic never gets to print.
        """
        try:
            return _ARM_VARIANTS[self.value]
        except KeyError:
            raise ValueError(
                f"Arm variant {self.value!r} has no _ARM_VARIANTS entry. Registering a variant takes "
                f"two edits in i2rt/robots/utils.py: the ArmType member and its (family, revision) "
                f"pair in _ARM_VARIANTS. Registered: {sorted(_ARM_VARIANTS)}"
            ) from None

    @property
    def family(self) -> str:
        """On-disk model/config family (``yam_ultra_2`` -> ``yam_ultra``)."""
        if self == ArmType.NO_ARM:
            raise ValueError("NO_ARM has no model family; it is a gripper-only robot.")
        return self._variant()[0]

    @property
    def version(self) -> int:
        """Hardware revision within the family (``yam_ultra_2`` -> 2)."""
        if self == ArmType.NO_ARM:
            raise ValueError("NO_ARM has no hardware revision; it is a gripper-only robot.")
        return self._variant()[1]

    def get_xml_path(self) -> str:
        """Path to this arm variant's MJCF."""
        if self == ArmType.NO_ARM:
            raise ValueError("NO_ARM has no XML path; use the gripper XML directly.")
        return get_arm_xml_path(self.family, self.version)


class GripperType(enum.Enum):
    CRANK_4310 = "crank_4310"  # a 4310 motor with a crank
    LINEAR_3507 = "linear_3507"  # a 3507 motor with a linear actuator
    LINEAR_4310 = "linear_4310"  # a 4310 motor with a linear actuator
    FLEXIBLE_4310 = "flexible_4310"  # a 4310 motor with flexible soft tips

    # technically not a gripper
    YAM_TEACHING_HANDLE_V1 = "yam_teaching_handle_v1"  # passive pistol grip, long shell
    YAM_TEACHING_HANDLE_V2 = "yam_teaching_handle_v2"  # same grip, shell 38.2 mm shorter
    YAM_TEACHING_HANDLE = "yam_teaching_handle_v1"  # deprecated alias of V1 (same value), not listed
    NO_GRIPPER = "no_gripper"

    @classmethod
    def _missing_(cls, value: object) -> Optional["GripperType"]:
        # The pre-versioning name, kept so station configs and launch lines keep working.
        if value == "yam_teaching_handle":
            logger.warning("gripper 'yam_teaching_handle' is deprecated; use 'yam_teaching_handle_v1'")
            return cls.YAM_TEACHING_HANDLE_V1
        return None

    @property
    def is_teaching_handle(self) -> bool:
        """True for the passive teaching-handle variants.

        They mount on the flange like a gripper but have no gripper motor, so they add no
        commandable DOF; on real hardware they carry a passive trigger encoder on the arm's
        CAN bus instead. Callers must branch on this rather than on a single member.
        """
        return self in (GripperType.YAM_TEACHING_HANDLE_V1, GripperType.YAM_TEACHING_HANDLE_V2)

    @classmethod
    def from_string_name(cls, name: str) -> "GripperType":
        try:
            return cls(name)
        except ValueError:
            raise ValueError(
                f"Unknown gripper type: {name!r}, must be one of: {GripperType.available_grippers()}"
            ) from None

    @classmethod
    def available_grippers(cls) -> List[str]:
        return [gripper.value for gripper in GripperType]

    def get_gripper_limits(self, arm_type: "ArmType") -> Optional[tuple[float, float]]:
        cfg = _load_gripper_config(self.value, arm_type)
        return cfg.gripper_limits

    def get_gripper_needs_calibration(self, arm_type: "ArmType") -> bool:
        cfg = _load_gripper_config(self.value, arm_type)
        return cfg.needs_calibration

    def get_xml_path(self) -> str:
        _xml_map = {
            GripperType.CRANK_4310: GRIPPER_CRANK_4310_PATH,
            GripperType.LINEAR_3507: GRIPPER_LINEAR_3507_PATH,
            GripperType.LINEAR_4310: GRIPPER_LINEAR_4310_PATH,
            GripperType.FLEXIBLE_4310: GRIPPER_FLEXIBLE_4310_PATH,
            GripperType.YAM_TEACHING_HANDLE_V1: GRIPPER_TEACHING_HANDLE_V1_PATH,
            GripperType.YAM_TEACHING_HANDLE_V2: GRIPPER_TEACHING_HANDLE_V2_PATH,
            GripperType.NO_GRIPPER: GRIPPER_NO_GRIPPER_PATH,
        }
        if self not in _xml_map:
            raise ValueError(f"Unknown gripper type: {self}")
        return _xml_map[self]

    def get_motor_kp_kd(self, arm_type: "ArmType") -> tuple[float, float]:
        cfg = _load_gripper_config(self.value, arm_type)
        return cfg.motor_kp, cfg.motor_kd

    def get_motor_type(self, arm_type: "ArmType") -> str:
        cfg = _load_gripper_config(self.value, arm_type)
        return cfg.motor_type

    def get_motor_direction(self, arm_type: "ArmType") -> int:
        cfg = _load_gripper_config(self.value, arm_type)
        return cfg.motor_direction

    def get_gripper_limiter_params(self, arm_type: "ArmType") -> tuple[float, float, float, callable]:
        """
        clog_force_threshold: float,
        clog_speed_threshold: float,
        sign: float,
        gripper_force_torque_map: callable,
        """
        cfg = _load_gripper_config(self.value, arm_type)
        lim = cfg.limiter_params
        if lim is None:
            return -1.0, -1.0, -1.0, None

        map_type = lim["force_torque_map"]
        if map_type == "linear":
            fn = partial(
                linear_gripper_force_torque_map,
                motor_stroke=lim["motor_stroke"],
                gripper_stroke=lim["gripper_stroke"],
            )
        elif map_type == "crank":
            offset = lim["motor_reading_offset"]
            fn = partial(
                zero_linkage_crank_gripper_force_torque_map,
                motor_reading_to_crank_angle=lambda x, o=offset: -x + o,
                gripper_close_angle=lim["gripper_close_angle"],
                gripper_open_angle=lim["gripper_open_angle"],
                gripper_stroke=lim["gripper_stroke"],
            )
        else:
            raise ValueError(f"Unknown force_torque_map type: {map_type}")

        return (
            lim["clog_force_threshold"],
            lim["clog_speed_threshold"],
            lim["sign"],
            fn,
        )

    def get_force_cap(self, arm_type: "ArmType", max_force: float) -> tuple[float, float]:
        """Motor torque cap (Nm) and damping (Nm s/rad) that keep the grip under ``max_force`` (N).

        The torque is the lossless one, with no friction allowance: drive friction only lowers the grip a given
        motor torque produces. The damping limits the closing speed to ``FORCE_CAPPED_GRIPPER_SPEED``.
        """
        if not (np.isfinite(max_force) and max_force > 0):
            raise ValueError(f"max_gripper_force must be a positive number of newtons, got {max_force}")
        lim = _load_gripper_config(self.value, arm_type).limiter_params
        if lim is None or lim["force_torque_map"] != "linear":
            # A crank's torque per newton falls toward zero at the closed end, so no single torque caps its force.
            raise ValueError(f"max_gripper_force needs a linear gripper, not {self.value}")
        metres_per_rad = lim["gripper_stroke"] / lim["motor_stroke"]
        max_torque = max_force * metres_per_rad
        return max_torque, max_torque * metres_per_rad / FORCE_CAPPED_GRIPPER_SPEED

    def get_motor_stroke(self, arm_type: "ArmType") -> float:
        """A linear gripper's nominal motor travel between its two stops (rad)."""
        return _load_gripper_config(self.value, arm_type).limiter_params["motor_stroke"]


# CLI-facing choice types, read off the registry rather than listed by hand: a `--arm` that spelled
# its own options would silently omit a newly registered arm, which is exactly the half-registration
# `_ARM_VARIANTS` already guards against. tyro renders these as explicit choice lists, so `--help`
# shows what is actually buildable.
ArmName = Literal[tuple(ArmType.available_arms())]

# How get_yam_robot controls an arm. "pd" is MotorChainRobot's motor-side MIT PD plus gravity
# compensation, and the only mode on a six-joint arm. The 7-DOF arms also offer Arm7OSC's
# operational-space control: "osc" is its `kinematic` mode, "osc_full" its `full` mode.
ArmControlMode = Literal["pd", "osc", "osc_full"]


def teaching_handle_trigger_id(model: mujoco.MjModel) -> int:
    """Joint id of the teaching handle's passive trigger hinge, or -1 on every other gripper.

    The hinge is named `gripper` (the handle's MJCF says why); every other gripper's extra
    joints are named jointN.
    """
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gripper")


def set_teaching_handle_trigger(
    model: mujoco.MjModel, data: mujoco.MjData, jid: int, gripper_pos: Optional[float]
) -> None:
    """Pose the trigger hinge ``jid`` (from :func:`teaching_handle_trigger_id`) from a
    normalized ``PassiveEncoderInfo.gripper_pos``.

    The hinge's range is written so the standard normalized mapping applies --
    ``q = lo + n * (hi - lo)``, 0 = closed, 1 = open -- which makes the trigger follow the
    operator's finger: an untouched trigger reports 1 and sits at 0 rad, a full squeeze
    reports 0 and -0.68 rad.  No-op without the hinge or without a reading (sim, or a proxy
    chain reporting buttons only), leaving a viewer's Joint panel in control of it.
    """
    if jid == -1 or gripper_pos is None:
        return
    lo, hi = model.jnt_range[jid]
    data.qpos[model.jnt_qposadr[jid]] = lo + float(np.clip(gripper_pos, 0.0, 1.0)) * (hi - lo)


class JointMapper:
    def __init__(self, index_range_map: Dict[int, Tuple[float, float]], total_dofs: int):
        """_summary_
        This class is used to map the joint positions from the command space to the robot joint space.

        Args:
            index_range_map (Dict[int, Tuple[float, float]]): 0 indexed
            total_dofs (int): num of joints in the robot including the gripper if the girpper is the second robot
        """
        self.empty = len(index_range_map) == 0
        if not self.empty:
            self.joints_one_hot = np.zeros(total_dofs).astype(bool)
            self.joint_limits = []
            for idx, (start, end) in index_range_map.items():
                self.joints_one_hot[idx] = True
                self.joint_limits.append((start, end))
            self.joint_limits = np.array(self.joint_limits)
            self.joint_range = self.joint_limits[:, 1] - self.joint_limits[:, 0]

    def to_robot_joint_pos_space(self, command_joint_pos: np.ndarray) -> np.ndarray:
        if self.empty:
            return command_joint_pos
        command_joint_pos = np.asarray(command_joint_pos, order="C")
        result = command_joint_pos.copy()
        needs_remapping = command_joint_pos[self.joints_one_hot]
        needs_remapping = needs_remapping * self.joint_range + self.joint_limits[:, 0]
        result[self.joints_one_hot] = needs_remapping
        return result

    def to_robot_joint_vel_space(self, command_joint_vel: np.ndarray) -> np.ndarray:
        if self.empty:
            return command_joint_vel
        result = command_joint_vel.copy()
        needs_remapping = command_joint_vel[self.joints_one_hot]
        needs_remapping = needs_remapping * self.joint_range
        result[self.joints_one_hot] = needs_remapping
        return result

    def to_command_joint_vel_space(self, robot_joint_vel: np.ndarray) -> np.ndarray:
        if self.empty:
            return robot_joint_vel
        result = robot_joint_vel.copy()
        needs_remapping = robot_joint_vel[self.joints_one_hot]
        needs_remapping = needs_remapping / self.joint_range
        result[self.joints_one_hot] = needs_remapping
        return result

    def to_command_joint_pos_space(self, robot_joint_pos: np.ndarray) -> np.ndarray:
        if self.empty:
            return robot_joint_pos
        result = robot_joint_pos.copy()
        needs_remapping = robot_joint_pos[self.joints_one_hot]
        needs_remapping = (needs_remapping - self.joint_limits[:, 0]) / self.joint_range
        result[self.joints_one_hot] = needs_remapping
        return result


def linear_gripper_force_torque_map(
    motor_stroke: float, gripper_stroke: float, gripper_force: float, current_angle: float
) -> float:
    """Maps the motor stroke required to achieve a given gripper force.

    Args:
        motor_stroke (float): in rad
        gripper_stroke (float): in meter
        gripper_force (float): in newton
    """
    # force = torque * motor_stroke / gripper_stroke
    return gripper_force * gripper_stroke / motor_stroke


def zero_linkage_crank_gripper_force_torque_map(
    gripper_close_angle: float,
    gripper_open_angle: float,
    motor_reading_to_crank_angle: Callable[[float], float],
    gripper_stroke: float,
    current_angle: float,
    gripper_force: float,
) -> float:
    """Maps the motor crank torque required to achieve a given gripper force. For Yam style gripper (zero linkage crank)

    Args:
        gripper_close_angle (float): Angle of the crank in radians at the closed position.
        gripper_open_angle (float): Angle of the crank in radians at the open position.
        gripper_stroke (float): Linear displacement of the gripper in meters.
        current_angle (float): Current crank angle in radians (relative to the closed position).
        gripper_force (float): Required gripping force in Newtons (N).

    Returns:
        float: Required motor torque in Newton-meters (Nm).
    """
    current_angle = motor_reading_to_crank_angle(current_angle)
    # Compute crank radius based on the total stroke and angle change
    crank_radius = gripper_stroke / (2 * (np.cos(gripper_close_angle) - np.cos(gripper_open_angle)))
    # gripper_position = crank_radius * (np.cos(gripper_close_angle) - np.cos(current_angle))
    grad_gripper_position = crank_radius * np.sin(current_angle)

    # Compute the required torque
    target_torque = gripper_force * grad_gripper_position
    return target_torque


class LockFreeCircularBuffer:
    """
    Lock-free circular buffer.
    There is a ~microsecond level race condition for this, but we're only using it to tell if the gripper is clogged or not.
    So 1 stale reading out of 1000 is not a big deal (FOR THAT PARTICULAR USE CASE!!!).
    """

    def __init__(self, maxsize: int = 1000):
        self.maxsize = maxsize
        self.timestamps = np.zeros(maxsize)
        self.values = np.zeros(maxsize)
        self.write_idx = 0

    def put(self, timestamp: float, value: float) -> None:
        """Add a timestamped value to the buffer."""
        idx = self.write_idx % self.maxsize
        self.timestamps[idx] = timestamp
        self.values[idx] = value
        self.write_idx += 1

    def get_recent_values(self, time_window: float, current_time: Optional[float] = None) -> np.ndarray:
        """Get values within the specified time window."""
        if current_time is None:
            current_time = time.time()

        valid_mask = self.timestamps > (current_time - time_window)
        return self.values[valid_mask]


class GripperForceLimiter:
    def __init__(
        self,
        max_force: float,
        gripper_type: GripperType,
        arm_type: "ArmType",
        kp: float,
        average_torque_window: float = 0.1,  # in seconds
        debug: bool = False,
    ):
        self.max_force = max_force
        self.gripper_type = gripper_type
        self._is_clogged = False
        self._gripper_adjusted_qpos = None
        self._kp = kp
        self._past_gripper_effort_buffer = LockFreeCircularBuffer(maxsize=1000)
        self.average_torque_window = average_torque_window
        self.debug = debug
        (self.clog_force_threshold, self.clog_speed_threshold, self.sign, _gripper_force_torque_map) = (
            self.gripper_type.get_gripper_limiter_params(arm_type)
        )
        self.gripper_force_torque_map = partial(
            _gripper_force_torque_map,
            gripper_force=self.max_force,
        )

    def compute_target_gripper_torque(self, gripper_state: Dict[str, float]) -> float:
        current_speed = gripper_state["current_qvel"]
        relevant_history_effort = self._past_gripper_effort_buffer.get_recent_values(self.average_torque_window)
        if len(relevant_history_effort) > 0:
            average_effort = np.abs(np.mean(relevant_history_effort))
        else:
            average_effort = 0.0

        if self.debug:
            print(f"average_effort: {average_effort}")

        if self._is_clogged:
            normalized_current_qpos = gripper_state["current_normalized_qpos"]
            normalized_target_qpos = gripper_state["target_normalized_qpos"]
            # 0 close 1 open
            if (normalized_current_qpos < normalized_target_qpos) or average_effort < 0.2:  # want to open
                self._is_clogged = False
        elif average_effort > self.clog_force_threshold and np.abs(current_speed) < self.clog_speed_threshold:
            self._is_clogged = True

        if self._is_clogged:
            target_eff = self.gripper_force_torque_map(current_angle=gripper_state["current_qpos"])
            self._is_clogged = True
            return target_eff + 0.3  # this is to compensate the friction
        else:
            return None

    def update(self, gripper_state: Dict[str, float]) -> None:
        current_ts = time.time()
        self._past_gripper_effort_buffer.put(current_ts, gripper_state["current_eff"])
        target_eff = self.compute_target_gripper_torque(gripper_state)

        if target_eff is not None:
            command_sign = np.sign(gripper_state["target_qpos"] - gripper_state["current_qpos"]) * self.sign
            current_zero_eff_pos = (
                gripper_state["last_command_qpos"] - command_sign * np.abs(gripper_state["current_eff"]) / self._kp
            )
            target_gripper_raw_pos = current_zero_eff_pos + command_sign * np.abs(target_eff) / self._kp
            if self.debug:
                print("clogged")
                print(f"gripper_state: {gripper_state}")
                print("current zero eff")
                print(current_zero_eff_pos)
                print(f"target_gripper_raw_pos: {target_gripper_raw_pos}")
            # Update gripper target position
            a = 0.1
            if self._gripper_adjusted_qpos is None:  # initialize it to the target position
                self._gripper_adjusted_qpos = target_gripper_raw_pos
            self._gripper_adjusted_qpos = (1 - a) * self._gripper_adjusted_qpos + a * target_gripper_raw_pos
            return self._gripper_adjusted_qpos
        else:
            if self.debug:
                print("unclogged")
            self._gripper_adjusted_qpos = gripper_state["current_qpos"]
            return gripper_state["target_qpos"]


def detect_gripper_limits(
    motor_chain: DMChainCanInterface,
    gripper_index: int,
    hold_kp: np.ndarray,
    hold_kd: np.ndarray,
    test_torque: float = 0.2,
    max_duration: float = 2.0,
    position_threshold: float = 0.01,
    check_interval: float = 0.1,
    gripper_kd: float = 0.0,
) -> Tuple[float, float]:
    """
    Detect gripper limits by applying test torques and monitoring position changes.

    Args:
        motor_chain: Motor chain interface
        gripper_index: Index of gripper motor
        hold_kp: Per-motor position gain used to hold the non-gripper joints during the sweep.
            Pass the robot's own gains -- the arm hangs on this PD alone (see below).
        hold_kd: Per-motor damping gain for the same hold.
        test_torque: Test torque for gripper detection (Nm)
        max_duration: Maximum test duration for each direction (s)
        position_threshold: Minimum position change to consider motor still moving (rad)
        check_interval: Time interval between checks (s)
        gripper_kd: Damping of the gripper motor, which limits the jaws to test_torque / gripper_kd (rad/s). The
            default leaves them free to speed up until they hit a stop.

    Returns:
        List of detected limits [limit1, limit2]
    """
    logger = logging.getLogger(__name__)
    positions = []
    num_motors = len(motor_chain.motor_list)
    zero_torques = np.zeros(num_motors)
    assert len(hold_kp) == len(hold_kd) == num_motors, (
        f"hold gains must cover the whole chain: kp={len(hold_kp)}, kd={len(hold_kd)}, motors={num_motors}"
    )

    # Get motor direction for the gripper
    motor_direction = motor_chain.motor_direction[gripper_index]

    # Record the pose to hold the rest of the chain at while the gripper searches for its stops.
    # This runs inside MotorChainRobot.__init__ *before* the server thread starts, so there is no
    # gravity compensation, and set_commands leaves every unspecified pos/kp/kd at zero -- without an
    # explicit hold the whole arm sits limp in pure torque mode for the length of the sweep and falls.
    # The hold is PD only (no gravity feedforward -- the MuJoCo model does not exist yet), so its
    # steady-state droop is the joint's gravity torque over hold_kp; pass the robot's real gains.
    initial_states = motor_chain.read_states()
    initial_positions = np.array([state.pos for state in initial_states])
    initial_pos = initial_positions[gripper_index]
    positions.append(initial_pos)
    logger.info(f"Gripper calibration starting from position: {initial_pos:.4f}")

    # The gripper is the one motor without a position hold, so it can travel to its mechanical stops.
    hold_kp = np.asarray(hold_kp, dtype=float).copy()
    hold_kd = np.asarray(hold_kd, dtype=float).copy()
    hold_kp[gripper_index] = 0.0
    hold_kd[gripper_index] = gripper_kd

    # Test both directions
    for direction in [1, -1]:
        logger.info(f"Testing gripper direction: {direction}")
        test_torques = zero_torques.copy()
        test_torques[gripper_index] = direction * test_torque

        start_time = time.time()
        last_pos = None
        position_stable_count = 0

        while time.time() - start_time < max_duration:
            motor_chain.set_commands(
                torques=test_torques,
                pos=initial_positions,
                kp=hold_kp,
                kd=hold_kd,
            )
            time.sleep(check_interval)

            states = motor_chain.read_states()
            current_pos = states[gripper_index].pos
            positions.append(current_pos)

            # Check if position has stopped changing (gripper hit limit)
            if last_pos is not None:
                pos_change = abs(current_pos - last_pos)
                if pos_change < position_threshold:
                    position_stable_count += 1
                else:
                    position_stable_count = 0

                # Check if gripper has hit limit (position stable)
                if position_stable_count >= 3:
                    logger.info(f"Gripper limit detected: pos={current_pos:.4f}")
                    break

            last_pos = current_pos

        time.sleep(0.3)

    motor_chain.set_commands(torques=zero_torques, pos=initial_positions, kp=hold_kp, kd=hold_kd)

    # Calculate detected limits
    min_pos = min(positions)
    max_pos = max(positions)

    # Order based on motor direction
    if motor_direction > 0:
        # Positive direction: [max, min]
        detected_limits = (max_pos, min_pos)
    else:
        # Negative direction: [min, max]
        detected_limits = (min_pos, max_pos)

    logger.info(f"Motor direction: {motor_direction}, detected limits: {detected_limits}")
    return detected_limits
