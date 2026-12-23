"""The collision models (sim-ready model requirements): the arms, the 4310 grippers and the stations.

Their hulls come from i2rt/robot_models/scripts/make_collision_hulls.py. Each URDF's self-collision exclusions are
the .srdf beside it, and its MJCF's <contact> holds the same pairs.
"""

import glob
import itertools
import os
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree

from i2rt.robot_models.scripts.make_collision_hulls import (
    MAX_HULL_VERTICES,
    MAX_PENETRATION,
    MESHES,
    ROBOT_MODELS,
    SEED,
    compile_urdf,
    deviation,
    hull_distance,
    hull_paths,
)
from i2rt.robots.utils import ArmType, GripperType, combine_arm_and_gripper_xml

ARMS = [a for a in ArmType if a != ArmType.NO_ARM]
MODELS = [  # path stems under robot_models: each has a .urdf, a .srdf and an .xml
    *(f"arm/{a.family}/v{a.version}/{a.family}" for a in ARMS),
    "gripper/linear_4310/linear_4310",
    "gripper/linear_3507/linear_3507",  # the linear_4310's meshes byte for byte, so its hulls too
    "gripper/crank_4310/crank_4310",
    "gripper/flexible_4310/flexible_4310",
    "station/yam_station_linear_4310_d405/yam_station_linear_4310_d405",
    "station/yam_station_crank_4310_d405/yam_station_crank_4310_d405",
    "station/yambox_linear_4310_d405_mf118/yambox_linear_4310_d405_mf118",
]
# URDFs written by mjcf_to_urdf.py: test_gripper_urdf_mjcf_alignment already holds their collisions to the MJCF.
GENERATED = {"gripper/linear_4310/linear_4310", "gripper/linear_3507/linear_3507", "gripper/crank_4310/crank_4310"}
LINK_TO_BODY = {"gripper/flexible_4310/flexible_4310": {"base": "gripper"}}  # its ONShape URDF's root link
# The closed fingertips, one model per tip mesh. The linear stations carry arm/yam/v1's own tips, so yam_pro's too; the
# arm MJCFs leave the fingers to the gripper, so the other arms' own tips are checked in their URDFs.
FINGERED = [
    "gripper/linear_4310/linear_4310",
    "gripper/crank_4310/crank_4310",
    "gripper/flexible_4310/flexible_4310",
    "station/yam_station_linear_4310_d405/yam_station_linear_4310_d405",
    "arm/yam_ultra/v1/yam_ultra",
    "arm/yam_ultra/v2/yam_ultra",
    "arm/big_yam/v1/big_yam",
    "arm/yam_7dof_left/v1/yam_7dof_left",
]
HULLS = sorted(glob.glob(f"{ROBOT_MODELS}/**/collision/*.stl", recursive=True))
MAX_STRUCTURE_P99 = 0.005  # m, visual -> collision and back
MAX_PAD_P95 = 0.002  # m, visual -> collision over a fingertip's contact face
PAD_GAP = 0.001  # m: a closed fingertip's visual surface this close to the other's is its contact face
MAX_EXCLUDED = 0.9  # of the non-adjacent pairs


def _xml(stem: str) -> str:
    return os.path.join(ROBOT_MODELS, stem + ".xml")


def _world_mesh(model: mujoco.MjModel, data: mujoco.MjData, geom: int) -> trimesh.Trimesh:
    mesh = model.geom_dataid[geom]
    v0, f0 = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
    vertices = model.mesh_vert[v0 : v0 + model.mesh_vertnum[mesh]]
    return trimesh.Trimesh(
        vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom],
        model.mesh_face[f0 : f0 + model.mesh_facenum[mesh]],
        process=False,
    )


@pytest.mark.parametrize("path", HULLS, ids=lambda p: os.path.relpath(p, ROBOT_MODELS))
def test_hull_is_convex_and_capped(path: str) -> None:
    hull = trimesh.load(path, force="mesh")
    assert hull.is_watertight and hull.is_convex
    assert len(np.unique(hull.vertices, axis=0)) <= MAX_HULL_VERTICES


@pytest.mark.parametrize("mesh", MESHES)
def test_hulls_follow_the_visual_mesh(mesh: str) -> None:
    visual = trimesh.load(os.path.join(ROBOT_MODELS, mesh), force="mesh")
    forward, reverse = deviation(visual, [trimesh.load(p, force="mesh") for p in hull_paths(mesh)])
    assert np.percentile(forward, 99) <= MAX_STRUCTURE_P99
    assert np.percentile(reverse, 99) <= MAX_STRUCTURE_P99  # a hull bridging a recess adds a surface that isn't there


def test_left_7dof_hulls_mirror_the_right() -> None:
    """mirror_arm_model.py makes the left arm's hulls, not CoACD, so MESHES has only the right's; the same deviation
    holds for both as long as they are mirror images."""

    def hulls(arm: str) -> dict[str, np.ndarray]:
        base = os.path.join(ROBOT_MODELS, "arm", arm, "v1")
        meshes = ET.parse(os.path.join(base, f"{arm}.urdf")).getroot().findall("link/collision/geometry/mesh")
        files = [os.path.join(base, m.get("filename")) for m in meshes]
        return {os.path.basename(f): np.unique(trimesh.load(f, force="mesh").vertices, axis=0) for f in files}

    left, right = hulls("yam_7dof_left"), hulls("yam_7dof_right")
    assert left.keys() == right.keys()
    for name, vertices in right.items():
        np.testing.assert_array_equal(left[name], np.unique(vertices * [1, -1, 1], axis=0), err_msg=name)


@pytest.mark.parametrize("stem", FINGERED)
def test_fingertip_pads_follow_the_visual_mesh(stem: str) -> None:
    """Where the closed fingertips meet (every joint at 0), their hulls follow the pads within MAX_PAD_P95."""
    arm = stem.startswith("arm/")
    model = (
        compile_urdf(os.path.join(ROBOT_MODELS, stem + ".urdf"), visual=True)
        if arm
        else mujoco.MjModel.from_xml_path(_xml(stem))
    )
    hull_group = 0 if arm else 3  # MuJoCo's URDF reader puts <collision> in group 0; <visual> is group 1 in both
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    fingers = [
        b
        for b in range(model.nbody)
        if model.body_jntnum[b] == 1 and model.jnt_type[model.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_SLIDE
    ]
    pairs = [(a, b) for a, b in itertools.combinations(fingers, 2) if model.body_parentid[a] == model.body_parentid[b]]
    assert pairs

    def meshes(body: int, group: int) -> list[trimesh.Trimesh]:
        geoms = np.flatnonzero((model.geom_bodyid == body) & (model.geom_group == group))
        return [_world_mesh(model, data, g) for g in geoms]

    for finger, other in [p for pair in pairs for p in (pair, pair[::-1])]:
        surface = trimesh.sample.sample_surface_even(trimesh.util.concatenate(meshes(finger, 1)), 20000, seed=SEED)[0]
        facing = trimesh.sample.sample_surface(trimesh.util.concatenate(meshes(other, 1)), 400000, seed=SEED)[0]
        pad = surface[cKDTree(facing).query(surface, distance_upper_bound=PAD_GAP)[0] < PAD_GAP]
        assert len(pad) > 100, f"{model.body(finger).name} does not meet {model.body(other).name} when closed"
        deviation_ = np.abs(hull_distance(pad, meshes(finger, hull_group)))
        assert np.percentile(deviation_, 95) <= MAX_PAD_P95, model.body(finger).name


@pytest.mark.parametrize(
    "xml",
    [_xml(stem) for stem in MODELS] + [f"{a.value}+{g.value}" for a in ARMS for g in GripperType],
    ids=lambda x: os.path.relpath(x, ROBOT_MODELS)[:-4] if x.endswith(".xml") else x,
)
def test_initial_pose_is_collision_free(xml: str) -> None:
    """At the initial pose no pair penetrates past MAX_PENETRATION, and only adjacent pairs or pairs built into each
    other are excluded, at most MAX_EXCLUDED of the non-adjacent ones where there is more than one."""
    parts = []
    if not xml.endswith(".xml"):
        arm, gripper = (kind(name) for kind, name in zip((ArmType, GripperType), xml.split("+"), strict=True))
        xml = combine_arm_and_gripper_xml(arm, gripper)
        parts = [mujoco.MjModel.from_xml_path(p) for p in (arm.get_xml_path(), gripper.get_xml_path())]
    model = mujoco.MjModel.from_xml_path(xml)
    if parts:  # composition keeps both sides' hulls, their groups and both <contact> sections
        assert (model.geom_group == 3).sum() == sum((p.geom_group == 3).sum() for p in parts)
        assert model.nexclude == sum(p.nexclude for p in parts)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for contact in data.contact[: data.ncon]:
        bodies = [model.body(model.geom_bodyid[g]).name for g in (contact.geom1, contact.geom2)]
        assert contact.dist >= -MAX_PENETRATION, f"{bodies} penetrate {-contact.dist * 1000:.2f} mm"

    solid = [b for b in range(1, model.nbody) if ((model.geom_bodyid == b) & (model.geom_contype > 0)).any()]
    parent = model.body_parentid
    non_adjacent = [(a, b) for a, b in itertools.combinations(solid, 2) if parent[a] != b and parent[b] != a]
    excluded = {(int(s) >> 16, int(s) & 0xFFFF) for s in model.exclude_signature}
    for a, b in excluded.intersection(non_adjacent):
        geoms = [np.flatnonzero((model.geom_bodyid == x) & (model.geom_contype > 0)) for x in (a, b)]
        depth = min(mujoco.mj_geomDistance(model, data, g, h, 1.0, None) for g in geoms[0] for h in geoms[1])
        assert depth < -MAX_PENETRATION, f"{model.body(a).name}-{model.body(b).name} is excluded but apart"
    if len(non_adjacent) > 1:  # a lone gripper's only one is its fingertips, which flex into each other when closed
        assert len(excluded.intersection(non_adjacent)) <= MAX_EXCLUDED * len(non_adjacent)


@pytest.mark.parametrize("stem", MODELS)
def test_urdf_srdf_and_mjcf_agree(stem: str) -> None:
    """Every URDF link with a visual has hulls of its own; the MJCF has the same hulls, flagged as collision, and its
    visuals never collide; the SRDF's pairs are the MJCF's excludes, Adjacent exactly for a parent and its child."""
    urdf_path = os.path.join(ROBOT_MODELS, stem + ".urdf")
    rename = LINK_TO_BODY.get(stem, {})
    robot = ET.parse(urdf_path).getroot()

    def files(link: ET.Element, tag: str) -> list[str]:
        meshes = [e.find("geometry/mesh").get("filename") for e in link.findall(tag)]
        return sorted(os.path.normpath(os.path.join(os.path.dirname(urdf_path), m)) for m in meshes)

    link_hulls = {}
    for link in robot.iter("link"):
        hulls = files(link, "collision")
        if files(link, "visual"):
            assert hulls, f"{link.get('name')} has no collision geometry"
        assert all(f"{os.sep}collision{os.sep}" in h for h in hulls), "a <collision> reuses a visual mesh"
        link_hulls[rename.get(link.get("name"), link.get("name"))] = hulls

    spec = mujoco.MjSpec.from_file(_xml(stem))
    mesh_file = {
        m.name: os.path.normpath(os.path.join(os.path.dirname(_xml(stem)), spec.meshdir, m.file)) for m in spec.meshes
    }
    body_hulls = {}
    for body in spec.bodies[1:]:
        body_hulls[body.name] = []
        for geom in body.geoms:
            hull = f"{os.sep}collision{os.sep}" in mesh_file[geom.meshname]
            assert (geom.contype, geom.conaffinity, geom.group) == ((1, 1, 3) if hull else (0, 0, 1)), geom.meshname
            if hull:
                body_hulls[body.name].append(mesh_file[geom.meshname])
    if stem not in GENERATED:
        expected = {body: link_hulls[body] for body in body_hulls}
        if stem.startswith("arm/"):
            # the arm MJCF's terminal body is only the mount (composition adds a gripper), plus the 7-DOF's wrist section
            expected["gripper"] = [h for h in expected["gripper"] if os.path.basename(h).startswith("wrist_")]
        assert {b: sorted(h) for b, h in body_hulls.items()} == expected

    parent = {j.find("child").get("link"): j.find("parent").get("link") for j in robot.iter("joint")}
    srdf = {}
    for pair in ET.parse(os.path.join(ROBOT_MODELS, stem + ".srdf")).getroot().iter("disable_collisions"):
        a, b = pair.get("link1"), pair.get("link2")
        assert (pair.get("reason") == "Adjacent") == (parent.get(a) == b or parent.get(b) == a), (a, b)
        srdf[tuple(sorted((rename.get(a, a), rename.get(b, b))))] = pair.get("reason")
    excludes = {tuple(sorted((e.bodyname1, e.bodyname2))) for e in spec.excludes}
    assert excludes == {pair for pair in srdf if set(pair) <= set(body_hulls)}


@pytest.mark.parametrize("gripper", list(GripperType), ids=lambda g: g.value)
@pytest.mark.parametrize("arm", ARMS, ids=lambda a: a.value)
def test_wrist_sweep_is_collision_free(arm: ArmType, gripper: GripperType) -> None:
    """Across joint5's range, every other joint at 0, no non-adjacent pair penetrates: the control interfaces'
    self-collision check would block that pose."""
    model = mujoco.MjModel.from_xml_path(combine_arm_and_gripper_xml(arm, gripper))
    data = mujoco.MjData(model)
    joint5 = model.joint("joint5")
    for q in np.linspace(*model.jnt_range[joint5.id], 41):
        data.qpos[:] = model.qpos0
        data.qpos[joint5.qposadr] = q
        mujoco.mj_forward(model, data)
        for contact in data.contact[: data.ncon]:
            a, b = (model.geom_bodyid[g] for g in (contact.geom1, contact.geom2))
            if model.body_parentid[a] != b and model.body_parentid[b] != a:
                pair = f"{model.body(a).name}-{model.body(b).name}"
                assert contact.dist >= -MAX_PENETRATION, f"{pair} at joint5 = {np.degrees(q):.0f} deg"
