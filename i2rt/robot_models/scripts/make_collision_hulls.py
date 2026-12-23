"""Write convex collision hulls for the visual meshes in MESHES, with CoACD (sim-ready model requirements).

Each mesh gets ``collision/<stem>_<k>.stl`` beside it: strictly convex hulls of at most MAX_HULL_VERTICES unique
vertices, in the visual mesh's own frame, so a model places them with the visual mesh's origin. CoACD runs with the
settings committed in MESHES and a fixed seed, so a re-run rewrites the same files. coacd is a tool dependency, not a
runtime or test one:

    uv run --with coacd==1.0.14 python i2rt/robot_models/scripts/make_collision_hulls.py hulls     # every mesh
    uv run --with coacd==1.0.14 python i2rt/robot_models/scripts/make_collision_hulls.py hulls arm/yam/v1/assets/link2.stl
    uv run python i2rt/robot_models/scripts/make_collision_hulls.py hulls --report-only            # table, no CoACD
    uv run python i2rt/robot_models/scripts/make_collision_hulls.py urdf <model>.urdf              # see ``urdf``

It prints each mesh's deviation (see ``deviation``), the metric the tests hold the hulls to. To cover another arm,
add its meshes to MESHES, run ``hulls``, then ``urdf`` on its URDF, and regenerate its MJCF with urdf_to_arm_mjcf.py.
The left 7-DOF arm is not made here: mirror_arm_model.py mirrors the right one, hulls included.
"""

import dataclasses
import glob
import hashlib
import itertools
import os
import re
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import trimesh
import tyro
from scipy.spatial import ConvexHull, cKDTree

ROBOT_MODELS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_HULL_VERTICES = 64
CUT_TOLERANCE = 0.001  # m: a hull face this close to a neighbour's is a cut between parts
MAX_PENETRATION = 0.0005  # m: deeper than this at the initial pose, a non-excluded pair fails
SEED = 0


@dataclasses.dataclass(frozen=True)
class Settings:
    threshold: float = 0.05  # CoACD concavity, relative to the mesh's bounding box
    max_hulls: int = 16  # CoACD merges down to this many (per body with per_body)
    per_body: bool = False  # decompose each connected body alone: CoACD stalls on some overlapping assemblies


# The six-joint arms' parts have the same shapes, so one part's settings fit all four (yam_pro's meshes are yam v1's).
_SIX_JOINT_ARMS = ("yam/v1", "yam_ultra/v1", "yam_ultra/v2", "big_yam/v1")
MESHES: dict[str, Settings] = {
    **{f"arm/{a}/assets/{n}.stl": Settings() for a in _SIX_JOINT_ARMS for n in ("base", "link1", "link4", "link5")},
    **{f"arm/{a}/assets/{n}.stl": Settings(threshold=0.03) for a in _SIX_JOINT_ARMS for n in ("link2", "link3")},
    **{f"arm/{a}/assets/{n}.stl": Settings() for a in _SIX_JOINT_ARMS for n in ("gripper",)},
    **{f"arm/{a}/assets/{n}.stl": Settings(max_hulls=24) for a in _SIX_JOINT_ARMS for n in ("tip_left", "tip_right")},
    "arm/big_yam/v1/assets/link2.stl": Settings(threshold=0.02, max_hulls=32),  # longer, with deeper recesses
    # The right 7-DOF arm; mirror_arm_model.py makes the left one's hulls, and its gripper parts are linear_4310's.
    **{f"arm/yam_7dof_right/v1/assets/{n}.stl": Settings() for n in ("base", "link1", "link6")},
    "arm/yam_7dof_right/v1/assets/link2.stl": Settings(threshold=0.015, max_hulls=64),
    "arm/yam_7dof_right/v1/assets/link3.stl": Settings(threshold=0.015, max_hulls=48),
    **{
        f"arm/yam_7dof_right/v1/assets/{n}.stl": Settings(threshold=0.02, max_hulls=48)
        for n in ("link4", "link5", "wrist")
    },
    **{f"gripper/linear_4310/assets/{n}.stl": Settings() for n in ("gripper",)},
    **{f"gripper/linear_4310/assets/{n}.stl": Settings(max_hulls=24) for n in ("tip_left", "tip_right")},
    **{f"gripper/crank_4310/assets/{n}.stl": Settings(threshold=0.03, max_hulls=48) for n in ("gripper",)},
    **{f"gripper/crank_4310/assets/{n}.stl": Settings(max_hulls=24) for n in ("tip_left", "tip_right")},
    **{f"gripper/flexible_4310/assets/{n}.stl": Settings(threshold=0.02, max_hulls=48) for n in ("base",)},
    **{f"gripper/flexible_4310/assets/{n}.stl": Settings() for n in ("linear_module",)},
    **{f"gripper/flexible_4310/assets/{n}.stl": Settings(max_hulls=24) for n in ("soft_tips",)},
    **{f"station/assets/{n}.stl": Settings(threshold=0.02, max_hulls=48) for n in ("d405_top", "mf118_top")},
    **{f"station/assets/{n}.stl": Settings() for n in ("d405_wrist_crank_4310",)},
    **{f"station/assets/{n}.stl": Settings(max_hulls=8, per_body=True) for n in ("d405_wrist_linear_4310",)},
}


def hull_paths(mesh: str) -> list[str]:
    """The committed hulls of ``mesh`` (a path under robot_models), in index order."""
    stem = os.path.splitext(os.path.basename(mesh))[0]
    found = glob.glob(os.path.join(ROBOT_MODELS, os.path.dirname(mesh), "collision", f"{stem}_*.stl"))
    return sorted(found, key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0]))


def reduce_hull(points: np.ndarray, cap: int = MAX_HULL_VERTICES) -> trimesh.Trimesh:
    """The convex hull of at most ``cap`` of ``points``, grown greedily by the point farthest outside it.

    A subset's hull lies inside the full one, so it never pokes out past the surface the points came from: closed
    fingertips stay apart. CoACD's own ``decimate`` moves vertices instead, by up to 5 mm here.
    """
    points = points[ConvexHull(points).vertices]
    chosen = [int(points[:, 0].argmin()), int(points[:, 0].argmax())]
    while True:
        offsets = np.zeros(len(points))
        if len(chosen) >= 4:
            hull = ConvexHull(points[chosen])
            chosen = [chosen[i] for i in hull.vertices]
            if len(chosen) == cap:
                break
            offsets = (points @ hull.equations[:, :3].T + hull.equations[:, 3]).max(axis=1)
        else:  # not yet a solid: take the point farthest from the chosen ones' span
            base = points[chosen] - points[chosen[0]]
            q, _ = np.linalg.qr(base[1:].T)
            rel = points - points[chosen[0]]
            offsets = np.linalg.norm(rel - rel @ q @ q.T, axis=1)
        if offsets.max() <= 1e-9:
            break
        chosen.append(int(offsets.argmax()))
    hull = trimesh.convex.convex_hull(points[chosen])
    # an STL stores float32: far from the mesh's origin that rounding can leave a hull concave, so hull it once more
    stored = trimesh.Trimesh(hull.vertices.astype(np.float32), hull.faces, process=False)
    return hull if stored.is_convex else trimesh.convex.convex_hull(stored.vertices)


def decompose(visual: trimesh.Trimesh, settings: Settings) -> list[trimesh.Trimesh]:
    import coacd  # tool-only dependency, see the module docstring

    coacd.set_log_level("error")
    if settings.per_body:
        pieces = visual.split(only_watertight=False)
        return [h for piece in pieces for h in decompose(piece, dataclasses.replace(settings, per_body=False))]
    parts = coacd.run_coacd(
        coacd.Mesh(visual.vertices, visual.faces),
        threshold=settings.threshold,
        max_convex_hull=settings.max_hulls,
        preprocess_mode="off",  # the visual meshes are already watertight; remeshing would blur them
        mcts_iterations=60,  # CoACD's default 150 triples the run time for no measured gain here
        decimate=False,  # exact part hulls, reduced by reduce_hull
        seed=SEED,
    )
    hulls = [reduce_hull(np.asarray(v)) for v, _ in parts]
    assert all(len(h.vertices) <= MAX_HULL_VERTICES for h in hulls)
    return hulls


def hull_distance(points: np.ndarray, hulls: list[trimesh.Trimesh]) -> np.ndarray:
    """Each point's distance to the union of convex ``hulls``.

    Exact outside the union. Inside, the point's depth in the hull it is deepest in: exact where hulls do not
    overlap, a lower bound where they do.
    """
    # per hull, the largest face-plane offset: -depth inside, and a lower bound on the distance outside
    planes = np.column_stack(
        [
            (points @ h.face_normals.T - np.einsum("ij,ij->i", h.face_normals, h.triangles[:, 0])).max(axis=1)
            for h in hulls
        ]
    )
    inside = (planes <= 0).any(axis=1)
    distance = cKDTree(np.vstack([h.vertices for h in hulls])).query(points)[0]  # upper bound: nearest hull vertex
    for k, hull in enumerate(hulls):
        todo = ~inside & (planes[:, k] < distance)  # only hulls whose lower bound can beat the best so far
        if todo.any():
            # every point against every face, in mm: in metres closest_point's absolute tolerance takes the wrong
            # region of a small triangle
            query = np.repeat(points[todo] * 1000, len(hull.faces), axis=0)
            near = trimesh.triangles.closest_point(np.tile(hull.triangles * 1000, (todo.sum(), 1, 1)), query)
            nearest = np.linalg.norm(near - query, axis=1).reshape(-1, len(hull.faces)).min(axis=1) / 1000
            distance[todo] = np.minimum(distance[todo], nearest)
    return np.where(inside, planes.min(axis=1), distance)  # inside: minus the depth in the deepest hull


def deviation(
    visual: trimesh.Trimesh, hulls: list[trimesh.Trimesh], count: int = 20000
) -> tuple[np.ndarray, np.ndarray]:
    """(visual -> collision, collision -> visual) distances, in metres.

    visual -> collision: ``hull_distance``, unsigned, from points sampled evenly over the visual surface.
    collision -> visual: from points sampled over the hulls, less those on or inside a neighbouring hull (the cut
    faces between CoACD's parts lie inside the solid, not on its surface), to the nearest of a dense sampling of the
    visual surface, so an upper bound by about that sampling's spacing.
    """
    forward = np.abs(hull_distance(trimesh.sample.sample_surface_even(visual, count, seed=SEED)[0], hulls))
    planes = [(h.face_normals, np.einsum("ij,ij->i", h.face_normals, h.triangles[:, 0])) for h in hulls]
    area = sum(h.area for h in hulls)
    points = []
    for k, hull in enumerate(hulls):
        pts = trimesh.sample.sample_surface(hull, max(1, round(count * hull.area / area)), seed=SEED)[0]
        for j, (normals, offsets) in enumerate(planes):
            if j != k:
                pts = pts[~((pts @ normals.T - offsets) < CUT_TOLERANCE).all(axis=1)]
        points.append(pts)
    dense = trimesh.sample.sample_surface(visual, 400000, seed=SEED)[0]
    reverse, _ = cKDTree(np.vstack([dense, visual.vertices])).query(np.vstack(points))
    return forward, reverse


def _row(mesh: str, hulls: list[trimesh.Trimesh]) -> str:
    forward, reverse = deviation(trimesh.load(os.path.join(ROBOT_MODELS, mesh), force="mesh"), hulls)
    mm = [np.percentile(d, p) * 1000 for d in (forward, reverse) for p in (95, 99, 100)]
    vertices = max(len(h.vertices) for h in hulls)
    return f"| `{mesh}` | {len(hulls)} | {vertices} | " + " | ".join(f"{v:.2f}" for v in mm) + " |"


def hulls(meshes: tyro.conf.Positional[list[str]] = [], report_only: bool = False) -> None:  # noqa: B006
    """Decompose ``meshes`` (paths under i2rt/robot_models; default: all of MESHES) and print the deviation table.

    Args:
        meshes: visual meshes to decompose, each a key of MESHES.
        report_only: print the table for the committed hulls without running CoACD.
    """
    print(
        "| mesh | hulls | max verts | v->c p95 mm | v->c p99 mm | v->c max mm | c->v p95 mm | c->v p99 mm | c->v max mm |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for mesh in meshes or list(MESHES):
        if report_only:
            parts = [trimesh.load(p, force="mesh") for p in hull_paths(mesh)]
        else:
            parts = decompose(trimesh.load(os.path.join(ROBOT_MODELS, mesh), force="mesh"), MESHES[mesh])
            for old in hull_paths(mesh):
                os.remove(old)
            out_dir = os.path.join(ROBOT_MODELS, os.path.dirname(mesh), "collision")
            os.makedirs(out_dir, exist_ok=True)
            stem = os.path.splitext(os.path.basename(mesh))[0]
            for k, hull in enumerate(parts):
                hull.export(os.path.join(out_dir, f"{stem}_{k}.stl"))
        print(_row(mesh, parts), flush=True)


def _md5(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def collision_meshes(visual_mesh: str) -> list[str]:
    """The hulls of the visual mesh file ``visual_mesh``, matched to MESHES by content so a byte-identical copy of a
    mesh (``arm/yam/v1/assets/crank_4310/``) shares its hulls."""
    by_content = {_md5(os.path.join(ROBOT_MODELS, m)): m for m in MESHES}
    mesh = by_content.get(_md5(visual_mesh))
    assert mesh is not None, f"{visual_mesh} has no entry in MESHES"
    return hull_paths(mesh)


_VISUAL = re.compile(r"^(?P<indent>[ \t]*)<visual\b.*?</visual>[ \t]*\n", re.DOTALL | re.MULTILINE)
_COLLISION = re.compile(r"^[ \t]*<collision\b.*?</collision>[ \t]*\n", re.DOTALL | re.MULTILINE)


def with_collisions(urdf: str) -> str:
    """``urdf``'s text with its <collision> elements replaced by the hulls of each <visual> mesh, at its origin."""
    base = os.path.dirname(os.path.abspath(urdf))

    def add(match: re.Match) -> str:
        block, pad = match.group(0), match.group("indent")
        inner = re.match(r"[ \t]*", block.split("\n")[1]).group(0)
        close = " />" if " />" in block else "/>"
        visual = ET.fromstring(block)
        origin = visual.find("origin")
        xyz, rpy = (
            (origin.get("xyz", "0 0 0"), origin.get("rpy", "0 0 0")) if origin is not None else ("0 0 0", "0 0 0")
        )
        mesh = os.path.join(base, visual.find("geometry/mesh").get("filename"))
        collisions = [
            f'{pad}<collision>\n{inner}<origin xyz="{xyz}" rpy="{rpy}"{close}\n{inner}<geometry>\n'
            f'{inner}{inner[len(pad) :]}<mesh filename="{os.path.relpath(hull, base)}"{close}\n'
            f"{inner}</geometry>\n{pad}</collision>\n"
            for hull in collision_meshes(mesh)
        ]
        return block + "".join(collisions)

    with open(urdf) as f:
        return _VISUAL.sub(add, _COLLISION.sub("", f.read()))


def compile_urdf(urdf: str, visual: bool = False) -> mujoco.MjModel:
    """``urdf`` compiled by MuJoCo: a body per link, fixed links included, and its <collision> elements as geoms, plus
    its <visual> ones if ``visual``."""
    with open(urdf) as f:
        text = f.read()
    discard = "false" if visual else "true"
    options = f'<mujoco><compiler strippath="false" fusestatic="false" discardvisual="{discard}"/></mujoco>'
    spec = mujoco.MjSpec.from_string(re.sub(r"(<robot\b[^>]*>)", r"\1" + options, text, count=1))
    spec.meshdir = os.path.dirname(os.path.abspath(urdf))
    return spec.compile()


def exclusions(model: mujoco.MjModel) -> dict[tuple[str, str], str]:
    """The self-collision pairs to disable, by sorted body-name pair, with their reason.

    ``Adjacent``: parent and child. ``Default``: interpenetrating by more than MAX_PENETRATION at the initial pose
    (every joint at 0), which is structural: the parts are built into each other. Nothing else is disabled.
    """
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    geoms = {b: np.flatnonzero(model.geom_bodyid == b) for b in range(1, model.nbody)}
    solid = [b for b, g in geoms.items() if len(g)]
    pairs = {}
    for a, b in itertools.combinations(solid, 2):
        name = tuple(sorted((model.body(a).name, model.body(b).name)))
        if b == model.body_parentid[a] or a == model.body_parentid[b]:
            pairs[name] = "Adjacent"
        elif min(mujoco.mj_geomDistance(model, data, g, h, 1.0, None) for g in geoms[a] for h in geoms[b]) < (
            -MAX_PENETRATION
        ):
            pairs[name] = "Default"
    return dict(sorted(pairs.items()))


def srdf(robot: str, pairs: dict[tuple[str, str], str], source: str) -> str:
    lines = [
        '<?xml version="1.0"?>',
        f"<!-- Self-collision exclusions for {robot}, written by {source}. The MJCF's <contact> excludes are the same",
        "     pairs. Adjacent: parent and child. Default: built into each other at the initial pose. -->",
        f'<robot name="{robot}">',
        *(f'  <disable_collisions link1="{a}" link2="{b}" reason="{why}"/>' for (a, b), why in pairs.items()),
        "</robot>",
        "",
    ]
    return "\n".join(lines)


def urdf(urdfs: tyro.conf.Positional[list[str]]) -> None:
    """Rewrite each URDF's <collision> elements from its visual meshes' hulls and write its .srdf beside it."""
    for path in urdfs:
        text = with_collisions(path)
        with open(path, "w") as f:
            f.write(text)
        name = ET.parse(path).getroot().get("name")
        pairs = exclusions(compile_urdf(path))
        with open(os.path.splitext(path)[0] + ".srdf", "w") as f:
            f.write(srdf(name, pairs, "i2rt/robot_models/scripts/make_collision_hulls.py"))
        print(f"wrote {path} and its .srdf: {len(pairs)} excluded pairs")


if __name__ == "__main__":
    tyro.extras.subcommand_cli_from_dict({"hulls": hulls, "urdf": urdf})
