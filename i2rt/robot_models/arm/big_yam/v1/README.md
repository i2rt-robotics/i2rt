# Big YAM Arm Physical Properties

This document records the physical and kinematic properties of the six-DOF Big YAM arm from [`big_yam.urdf`](big_yam.urdf). The corresponding arm-only MuJoCo model is [`big_yam.xml`](big_yam.xml).

## Scope and conventions

- The physical arm consists of `base` and `link1` through `link5`, connected by `joint1` through `joint6`.
- The child of `joint6` is named `gripper` in both the URDF and the arm-only MJCF. It is the end-effector mount frame, not a physical arm link: the MJCF body carries only a placeholder inertial, and the selected gripper model is merged into it at runtime.
- The URDF has a `base` link, but [`big_yam.xml`](big_yam.xml) models the fixed base as a static geom directly in `<worldbody>` instead of a body, so the MJCF has no `base` body. The `base` mass, COM, and inertia below are URDF values with no MJCF counterpart.
- The `gripper` mount frame follows the tool convention `+X` right, `+Y` down, `+Z` forward: at the home pose its `+Z` (the approach axis) points along world `+X`, its `+X` along world `-Y`, and its `+Y` along world `-Z`. This is the ROS/OpenCV convention the camera frames in `robot_models/station/` already use.
- Gripper, finger, tip, tool, and top bodies are excluded.
- SI units are used: metres, kilograms, radians, and kg·m².
- Home pose means all six arm joint coordinates are zero.
- URDF RPY uses `R = Rz(yaw) Ry(pitch) Rx(roll)`.
- Joint axes are expressed in their local joint frames.
- “Link length” is the Euclidean norm of the parent-to-child joint-origin translation. The full translation vector remains the authoritative kinematic value.
- Frame orientations (RPY) and joint ranges within floating-point tolerance of `0` or a multiple of π are written as `0` or that multiple (e.g. `π/2`, `-2π/3`); any near-zero numeric component with magnitude below `1e-4` — COM offsets, off-diagonal inertia terms, translation, axis, and global-frame coordinates — is likewise shown as `0` (diagonal inertia moments always keep their value). Degree joint ranges are rounded to the nearest integer. All other values keep their full precision.

## Summary

| Property | Value |
| --- | ---: |
| Arm DOF | 6 |
| Physical arm bodies | 6 |
| Physical arm mass, excluding gripper and tips | 5.307106 kg |
| Sum of parent-to-child translation norms | 1.0595561697 m |

## Link mass and inertial frames

The COM position and inertial-frame RPY are relative to the corresponding link frame.

| Link | Mass (kg) | COM xyz (m) | Inertial-frame RPY (rad) |
| --- | ---: | --- | --- |
| `base` | 1.11529 | `0 0 0.0314825` | `0 0 0` |
| `link1` | 0.87455 | `0.0175642 -0.00563025 -0.0562098` | `0 0 0` |
| `link2` | 1.29451 | `-0.196912 -0.0105 0.0197601` | `0 0 0` |
| `link3` | 1.16452 | `0.211196 0 0.0377013` | `0 0 0` |
| `link4` | 0.454929 | `0.0573241 -0.0534721 0.0332447` | `0 0 0` |
| `link5` | 0.403307 | `0.000825911 0 -0.0375847` | `0 0 0` |
| `gripper` mount | — | — | — |

The `gripper` mount body in the MJCF uses mass `1e-6 kg` and diagonal inertia `1e-9 1e-9 1e-9 kg·m²` only to satisfy MuJoCo. These are simulation artifacts and are not included in the physical arm mass.

## Link inertia

Each tensor is about the link COM and expressed in the inertial frame listed above:

```text
I = [[Ixx, Ixy, Ixz],
     [Ixy, Iyy, Iyz],
     [Ixz, Iyz, Izz]]
```

| Link | Ixx | Iyy | Izz | Ixy | Ixz | Iyz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | 0.00127239 | 0.00108285 | 0.00120806 | 0 | 0 | 0 |
| `link1` | 0.000718995 | 0.000898846 | 0.000605134 | 0 | 0.000129101 | 0 |
| `link2` | 0.00176716 | 0.0244467 | 0.0248589 | -0.00247342 | 0.000285312 | 0 |
| `link3` | 0.00071823 | 0.0175944 | 0.0173974 | 0 | 0 | 0 |
| `link4` | 0.000606911 | 0.000482841 | 0.000768197 | 0.000253478 | 0 | 0 |
| `link5` | 0.000181053 | 0.000219791 | 0.000184284 | 0 | 0 | 0 |

## Joint frames, axes, ranges, and link lengths

The origin is the joint frame relative to its parent link. At zero joint displacement, the joint frame coincides with the child link frame.

| Joint | Parent → child | Origin xyz (m) | Origin RPY (rad) | Axis | Range (rad) | Range (deg) | Link length (m) |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| `joint1` | `base → link1` | `0 0 0.0666` | `π 0 0` | `0 0 -1` | `[-11π/12, 11π/12]` | `[-165, 165]` | 0.0666000000 |
| `joint2` | `link1 → link2` | `0.0219115 0.022425 -0.0639519` | `π/2 0 0` | `0 0 1` | `[0, π]` | `[0, 180]` | 0.0712238722 |
| `joint3` | `link2 → link3` | `-0.378697 -0.068 0.05915` | `-π 0 0` | `0 0 1` | `[0, 3.01942]` | `[0, 173]` | 0.3892738629 |
| `joint4` | `link3 → link4` | `0.381981 0 0.0695705` | `-π 0 0` | `0 0 -1` | `[-1.69297, π/2]` | `[-97, 90]` | 0.3882647793 |
| `joint5` | `link4 → link5` | `0.0739989 -0.0403003 0.0323887` | `π/2 0 0` | `0 0 -1` | `[-π/2, π/2]` | `[-90, 90]` | 0.0902716969 |
| `joint6` | `link5 → gripper` | `0.0356 0 -0.0404996` | `-π/2 0 -π/2` | `0 0 1` | `[-2π/3, 2π/3]` | `[-120, 120]` | 0.0539219584 |

## Global link and joint frames at home

The base frame is the world/TF root. Each `jointN` frame coincides with its corresponding `linkN` frame at home. The global RPY values below use the canonical extraction with pitch in `[-π/2, π/2]`. The final column gives each joint's rotation axis expressed in the world frame at home — the local `Axis` from the previous table carried through that frame's global orientation; `base` is fixed and has no joint.

| Link / coincident joint frame | Global xyz (m) | Global RPY (rad) | Joint axis, world frame |
| --- | --- | --- | --- |
| `base` | `0 0 0` | `0 0 0` | — |
| `link1 / joint1` | `0 0 0.0666` | `π 0 0` | `0 0 1` |
| `link2 / joint2` | `0.0219115 -0.0224248302978 0.130551959507` | `-π/2 0 0` | `0 1 0` |
| `link3 / joint3` | `-0.3567855 0.0367251003683 0.198552019817` | `π/2 0 0` | `0 -1 0` |
| `link4 / joint4` | `0.0251955 -0.0328453996312 0.19855176427` | `-π/2 0 0` | `0 -1 0` |
| `link5 / joint5` | `0.0991944 -0.000456954603595 0.238852269186` | `0 0 0` | `0 0 -1` |
| `gripper / joint6` | `0.1347944 -0.000456549607595 0.198352669188` | `-π/2 0 -π/2` | `1 0 0` |

Several home-frame orientations are very close to the RPY pitch singularity at `±π/2`. Equivalent roll/yaw pairs may therefore look different while representing the same rotation; use rotation matrices or the model quaternions for numerical comparisons.

## Classical Denavit–Hartenberg parameters

Standard ("distal") DH convention: `Zᵢ₋₁` lies on joint axis `i`, and `Xᵢ` is the
common normal between `Zᵢ₋₁` and `Zᵢ`. The link transform is

```text
T(i-1, i) = Rot_z(θᵢ) · Trans_z(dᵢ) · Trans_x(aᵢ) · Rot_x(αᵢ)
```

`θᵢ` is the revolute joint variable; the table lists its **home offset** (value at
zero displacement — add the joint coordinate to it). Frame `{0}` is the `base`
frame (`Z₀` on joint axis 1) and frame `{6}` is the `gripper` mount frame (the
end-effector frame `M` used below). Joints 2–4 have parallel axes, so the
`aᵢ`/`dᵢ` spanning them are not unique; origins there are placed by perpendicular
projection from the preceding frame, giving the values shown.

| i | θᵢ home offset (rad) | dᵢ (m) | aᵢ (m) | αᵢ (rad) |
| --- | ---: | ---: | ---: | ---: |
| 1 | `0` | `0.130552` | `0.021912` | `-π/2` |
| 2 | `-2.963923` | `0` | `0.384754` | `π` |
| 3 | `-2.963923` | `0` | `0.381981` | `0` |
| 4 | `0` | `0.000457` | `0.073999` | `π/2` |
| 5 | `π/2` | `0.000199` | `0` | `-π/2` |
| 6 | `0` | `-0.0356` | `0` | `π` |

## Product-of-exponentials screw axes

Space-frame (base-frame) screw axes for the Modern Robotics PoE formulation

```text
T(θ) = e^([S₁]θ₁) · e^([S₂]θ₂) ··· e^([S₆]θ₆) · M
```

where each `Sᵢ = (ωᵢ, vᵢ)` with `ωᵢ` the unit joint axis and `vᵢ = -ωᵢ × qᵢ`
(`qᵢ` a point on the axis), all at the home configuration. The end-effector frame
is the `gripper` mount frame; the space frame is the `base` frame.

| Joint | ωᵢ (unit) | vᵢ (m) |
| --- | --- | --- |
| `joint1` | `0 0 1` | `0 0 0` |
| `joint2` | `0 1 0` | `-0.130552 0 0.021911` |
| `joint3` | `0 -1 0` | `0.198552 0 0.356785` |
| `joint4` | `0 -1 0` | `0.198552 0 -0.025195` |
| `joint5` | `0 0 -1` | `0.000455 0.099194 0` |
| `joint6` | `1 0 0` | `0 0.198353 0.000456` |

Home configuration `M` (end-effector pose at zero joints), as a 4×4 homogeneous
transform in the base frame:

```text
[ +0.000000  +0.000000  +1.000000  +0.134794 ]
[ -1.000000  +0.000000  +0.000000  -0.000457 ]
[ +0.000000  -1.000000  +0.000000  +0.198353 ]
[ +0.000000  +0.000000  +0.000000  +1.000000 ]
```

The same joint axes expressed in the **body** (end-effector) frame give the
body-form PoE, with each `Bᵢ` the space axis `Sᵢ` transformed by the adjoint of `M⁻¹`:

```text
T(θ) = M · e^([B₁]θ₁) · e^([B₂]θ₂) ··· e^([B₆]θ₆)
Bᵢ   = [Ad_{M⁻¹}] Sᵢ
```

| Joint | ωᵢ (unit) | vᵢ (m) |
| --- | --- | --- |
| `joint1` | `0 -1 0` | `-0.134794 0 0.000456` |
| `joint2` | `-1 0 0` | `0 0.112883 0.067801` |
| `joint3` | `1 0 0` | `0 -0.49158 0.000197` |
| `joint4` | `1 0 0` | `0 -0.109599 0.000199` |
| `joint5` | `0 1 0` | `0.0356 0 0` |
| `joint6` | `0 0 1` | `0 0 0` |

## Joint limits and dynamics

Effort and velocity of each `<limit>` and the `<dynamics>` in `big_yam.urdf`, from
[`motor_params.yml`](../../../motor_params.yml) (sim-ready model requirements); `test_joint_dynamics.py` holds the URDF and this table to
it. The joint ranges are unchanged. URDF has no armature field, so armature is listed here only.

| Joint | Motor | Effort | Velocity | Damping | Friction | Armature |
|---|---|---|---|---|---|---|
| `joint1` | GF6248_10 | 95 N·m | 3.979 rad/s | 0.0645 N·m·s/rad | 1.073 N·m | 0.149 kg·m² |
| `joint2` | GF6248_10 | 95 N·m | 3.979 rad/s | 0.0645 N·m·s/rad | 1.073 N·m | 0.149 kg·m² |
| `joint3` | GF4340_10 | 23.5 N·m | 4.503 rad/s | 0.0316 N·m·s/rad | 0.673 N·m | 0.0272 kg·m² |
| `joint4` | GF4340_10 | 23.5 N·m | 4.503 rad/s | 0.0316 N·m·s/rad | 0.673 N·m | 0.0272 kg·m² |
| `joint5` | GF4310_10 | 7 N·m | 18.01 rad/s | 0.00308 N·m·s/rad | 0.0657 N·m | 0.00168 kg·m² |
| `joint6` | GF4310_10 | 7 N·m | 18.01 rad/s | 0.00308 N·m·s/rad | 0.0657 N·m | 0.00168 kg·m² |
| `joint7` | GF4310_10, n = 136.9 rad/m | 958.1 N | 0.1316 m/s | 57.7 N·s/m | 8.993 N | 31.47 kg |
| `joint8` | follows `joint7` | 958.1 N | 0.1316 m/s | 0 N·s/m | 0 N | 0 kg |

Source and limits:

- One unit per motor type, measured as a bare motor at the output side: the GF4340_10 and GF4310_10 on 2026-11-04, the
  GF6248_10 on 2026-08-24.
- Effort is the datasheet peak torque and velocity the datasheet rated speed. The driver's TMAX/VMAX registers are
  encoding ranges, not joint limits.
- `GF6248_10` is the driver's `DM6248` (gear ratio 48), `GF4340_10` its `DM4340` (ratio 40), `GF4310_10` its
  `DM4310` (ratio 10).
- The fingers are `linear_4310`'s. The leader takes the gripper motor's values through n = d(motor angle)/d(finger
  displacement), as in [its README](../../../gripper/linear_4310/README.md); the follower moves through the coupling, so
  the leader carries all of the dynamics.
- At runtime `get_yam_robot`'s `limit_gripper_force` caps the grip at 50 N per finger, which is 100 N of leader effort
  in the table above.
