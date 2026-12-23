# YAM Arm Physical Properties

This document records the physical and kinematic properties of the six-DOF YAM arm from [`yam.urdf`](yam.urdf). The corresponding arm-only MuJoCo model is [`yam.xml`](yam.xml).

## Scope and conventions

- The physical arm consists of `base` and `link1` through `link5`, connected by `joint1` through `joint6`.
- The child of `joint6` is named `gripper` in both the URDF and the arm-only MJCF. It is the end-effector mount frame, not a physical arm link: the MJCF body carries only a placeholder inertial, and the selected gripper model is merged into it at runtime.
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
| Physical arm mass, excluding gripper and tips | 4.291977 kg |
| Sum of parent-to-child translation norms | 0.8072687304 m |

## Link mass and inertial frames

The COM position and inertial-frame RPY are relative to the corresponding link frame.

| Link | Mass (kg) | COM xyz (m) | Inertial-frame RPY (rad) |
| --- | ---: | --- | --- |
| `base` | 0.873654 | `0 0 0.024768` | `0 π/2 π` |
| `link1` | 0.101218 | `-0.0233636 -0.00172503 -0.00727828` | `0 0 0` |
| `link2` | 1.46908 | `0.000134495 -0.0331253 0.129165` | `0 0 0` |
| `link3` | 0.982553 | `-0.0556042 -0.0340514 -0.135083` | `0 0 0` |
| `link4` | 0.462165 | `-0.0550959 0.032726 -0.0575534` | `0 0 0` |
| `link5` | 0.403307 | `0.0375847 0 -0.000825911` | `0 0 0` |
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
| `base` | 0.00157059 | 0.000678307 | 0.00169404 | 0 | 0 | 0 |
| `link1` | 0.000114689 | 4.76603e-05 | 0.000125996 | 0 | 0 | 0 |
| `link2` | 0.0146686 | 0.014599 | 0.000800089 | 0 | 0 | 0 |
| `link3` | 0.00758945 | 0.00763097 | 0.000937606 | 0 | -0.00064069 | 0 |
| `link4` | 0.000473594 | 0.000764022 | 0.000604492 | 0 | -0.000238801 | 0 |
| `link5` | 0.000184284 | 0.000219791 | 0.000181053 | 0 | 0 | 0 |

## Joint frames, axes, ranges, and link lengths

The origin is the joint frame relative to its parent link. At zero joint displacement, the joint frame coincides with the child link frame.

| Joint | Parent → child | Origin xyz (m) | Origin RPY (rad) | Axis | Range (rad) | Range (deg) | Link length (m) |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| `joint1` | `base → link1` | `0 0 0.068` | `0 π/2 π` | `-1 0 0` | `[-5π/6, π]` | `[-150, 180]` | 0.0680000000 |
| `joint2` | `link1 → link2` | `-0.0455 -0.0339 -0.02` | `0 0 -π` | `0 1 0` | `[0, 7π/6]` | `[0, 210]` | 0.0601619481 |
| `joint3` | `link2 → link3` | `0 -0.0688 0.264` | `0 0 -π` | `0 1 0` | `[0, π]` | `[0, 180]` | 0.2728175947 |
| `joint4` | `link3 → link4` | `-0.0600003 -0.0688 -0.244999` | `0 0 0` | `0 1 0` | `[-1.69297, π/2]` | `[-97, 90]` | 0.2614536020 |
| `joint5` | `link4 → link5` | `-0.0405003 0.0338995 -0.0739989` | `0 0 0` | `1 0 0` | `[-π/2, π/2]` | `[-90, 90]` | 0.0909136271 |
| `joint6` | `link5 → gripper` | `0.0404996 0 -0.0356` | `π 0 π/2` | `0 0 1` | `[-2π/3, 2π/3]` | `[-120, 120]` | 0.0539219584 |

## Global link and joint frames at home

The base frame is the world/TF root. Each `jointN` frame coincides with its corresponding `linkN` frame at home. The global RPY values below use the canonical extraction with pitch in `[-π/2, π/2]`. The final column gives each joint's rotation axis expressed in the world frame at home — the local `Axis` from the previous table carried through that frame's global orientation; `base` is fixed and has no joint.

| Link / coincident joint frame | Global xyz (m) | Global RPY (rad) | Joint axis, world frame |
| --- | --- | --- | --- |
| `base` | `0 0 0` | `0 0 0` | — |
| `link1 / joint1` | `0 0 0.068` | `π π/2 0` | `0 0 1` |
| `link2 / joint2` | `0.0199995838252 0.0339001469261 0.113500073464` | `-2.51597890471 -π/2 2.51598257791` | `0 1 0` |
| `link3 / joint3` | `-0.243999910734 -0.0349017925241 0.113499286305` | `2.17621409311 π/2 -0.965374887285` | `0 -1 0` |
| `link4 / joint4` | `0.000998363430751 0.0339003257669 0.173500121101` | `2.17621410583 π/2 -0.965374874569` | `0 -1 0` |
| `link5 / joint5` | `0.0749973636997 0 0.214000872824` | `2.17621410578 π/2 -0.965374874617` | `0 0 -1` |
| `gripper / joint6` | `0.110597512463 0 0.173501403591` | `-π/2 0 -π/2` | `1 0 0` |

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
| 1 | `0` | `0.1135` | `0.02` | `-π/2` |
| 2 | `-π` | `0` | `0.264` | `-π` |
| 3 | `-2.901418` | `0` | `0.252239` | `0` |
| 4 | `-0.240173` | `0` | `0.073999` | `π/2` |
| 5 | `π/2` | `0` | `0` | `π/2` |
| 6 | `0` | `0.0356` | `0` | `0` |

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
| `joint2` | `0 1 0` | `-0.1135 0 0.02` |
| `joint3` | `0 -1 0` | `0.113499 0 0.244` |
| `joint4` | `0 -1 0` | `0.1735 0 -0.000999` |
| `joint5` | `0 0 -1` | `0 0.074998 0` |
| `joint6` | `1 0 0` | `0 0.173501 0` |

Home configuration `M` (end-effector pose at zero joints), as a 4×4 homogeneous
transform in the base frame:

```text
[ +0.000000  +0.000000  +1.000000  +0.110598 ]
[ -1.000000  +0.000000  +0.000000  +0.000000 ]
[ +0.000000  -1.000000  +0.000000  +0.173501 ]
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
| `joint1` | `0 -1 0` | `-0.110598 0 0` |
| `joint2` | `-1 0 0` | `0 0.090598 0.060001` |
| `joint3` | `1 0 0` | `0 -0.354598 -0.060001` |
| `joint4` | `1 0 0` | `0 -0.109599 0` |
| `joint5` | `0 1 0` | `0.0356 0 0` |
| `joint6` | `0 0 1` | `0 0 0` |

## Joint limits and dynamics

Effort and velocity of each `<limit>` and the `<dynamics>` in `yam.urdf`, from
[`motor_params.yml`](../../../motor_params.yml) (sim-ready model requirements); `test_joint_dynamics.py` holds the URDF and this table to
it. The joint ranges are unchanged. URDF has no armature field, so armature is listed here only.

| Joint | Motor | Effort | Velocity | Damping | Friction | Armature |
|---|---|---|---|---|---|---|
| `joint1` | GF4340_10 | 23.5 N·m | 4.503 rad/s | 0.0316 N·m·s/rad | 0.673 N·m | 0.0272 kg·m² |
| `joint2` | GF4340_10 | 23.5 N·m | 4.503 rad/s | 0.0316 N·m·s/rad | 0.673 N·m | 0.0272 kg·m² |
| `joint3` | GF4340_10 | 23.5 N·m | 4.503 rad/s | 0.0316 N·m·s/rad | 0.673 N·m | 0.0272 kg·m² |
| `joint4` | GF4310_10 | 7 N·m | 18.01 rad/s | 0.00308 N·m·s/rad | 0.0657 N·m | 0.00168 kg·m² |
| `joint5` | GF4310_10 | 7 N·m | 18.01 rad/s | 0.00308 N·m·s/rad | 0.0657 N·m | 0.00168 kg·m² |
| `joint6` | GF4310_10 | 7 N·m | 18.01 rad/s | 0.00308 N·m·s/rad | 0.0657 N·m | 0.00168 kg·m² |
| `joint7` | GF4310_10, n = 136.9 rad/m | 958.1 N | 0.1316 m/s | 57.7 N·s/m | 8.993 N | 31.47 kg |
| `joint8` | follows `joint7` | 958.1 N | 0.1316 m/s | 0 N·s/m | 0 N | 0 kg |

Source and limits:

- One unit per motor type, measured 2026-11-04 as a bare motor at the output side.
- Effort is the datasheet peak torque and velocity the datasheet rated speed. The driver's TMAX/VMAX registers are
  encoding ranges, not joint limits.
- `GF4340_10` is the driver's `DM4340` (gear ratio 40), `GF4310_10` its `DM4310` (ratio 10).
- The leader finger takes the gripper motor's values through n = d(motor angle)/d(finger displacement): effort·n,
  velocity/n, friction·n, damping·n², armature·n². This assumes a lossless transmission and leaves out the mechanism's
  own friction. The follower finger moves through the coupling, so the leader carries all of the dynamics.
- `linear_4310`'s transmission is linear: n = motor_stroke / (gripper_stroke / 2), from the limiter block of
  `i2rt/robots/config/linear_4310.yml`.
- At runtime `get_yam_robot`'s `limit_gripper_force` caps the grip at 50 N per finger, which is 100 N of leader effort
  in the table above.
