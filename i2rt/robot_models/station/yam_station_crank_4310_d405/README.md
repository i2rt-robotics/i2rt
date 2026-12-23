# YAM station camera extrinsics (`yam_station_crank_4310_d405`)

Two YAM v1 arms with crank_4310 grippers and wrist-mounted Intel RealSense D405 cameras, plus a
third D405 mounted overhead on the gantry crossbar. `yam_station_crank_4310_d405.urdf` and the MJCF
generated from it carry every transform below at full precision. The `linear_4310` counterpart is
[`../yam_station_linear_4310_d405/`](../yam_station_linear_4310_d405/README.md).

`{side}_gripper` is the flange, i.e. the `joint6` output frame. `tcp_left` / `tcp_right` are the
tool-centre frames, copied from `crank_4310`'s `grasp_site`: the flange's own axes — the passive-XMI tool frame —
carried out to the centre of the two claw points — 146.764 mm along the flange's +Z and 44.591 mm
off its axis. That lateral offset is the geometry rather than an error: each claw tapers to a point
near one end of its jaw, so the two points meet well off the flange axis, and unlike the linear
station's this transform is gripper-specific. It is measured from the tip meshes and holds at every
opening, because the claws slide transversely. Sites are a MuJoCo concept, so these live in the
MJCF only.
`{side}_camera` and `top_camera` are the optical frames. Each is also the frame of its camera assembly's merged mesh (one STL per
assembly in [`../assets/`](../assets/), baked from the CAD parts): the mesh sits at identity in the
body, so "where the geometry is" and "where the camera is" are the same frame, with nothing to
compose between them.

## Conventions

- Orientations are quaternions `(w, x, y, z)`, translations are metres. The URDF stores the same
  transforms as `rpy` with `R = Rz(yaw) · Ry(pitch) · Rx(roll)`; read it there if you need Euler.
- **Every camera frame's +Z is its optical axis** (ROS/OpenCV: +X right, +Y down, +Z forward).
- Values are rounded to 3 decimals (1 mm) with trailing zeros dropped, *except* where a rounded
  digit would misrepresent the geometry — see the flange→camera table. The URDF and MJCF carry full
  precision — read them if you need more digits. Each camera is one link there, so every transform
  below is a single `<origin>` you can read straight off, not a chain to compose.
  Renormalize any quaternion copied from here; rounding leaves them up to 5e-4 off unit length.
- Every rotation here is a whole number of degrees (30°, 40°, ±90°, 180°). Each committed `<origin>`
  carries their composition at full precision, and because the CAD export wrote every factor as a
  6-significant-figure `rpy` constant (`0.523599`, `0.698132`, `1.5708`, `3.14159`), the committed
  transforms sit ≤1.5 arcsec from exact.

## `left_base` → `top_camera`

| | |
| --- | --- |
| `xyz` | `-0.166  -0.305  0.954` |
| `quat (w,x,y,z)` | `0.183  -0.683  0.683  -0.183` |

The optical axis sits 60° below horizontal aimed forward (+X) and meets the base plane at
`(0.384, -0.305, 0)` — `0.384` m in front of the arms, exactly on the midline between them.
A quick sanity check when calibrating against this model.

The arm-to-arm offset and the right-arm equivalent:

| Transform | `xyz` | `quat (w,x,y,z)` |
| --- | --- | --- |
| `left_base` → `right_base` | `0  -0.61  0` | `1  0  0  0` |
| `right_base` → `top_camera` | `-0.166  0.305  0.954` | `0.183  -0.683  0.683  -0.183` |

The camera sits on the arms' midline, so the two rows above are exact mirrors in `y`. All three rows
are identical to the linear station's — the top camera is shared verbatim, mesh included.

## Flange → wrist camera (`{side}_gripper` → `{side}_camera`)

**This is the only extrinsic that differs from the linear station.** It is identical for both arms —
the two mounts have byte-identical origins in the URDF, so one table serves both:

| | |
| --- | --- |
| `xyz` | `0.0017  -0.08  0.066` |
| `quat (w,x,y,z)` | `-0.906  0.423  0  0` |

`x` is quoted at its full `0.0017`, not rounded to `0.002`: that 0.3 mm is 18% of the value, and it is
the whole reason the optical ray misses the gripper axis rather than crossing it (below). The linear
station's `x` is `-7.7e-08`, so 3 decimals cost it nothing.

The optical axis is canted **50°** off the flange's +Z approach axis, tilted back toward the gripper
centreline. The ray leaves the camera 80 mm above and 66 mm ahead of the flange and passes **within
1.700 mm** of the gripper axis, at its closest at `z = +0.1329`. It never actually meets the axis:
the camera sits at `x = +0.0017` and its optical axis has an exactly zero `x` component, so the ray
stays in the plane `x = +0.0017`. The tool centre is 18.1 mm off that ray, because `tcp_{side}` sits
44.6 mm off the flange axis out at the claw points while the ray tracks the axis itself.

The two cant angles are now read straight off the mounts: in the flange's own frame the D405 sits at
`Rx(-50°)` here against `Rx(-25°)` on the linear mount, so each cant *is* its mount rotation. Aiming at the
fingers more nearly than 35 mm past them is the practical difference between the two wrist views.

The wrist camera hangs off `joint6`'s output by a fixed joint, so this transform holds at
every arm configuration. Because both arms carry the same mount and the same base orientation, it is
also side-independent; only the base→top-camera extrinsics differ between arms.

## Joint limits and dynamics

Effort and velocity of each `<limit>` and the `<dynamics>` in `yam_station_crank_4310_d405.urdf`, from
[`motor_params.yml`](../../motor_params.yml) (sim-ready model requirements); `test_joint_dynamics.py` holds the URDF and this table to
it. The joint ranges are unchanged. URDF has no armature field, so armature is listed here only. Both arms carry the same values; `{side}` is `left` or `right`.

| Joint | Motor | Effort | Velocity | Damping | Friction | Armature |
|---|---|---|---|---|---|---|
| `{side}_joint1` | GF4340_10 | 23.5 N·m | 4.503 rad/s | 0.0316 N·m·s/rad | 0.673 N·m | 0.0272 kg·m² |
| `{side}_joint2` | GF4340_10 | 23.5 N·m | 4.503 rad/s | 0.0316 N·m·s/rad | 0.673 N·m | 0.0272 kg·m² |
| `{side}_joint3` | GF4340_10 | 23.5 N·m | 4.503 rad/s | 0.0316 N·m·s/rad | 0.673 N·m | 0.0272 kg·m² |
| `{side}_joint4` | GF4310_10 | 7 N·m | 18.01 rad/s | 0.00308 N·m·s/rad | 0.0657 N·m | 0.00168 kg·m² |
| `{side}_joint5` | GF4310_10 | 7 N·m | 18.01 rad/s | 0.00308 N·m·s/rad | 0.0657 N·m | 0.00168 kg·m² |
| `{side}_joint6` | GF4310_10 | 7 N·m | 18.01 rad/s | 0.00308 N·m·s/rad | 0.0657 N·m | 0.00168 kg·m² |
| `{side}_joint7` | GF4310_10, n = 55.64 rad/m | 389.5 N | 0.3237 m/s | 9.534 N·s/m | 3.655 N | 5.2 kg |
| `{side}_joint8` | follows `{side}_joint7` | 389.5 N | 0.3237 m/s | 0 N·s/m | 0 N | 0 kg |

Source and limits:

- One unit per motor type, measured 2026-11-04 as a bare motor at the output side.
- Effort is the datasheet peak torque and velocity the datasheet rated speed. The driver's TMAX/VMAX registers are
  encoding ranges, not joint limits.
- `GF4340_10` is the driver's `DM4340` (gear ratio 40), `GF4310_10` its `DM4310` (ratio 10).
- The leader finger takes the gripper motor's values through n = d(motor angle)/d(finger displacement): effort·n,
  velocity/n, friction·n, damping·n², armature·n². This assumes a lossless transmission and leaves out the mechanism's
  own friction. The follower finger moves through the coupling, so the leader carries all of the dynamics.
- `crank_4310`'s transmission is a crank: finger x = r (cos θc − cos θ), with
  r = gripper_stroke / (2 (cos θc − cos θo)) from the limiter block of `i2rt/robots/config/crank_4310.yml`, so
  n = 1 / (r sin θ). The values are for mid-stroke (θ = 90°); n rises to about 400 rad/m at the closed end.
- At runtime `get_yam_robot`'s `limit_gripper_force` caps the grip at 25 N per finger, which is 50 N of leader effort
  in the table above.
