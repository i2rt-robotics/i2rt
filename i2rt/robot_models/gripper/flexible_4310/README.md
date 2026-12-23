# `flexible_4310` gripper

## Joint limits and dynamics

Effort and velocity of each `<limit>` and the `<dynamics>` in `flexible_4310.urdf`, from
[`motor_params.yml`](../../motor_params.yml) (sim-ready model requirements); `test_joint_dynamics.py` holds the URDF and this table to
it. The joint ranges are unchanged. URDF has no armature field, so armature is listed here only.

| Joint | Motor | Effort | Velocity | Damping | Friction | Armature |
|---|---|---|---|---|---|---|
| `tip1` | GF4310_10, n = 138.3 rad/m | 968.2 N | 0.1302 m/s | 58.92 N·s/m | 9.087 N | 32.14 kg |
| `tip2` | follows `tip1` | 968.2 N | 0.1302 m/s | 0 N·s/m | 0 N | 0 kg |

Source and limits:

- One unit per motor type, measured 2026-11-04 as a bare motor at the output side.
- Effort is the datasheet peak torque and velocity the datasheet rated speed. The driver's TMAX/VMAX registers are
  encoding ranges, not joint limits.
- The leader finger takes the gripper motor's values through n = d(motor angle)/d(finger displacement): effort·n,
  velocity/n, friction·n, damping·n², armature·n². This assumes a lossless transmission and leaves out the mechanism's
  own friction. The follower finger moves through the coupling, so the leader carries all of the dynamics.
- `flexible_4310`'s transmission is linear: n = motor_stroke / (gripper_stroke / 2), from the limiter block of
  `i2rt/robots/config/flexible_4310.yml`.
- At runtime `get_yam_robot`'s `limit_gripper_force` caps the grip at 50 N per finger, which is 100 N of leader effort
  in the table above.
