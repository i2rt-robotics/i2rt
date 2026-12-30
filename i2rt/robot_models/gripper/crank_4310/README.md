# `crank_4310` gripper

## Joint limits and dynamics

Effort and velocity of each `<limit>` and the `<dynamics>` in `crank_4310.urdf`, from
[`motor_params.yml`](../../motor_params.yml) (sim-ready model requirements); `test_joint_dynamics.py` holds the URDF and this table to
it. The joint ranges are unchanged. URDF has no armature field, so armature is listed here only.

| Joint | Motor | Effort | Velocity | Damping | Friction | Armature |
|---|---|---|---|---|---|---|
| `joint7` | GF4310_10, n = 41.58 rad/m | 291.1 N | 0.4331 m/s | 5.325 N·s/m | 2.732 N | 2.905 kg |
| `joint8` | follows `joint7` | 291.1 N | 0.4331 m/s | 0 N·s/m | 0 N | 0 kg |

Source and limits:

- One unit per motor type, measured 2026-11-04 as a bare motor at the output side.
- Effort is the datasheet peak torque and velocity the datasheet rated speed. The driver's TMAX/VMAX registers are
  encoding ranges, not joint limits.
- The leader finger takes the gripper motor's values through n = d(motor angle)/d(finger displacement): effort·n,
  velocity/n, friction·n, damping·n², armature·n². This assumes a lossless transmission and leaves out the mechanism's
  own friction. The follower finger moves through the coupling, so the leader carries all of the dynamics.
- `crank_4310`'s transmission is a crank: finger x = r (cos θc − cos θ), with
  r = gripper_stroke / (2 (cos θc − cos θo)) from the limiter block of `i2rt/robots/config/crank_4310.yml`, so
  n = 1 / (r sin θ). The values are for mid-stroke (θ = 90°); n rises to about 299 rad/m at the closed end.
- At runtime `get_yam_robot`'s `limit_gripper_force` caps the grip at 25 N per finger, which is 50 N of leader effort
  in the table above.
