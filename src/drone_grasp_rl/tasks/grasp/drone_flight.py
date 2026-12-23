# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Flight values of the drones the task can fly, and :func:`use_drone` to fly one of them in a grasp env cfg with the
geometric controller (``DroneHoverControllerCfg``) or PX4 SITL (``DronePX4ControllerCfg``).

Mass, inertia, center of mass and rotor positions come from each drone's USD (``assets/drones.py``); the controllers
read them from the sim. What the USD does not hold is here: the rotor thrust model (PX4 SITL), the total thrust limit
(geometric controller) and the drag.

- Iris (0.75x): the Pegasus rotor values the task was built with (``assets/drones.py``).
- SPRY+ and Mavic 3: **estimates, not measured**. Per rotor ``F = k w^2`` and reaction torque ``c w^2`` from the static
  propeller coefficients (``k = C_T rho D^4 / (2 pi)^2``, ``c = C_P rho D^5 / (2 pi)^3``; typical static values for
  these propeller sizes, not measured for these propellers), and the largest rotor speed from an assumed
  thrust-to-weight ratio (no motor or battery data). The drag and motor time constants are the Iris ones (unknown).
  Replace them when thrust stand or flight log data exist.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from drone_grasp_rl.assets import drones as d
from drone_grasp_rl.assets import mavic3, spry_plus

from .mdp.drone_px4 import DronePX4ControllerCfg

AIR_DENSITY = 1.225
"""[kg/m^3] sea level, 15 deg C."""
GRAVITY = 9.81
NUM_ROTORS = 4


@dataclass(frozen=True)
class DroneFlight:
    """Flight values of one drone (quadrotor, PX4 quad-x rotor order in its USD)."""

    usd_path: str | None
    """Drone USD; None keeps the task's (the Iris, one USD per physics backend)."""
    mass: float
    """[kg] total mass of the USD (for the printed checks; the controllers read the sim)."""
    rotor_constant: float
    """Thrust per rotor ``k w^2`` [N/(rad/s)^2]."""
    rolling_moment_coefficient: float
    """Reaction torque per rotor ``c w^2`` [N m/(rad/s)^2]."""
    max_rotor_velocity: float
    """[rad/s] rotor speed at full motor command."""
    linear_drag: tuple[float, float, float] = d.LINEAR_DRAG
    """Body-frame linear drag [N s/m]."""
    motor_tau_up: float = 0.0125
    motor_tau_down: float = 0.025
    """Rotor speed time constants [s] (PX4 Gazebo motor model defaults)."""
    idle_rotor_velocity: float = 100.0
    """[rad/s] rotor speed at zero motor command while armed (PX4 SITL motor map)."""
    px4_hover_thrust: bool = True
    """Give PX4 the drone's true hover command (``MPC_THR_HOVER`` = :attr:`hover_command`), as one sets it for a real
    airframe. Off for the Iris: its PX4 results were taken with PX4's default 0.5 (true 0.379). With the default a
    drone that needs more than 0.5 never lifts off (the takeoff waits for the thrust to reach the weight).

    Also turns PX4's takeoff thrust ramp off (``MPC_TKO_RAMP_T`` 0): the ramp starts with a downward velocity setpoint,
    and while the drone is held (``DronePX4ControllerCfg.takeoff_lift`` below the target) the velocity integrator
    winds down to 71 % of the hover thrust; the 5 cm setpoint above then lifts it by only 1 % a second, so the true
    hover thrust was reached after 30-40 s (the Iris needs 76 % of PX4's 0.5 and was released after 6 s)."""
    px4_yawrate_max: float | None = 30.0
    """[deg/s] PX4 yaw rate limit (``MC_YAWRATE_MAX``; ``None``: PX4's 200). A rotor reaction torque of about 1 % of
    the thrust per meter (SPRY+, Mavic 3; the Pegasus Iris has 12 %) needs large motor differences to yaw: a 25 deg
    yaw step (a reset after the pilot turned the drone) drove the motors to 0.1 / 0.98, and since thrust grows with
    the square of the rotor speed the drone rose 15-20 cm (drone_knocked, check_px4_rc.py R5). 30 deg/s is also the
    transmitter's yaw rate at half stick."""

    @property
    def max_rotor_thrust(self) -> float:
        return self.rotor_constant * self.max_rotor_velocity**2

    @property
    def max_thrust(self) -> float:
        """[N] all rotors at full speed: the geometric controller's thrust limit."""
        return NUM_ROTORS * self.max_rotor_thrust

    @property
    def thrust_to_weight(self) -> float:
        return self.max_thrust / (self.mass * GRAVITY)

    @property
    def hover_command(self) -> float:
        """PX4 motor command that holds the weight (the true ``MPC_THR_HOVER``)."""
        w = math.sqrt(self.mass * GRAVITY / (NUM_ROTORS * self.rotor_constant))
        return (w - self.idle_rotor_velocity) / (self.max_rotor_velocity - self.idle_rotor_velocity)


def propeller_estimate(
    diameter: float, thrust_coefficient: float, power_coefficient: float, mass: float, thrust_to_weight: float
) -> dict:
    """Rotor values from static propeller coefficients (``C_T``, ``C_P``) and an assumed thrust-to-weight ratio."""
    k = thrust_coefficient * AIR_DENSITY * diameter**4 / (2.0 * math.pi) ** 2
    c = power_coefficient * AIR_DENSITY * diameter**5 / (2.0 * math.pi) ** 3
    w = math.sqrt(thrust_to_weight * mass * GRAVITY / (NUM_ROTORS * k))
    return {"rotor_constant": k, "rolling_moment_coefficient": c, "max_rotor_velocity": w}


DRONE_FLIGHT: dict[str, DroneFlight] = {
    "iris": DroneFlight(
        usd_path=None,
        mass=d.DRONE_MASS,
        rotor_constant=d.ROTOR_CONSTANT,
        rolling_moment_coefficient=d.ROLLING_MOMENT_COEFFICIENT,
        max_rotor_velocity=d.MAX_ROTOR_VELOCITY,
        px4_hover_thrust=False,
        px4_yawrate_max=None,
    ),
    # DALPROP 6045 (6 inch, 4.5 inch pitch; assets/spry_plus.py): C_T 0.11, C_P 0.045. Thrust-to-weight 2.5 assumed
    # (a sporty waterproof quad): 4.65 N per rotor at 1589 rad/s (15200 rpm), hover at 1005 rad/s
    "spry_plus": DroneFlight(
        usd_path=str(d.SPRY_PLUS_USD_PATH),
        mass=d.SPRY_PLUS_MASS,
        **propeller_estimate(2.0 * spry_plus.PROP_RADIUS / 1000.0, 0.11, 0.045, d.SPRY_PLUS_MASS, 2.5),
    ),
    # DJI 9453F (9.4 inch; assets/mavic3.py): C_T 0.10, C_P 0.040. Thrust-to-weight 2.0 assumed (a long-endurance
    # camera drone): 4.39 N per rotor at 658 rad/s (6300 rpm), hover at 466 rad/s (4450 rpm)
    "mavic3": DroneFlight(
        usd_path=str(d.mavic3_usd_path()),
        mass=d.MAVIC3_MASS,
        **propeller_estimate(2.0 * mavic3.PROP_RADIUS / 1000.0, 0.10, 0.040, d.MAVIC3_MASS, 2.0),
    ),
}
"""Flight values per drone name."""


def use_drone(env_cfg, name: str) -> DroneFlight:
    """Fly drone ``name`` in a grasp env cfg: its USD and the flight values of its controller (``drone_hover``).

    For PX4 SITL call it after ``px4_controller_from`` (it sets the rotor model there as well). Only the flight is
    covered: grasp-specific values (grasp width, judge, drone targets) stay the task's.
    """
    if name not in DRONE_FLIGHT:
        raise ValueError(f"unknown drone '{name}', expected one of {sorted(DRONE_FLIGHT)}")
    f = DRONE_FLIGHT[name]
    if f.usd_path is not None:
        env_cfg.scene.drone.spawn.usd_path = f.usd_path
    ctrl = env_cfg.actions.drone_hover
    ctrl.max_thrust = f.max_thrust
    ctrl.linear_drag = f.linear_drag
    if isinstance(ctrl, DronePX4ControllerCfg):
        ctrl.rotor_constant = f.rotor_constant
        ctrl.rolling_moment_coefficient = f.rolling_moment_coefficient
        ctrl.max_rotor_velocity = f.max_rotor_velocity
        ctrl.motor_tau_up, ctrl.motor_tau_down = f.motor_tau_up, f.motor_tau_down
        ctrl.input_offset = (0.0,)
        ctrl.input_scaling = (f.max_rotor_velocity - f.idle_rotor_velocity,)
        ctrl.zero_position_armed = (f.idle_rotor_velocity,)
        if f.px4_hover_thrust:
            ctrl.params = {"MPC_THR_HOVER": round(f.hover_command, 3), "MPC_TKO_RAMP_T": 0.0, **ctrl.params}
        if f.px4_yawrate_max is not None:
            ctrl.params = {"MC_YAWRATE_MAX": f.px4_yawrate_max, **ctrl.params}
    return f
