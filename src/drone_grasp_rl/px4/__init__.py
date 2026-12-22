# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PX4 SITL connection for evaluating policies against a real flight stack (not used in training).

Ported from the data collection repo (``data_collection_ur5_gripper``, ``isaacsim/scripts/px4_*.py``,
``drone_cmd.py``, ``rc_input.py``, ``drone_rc.py``), which in turn follows the Pegasus Simulator PX4 backend
(BSD-3-Clause). PX4-Autopilot itself is built outside this repository; see ``INSTALL.md`` ("PX4 SITL").

- :mod:`.launcher`: find the PX4 build and start one PX4 process per drone
- :mod:`.sensors`: virtual IMU, barometer, magnetometer and motion capture sent to PX4
- :mod:`.bridge`: lockstep MAVLink link to the simulator port (sensors out, motor commands in)
- :mod:`.commander`: offboard link (position setpoints, arm, mode, manual sticks) and the command port of
  ``scripts/drone_cmd.py``
- :mod:`.twin`: stand-in quadrotor PX4 flies after a motor stop and through resets (no jumps for EKF2)
- :mod:`.rc`: Radiolink transmitter input over a Raspberry Pi Pico (optional)

``pymavlink`` comes with the ``px4`` extra: ``uv sync --locked --extra isaacsim --extra px4``.
"""
