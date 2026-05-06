#!/usr/bin/env python3
"""
sine_gait.py  —  Open-loop trot gait demo for rp_quadruped.

Publishes joint positions directly to the ros2_control position controller.
No CHAMP required — useful for verifying joint control and as a visual demo.

Trot pattern:  LF + RH swing together (phase A)
               RF + LH swing together (phase B = A + π)

Joint order must match controllers.yaml:
  [LF_hip, LF_upper, LF_lower,
   RF_hip, RF_upper, RF_lower,
   LH_hip, LH_upper, LH_lower,
   RH_hip, RH_upper, RH_lower]
"""

import math
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray


class SineGait(Node):
    # ── Neutral standing pose (matches ros2_control initial_value) ──
    NEUTRAL_HIP_ROLL  =  0.00   # rad
    NEUTRAL_HIP_PITCH =  0.60   # rad
    NEUTRAL_KNEE      = -1.20   # rad

    # ── Gait amplitudes ─────────────────────────────────────────────
    HIP_PITCH_AMP = 0.20   # rad — forward/back swing
    KNEE_AMP      = 0.15   # rad — foot lift during swing
    HIP_ROLL_AMP  = 0.04   # rad — slight lateral shift

    # ── Timing ──────────────────────────────────────────────────────
    FREQ      = 0.8    # Hz — full gait cycle
    PUB_RATE  = 50.0   # Hz — command publish rate

    def __init__(self):
        super().__init__('sine_gait')

        self.pub = self.create_publisher(
            Float64MultiArray,
            '/joint_group_position_controller/commands',
            10
        )
        self.timer = self.create_timer(1.0 / self.PUB_RATE, self.tick)
        self.t0 = self.get_clock().now().nanoseconds * 1e-9

        self.get_logger().info(
            f'Sine gait running  freq={self.FREQ} Hz  '
            f'→ /joint_group_position_controller/commands'
        )

    def leg_joints(self, phase: float) -> list:
        """Return [hip_roll, hip_pitch, knee] for a leg at the given gait phase."""
        hip_roll  = self.HIP_ROLL_AMP  * math.sin(phase)
        hip_pitch = self.NEUTRAL_HIP_PITCH + self.HIP_PITCH_AMP * math.sin(phase)
        # Knee lifts only in the swing half (positive sin) — always stays negative
        knee      = self.NEUTRAL_KNEE - self.KNEE_AMP * max(0.0, math.sin(phase))
        return [hip_roll, hip_pitch, knee]

    def tick(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        t   = now - self.t0
        w   = 2.0 * math.pi * self.FREQ

        phase_a = w * t            # LF, RH
        phase_b = w * t + math.pi  # RF, LH  (half cycle offset → trot)

        msg = Float64MultiArray()
        msg.data = [
            *self.leg_joints(phase_a),   # LF
            *self.leg_joints(phase_b),   # RF
            *self.leg_joints(phase_b),   # LH  (LH mirrors RF in trot)
            *self.leg_joints(phase_a),   # RH  (RH mirrors LF in trot)
        ]
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = SineGait()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
