import rclpy
from rclpy.node import Node
import numpy as np

from geometry_msgs.msg import PoseStamped, TwistStamped
from std_msgs.msg import Float32MultiArray


class TiltPrioritizedController(Node):
    def __init__(self):
        super().__init__("controller_node")

        # =====================================
        # Gains (from research-paper logic)
        # =====================================

        self.kpx = 2.0
        self.kdx = 1.5

        self.kpy = 2.0
        self.kdy = 1.5

        self.kpz = 3.0
        self.kdz = 2.0

        self.kR13 = 4.0
        self.kR23 = 4.0

        self.kpsi = 2.0

        self.g = 9.81

        # yaw modulation thresholds
        self.d_min = 0.5
        self.d_max = 2.0

        # =====================================
        # State holders
        # =====================================

        self.position = np.zeros(3)
        self.velocity = np.zeros(3)

        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0

        # Desired state from RL node
        self.target_position = np.array([
            5.0, 5.0, 2.0
        ])

        self.target_yaw = 0.0

        # =====================================
        # Subscribers
        # =====================================

        self.create_subscription(
            PoseStamped,
            "/drone/pose",
            self.pose_callback,
            10
        )

        self.create_subscription(
            TwistStamped,
            "/drone/velocity",
            self.velocity_callback,
            10
        )

        # RL publishes:
        # [x_d, y_d, z_d, yaw_d]
        self.create_subscription(
            Float32MultiArray,
            "/rl_target",
            self.rl_target_callback,
            10
        )

        # =====================================
        # Publisher
        # =====================================

        # Publish:
        # [thrust, p_rate, q_rate, r_rate]
        self.control_pub = self.create_publisher(
            Float32MultiArray,
            "/offboard_control",
            10
        )

        # 50 Hz loop
        self.timer = self.create_timer(
            0.02,
            self.control_loop
        )

        self.get_logger().info(
            "Tilt Prioritized Controller Started"
        )

    # =====================================
    # Callbacks
    # =====================================

    def pose_callback(self, msg):
        self.position[0] = msg.pose.position.x
        self.position[1] = msg.pose.position.y
        self.position[2] = msg.pose.position.z

        # Placeholder:
        # later replace with quaternion → euler
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0

    def velocity_callback(self, msg):
        self.velocity[0] = msg.twist.linear.x
        self.velocity[1] = msg.twist.linear.y
        self.velocity[2] = msg.twist.linear.z

    def rl_target_callback(self, msg):
        data = msg.data

        self.target_position = np.array([
            data[0],
            data[1],
            data[2]
        ])

        self.target_yaw = data[3]

    # =====================================
    # Equation (28)
    # yaw modulation alpha_psi
    # =====================================

    def compute_alpha_psi(self, pos_error_norm):
        if pos_error_norm <= self.d_min:
            return 1.0

        elif pos_error_norm >= self.d_max:
            return 0.0

        else:
            return 1.0 - (
                (pos_error_norm - self.d_min)
                / (self.d_max - self.d_min)
            )

    # =====================================
    # Main control loop
    # =====================================

    def control_loop(self):
        # ---------------------------------
        # Position error
        # ---------------------------------

        error = self.target_position - self.position
        vel_error = -self.velocity

        ex, ey, ez = error
        evx, evy, evz = vel_error

        # =================================
        # Resolution 1
        # Position controller
        # =================================

        nu_x = (
            self.kpx * ex
            + self.kdx * evx
        )

        nu_y = (
            self.kpy * ey
            + self.kdy * evy
        )

        nu_z = (
            self.kpz * ez
            + self.kdz * evz
        )

        # =================================
        # Resolution 2
        # Thrust controller
        # Eq. (7)
        # =================================

        cphi = np.cos(self.roll)
        ctheta = np.cos(self.pitch)

        thrust = (
            (nu_z + self.g)
            / max(cphi * ctheta, 0.1)
        )

        # =================================
        # Resolution 3
        # Tilt controller
        # simplified Eq. (22)
        # =================================

        R13_d = (
            (cphi * ctheta)
            / (nu_z + self.g + 1e-6)
        ) * nu_x

        R23_d = (
            (cphi * ctheta)
            / (nu_z + self.g + 1e-6)
        ) * nu_y

        p_rate = self.kR13 * R13_d
        q_rate = self.kR23 * R23_d

        # =================================
        # Resolution 4
        # Yaw prioritized controller
        # Eq. (27)
        # =================================

        yaw_error = (
            self.target_yaw - self.yaw
        )

        alpha_psi = self.compute_alpha_psi(
            np.linalg.norm(error)
        )

        r_rate = (
            alpha_psi
            * self.kpsi
            * yaw_error
        )

        # =================================
        # Publish command
        # =================================

        msg = Float32MultiArray()
        msg.data = [
            float(thrust),
            float(p_rate),
            float(q_rate),
            float(r_rate),
        ]

        self.control_pub.publish(msg)

        self.get_logger().info(
            f"T={thrust:.2f} | "
            f"P={p_rate:.2f} | "
            f"Q={q_rate:.2f} | "
            f"R={r_rate:.2f}"
        )


def main(args=None):
    rclpy.init(args=args)

    node = TiltPrioritizedController()

    rclpy.spin(node)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()