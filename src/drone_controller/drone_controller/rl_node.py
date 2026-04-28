import rclpy
from rclpy.node import Node
import numpy as np
import torch

from std_msgs.msg import Float32MultiArray
from geometry_msgs.msg import PoseStamped

# import your trained PPO model
from model import DroneActorCritic


class RLNode(Node):
    def __init__(self):
        super().__init__("rl_node")

        # =====================================
        # Load trained best model
        # =====================================

        self.device = torch.device("cpu")

        self.num_rays = 16
        self.state_dim = 12
        self.action_dim = 4

        self.model = DroneActorCritic(
            num_rays=self.num_rays,
            state_dim=self.state_dim,
            action_dim=self.action_dim,
        ).to(self.device)

        # IMPORTANT:
        # use best model only
        self.model.load_state_dict(
            torch.load(
                "best_policy.pth",
                map_location=self.device
            )
        )

        self.model.eval()

        self.get_logger().info(
            "Best PPO policy loaded successfully"
        )

        # =====================================
        # Current drone state
        # =====================================

        self.position = np.zeros(3)
        self.yaw = 0.0

        # placeholder simulated depth rays
        self.depth = np.ones(
            self.num_rays,
            dtype=np.float32
        )

        # =====================================
        # Subscribers
        # =====================================

        self.create_subscription(
            PoseStamped,
            "/drone/pose",
            self.pose_callback,
            10
        )

        # =====================================
        # Publisher
        # =====================================

        # publish:
        # [x_d, y_d, z_d, yaw_d]
        self.target_pub = self.create_publisher(
            Float32MultiArray,
            "/rl_target",
            10
        )

        # inference loop
        self.timer = self.create_timer(
            0.1,   # 10 Hz
            self.inference_loop
        )

        self.get_logger().info(
            "RL Node Started"
        )

    # =====================================
    # Pose callback
    # =====================================

    def pose_callback(self, msg):
        self.position[0] = msg.pose.position.x
        self.position[1] = msg.pose.position.y
        self.position[2] = msg.pose.position.z

        # placeholder:
        # later quaternion → yaw
        self.yaw = 0.0

    # =====================================
    # Build observation
    # =====================================

    def build_observation(self):
        norm_pos = np.clip(
            self.position / 20.0,
            -1.0,
            1.0
        )

        velocity = np.zeros(3)

        yaw_vec = np.array([
            np.cos(self.yaw),
            np.sin(self.yaw),
            0.0
        ])

        # placeholder goal direction
        goal_dir = np.array([
            1.0,
            0.0,
            0.0
        ])

        state = np.concatenate([
            norm_pos,
            velocity,
            yaw_vec,
            goal_dir,
        ]).astype(np.float32)

        return self.depth, state

    # =====================================
    # Main RL inference loop
    # =====================================

    def inference_loop(self):
        depth, state = self.build_observation()

        depth_t = torch.tensor(
            depth,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        state_t = torch.tensor(
            state,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            action = self.model.act(
                depth_t,
                state_t
            )

        action = action.squeeze(0).cpu().numpy()

        # =================================
        # Convert action → target waypoint
        # =================================

        # action:
        # [ax, ay, az, yaw_rate]

        target_position = self.position + np.array([
            action[0] * 2.0,
            action[1] * 2.0,
            action[2] * 1.0,
        ])

        target_yaw = self.yaw + (
            action[3] * 0.3
        )

        # =================================
        # Publish target
        # =================================

        msg = Float32MultiArray()
        msg.data = [
            float(target_position[0]),
            float(target_position[1]),
            float(target_position[2]),
            float(target_yaw),
        ]

        self.target_pub.publish(msg)

        self.get_logger().info(
            f"Target → "
            f"X={target_position[0]:.2f} "
            f"Y={target_position[1]:.2f} "
            f"Z={target_position[2]:.2f} "
            f"Yaw={target_yaw:.2f}"
        )


def main(args=None):
    rclpy.init(args=args)

    node = RLNode()

    rclpy.spin(node)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()