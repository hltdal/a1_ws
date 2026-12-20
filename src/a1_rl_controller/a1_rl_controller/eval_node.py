"""
Unitree A1 RL Modelleri İçin ROS 2 Otomatik Değerlendirme Düğümü.

Kullanım örnekleri:
  # 1) Önce ilgili modeli başlatın (ör. ros2 launch a1_rl_controller a1_walk.launch.py)
  # 2) Ayrı terminalde değerlendiriciyi çalıştırın:
  ros2 run a1_rl_controller a1_eval --ros-args -p mode:=stand
  ros2 run a1_rl_controller a1_eval --ros-args -p mode:=walk -p cmd_vx:=0.5
  ros2 run a1_rl_controller a1_eval --ros-args -p mode:=omni -p auto_cmd:=true
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from scipy.spatial.transform import Rotation as R
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64
from tf2_msgs.msg import TFMessage

try:
    from ros_gz_interfaces.msg import Contacts

    HAS_CONTACTS_MSG = True
except ImportError:
    Contacts = None
    HAS_CONTACTS_MSG = False

from a1_rl_controller.eval_metrics import (
    Sample,
    compute_raw_metrics,
    format_terminal_summary,
    save_evaluation,
    score_model,
)


# Omni modu için standartlaştırılmış tekrarlanabilir test parkuru:
# (süre_sn, cmd_vx, cmd_vy, cmd_wz, faz_adı)
OMNI_BENCHMARK_SCHEDULE: List[Tuple[float, float, float, float, str]] = [
    (3.0, 0.40, 0.00, 0.00, "İleri Yürüyüş"),
    (3.0, -0.30, 0.00, 0.00, "Geri Yürüyüş"),
    (3.0, 0.00, 0.30, 0.00, "Sola Yana Kayma"),
    (3.0, 0.00, -0.30, 0.00, "Sağa Yana Kayma"),
    (3.0, 0.00, 0.00, 0.60, "Yerinde Sola Dönüş"),
    (3.0, 0.00, 0.00, -0.60, "Yerinde Sağa Dönüş"),
    (3.0, 0.00, 0.00, 0.00, "Durma / Sabitlenme"),
]


class A1AutoEvaluator(Node):
    def __init__(self):
        super().__init__("a1_auto_evaluator")

        self.declare_parameter("mode", "walk")
        self.declare_parameter("model_name", "")
        self.declare_parameter("duration_sec", 15.0)
        self.declare_parameter("warmup_sec", 3.0)
        self.declare_parameter("cmd_vx", 0.5)
        self.declare_parameter("target_height", 0.28)
        self.declare_parameter("auto_cmd", True)
        self.declare_parameter("output_dir", "/home/halit/a1_ws/eval_results")

        self.mode = self.get_parameter("mode").get_parameter_value().string_value.lower().strip()
        if self.mode not in ("stand", "walk", "omni"):
            raise ValueError(f"Geçersiz mode='{self.mode}'. 'stand', 'walk' veya 'omni' kullanın.")

        model_name_param = self.get_parameter("model_name").get_parameter_value().string_value.strip()
        self.model_name = model_name_param if model_name_param else f"a1_{self.mode}"

        self.warmup_sec = float(self.get_parameter("warmup_sec").value)
        self.cmd_vx_default = float(self.get_parameter("cmd_vx").value)
        self.target_height = float(self.get_parameter("target_height").value)
        self.auto_cmd = bool(self.get_parameter("auto_cmd").value)
        self.output_dir = self.get_parameter("output_dir").get_parameter_value().string_value

        if self.mode == "omni" and self.auto_cmd:
            self.duration_sec = sum(seg[0] for seg in OMNI_BENCHMARK_SCHEDULE)
        else:
            self.duration_sec = float(self.get_parameter("duration_sec").value)

        self.joint_names = [
            "FR_hip", "FR_thigh", "FR_calf",
            "FL_hip", "FL_thigh", "FL_calf",
            "RR_hip", "RR_thigh", "RR_calf",
            "RL_hip", "RL_thigh", "RL_calf",
        ]

        # Sensör durumları
        self.has_imu = False
        self.has_odom = False
        self.has_joints = False
        self.has_cmd = False
        self.has_tf_z = False

        self.base_pos = np.zeros(3, dtype=np.float64)
        self.tf_base_z = 0.0
        self.base_rpy_deg = np.zeros(3, dtype=np.float64)
        self.base_lin_vel_body = np.zeros(3, dtype=np.float64)
        self.base_ang_vel_body = np.zeros(3, dtype=np.float64)
        self.joint_pos = np.zeros(12, dtype=np.float64)
        self.joint_vel = np.zeros(12, dtype=np.float64)
        self.joint_effort: Optional[np.ndarray] = None
        self.joint_cmd = np.zeros(12, dtype=np.float64)
        self.foot_contacts = [False, False, False, False]  # [FL, FR, RL, RR]
        self.has_contacts = False

        self.live_cmd_vel = np.zeros(3, dtype=np.float64)
        if self.mode == "walk":
            self.live_cmd_vel = np.array([self.cmd_vx_default, 0.0, 0.0], dtype=np.float64)

        # Abonelikler
        self.create_subscription(Imu, "/imu", self._imu_cb, 10)
        self.create_subscription(Odometry, "/a1_ign/odometry", self._odom_cb, 10)
        self.create_subscription(JointState, "/joint_states", self._joint_cb, 10)
        self.create_subscription(TFMessage, "/tf", self._tf_cb, 10)

        for idx, jname in enumerate(self.joint_names):
            self.create_subscription(
                Float64,
                f"/{jname}_cmd",
                lambda msg, i=idx: self._cmd_joint_cb(i, msg),
                10,
            )

        if HAS_CONTACTS_MSG:
            for idx, leg in enumerate(("FL", "FR", "RL", "RR")):
                self.create_subscription(
                    Contacts,
                    f"/forces/{leg}_contact_force",
                    lambda msg, i=idx: self._contact_cb(i, msg),
                    10,
                )

        self.cmd_vel_pub = None
        if self.mode == "omni":
            if self.auto_cmd:
                self.cmd_vel_pub = self.create_publisher(Twist, "/cmd_vel", 10)
            else:
                self.create_subscription(Twist, "/cmd_vel", self._cmd_vel_cb, 10)

        # Zamanlama ve veri kaydı
        self.dt = 0.02  # 50 Hz
        self.start_time_sec: Optional[float] = None
        self.eval_started = False
        self.finished = False
        self.samples: List[Sample] = []
        self._last_logged_phase = ""

        self.timer = self.create_timer(self.dt, self._tick)
        self.get_logger().info(
            f"Otomatik değerlendirici hazır | Mod: {self.mode} | Model: {self.model_name} | "
            f"Isınma: {self.warmup_sec:.1f}s | Test Süresi: {self.duration_sec:.1f}s"
        )
        self.get_logger().info("Sensör verileri (/imu, /a1_ign/odometry, /joint_states) bekleniyor...")

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _imu_cb(self, msg: Imu):
        self.base_ang_vel_body = np.array(
            [msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z],
            dtype=np.float64,
        )
        quat = [msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w]
        if np.linalg.norm(quat) > 1e-6:
            euler_deg = R.from_quat(quat).as_euler("xyz", degrees=True)
            self.base_rpy_deg = euler_deg
        self.has_imu = True

    def _odom_cb(self, msg: Odometry):
        odom_z = msg.pose.pose.position.z
        z_val = self.tf_base_z if (self.has_tf_z and abs(odom_z) < 1e-6) else odom_z
        self.base_pos = np.array(
            [msg.pose.pose.position.x, msg.pose.pose.position.y, z_val],
            dtype=np.float64,
        )
        self.base_lin_vel_body = np.array(
            [msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z],
            dtype=np.float64,
        )
        self.has_odom = True

    def _tf_cb(self, msg: TFMessage):
        for tf in msg.transforms:
            parent = tf.header.frame_id.strip("/")
            child = tf.child_frame_id.strip("/")
            z = float(tf.transform.translation.z)
            if child == "a1_ign" and parent in ("demo", "world", "odom", ""):
                self.tf_base_z = z
                self.has_tf_z = True
                return
            if child.endswith("base") and abs(z) > 1e-4:
                self.tf_base_z = z
                self.has_tf_z = True
                return

    def _joint_cb(self, msg: JointState):
        efforts = np.zeros(12, dtype=np.float64)
        effort_ok = len(msg.effort) == len(msg.name) and len(msg.effort) > 0
        for i, name in enumerate(self.joint_names):
            matches = [n for n in msg.name if name in n]
            if matches:
                idx = msg.name.index(matches[0])
                self.joint_pos[i] = msg.position[idx]
                if idx < len(msg.velocity):
                    self.joint_vel[i] = msg.velocity[idx]
                if effort_ok and idx < len(msg.effort):
                    efforts[i] = msg.effort[idx]
        if effort_ok:
            self.joint_effort = efforts
        self.has_joints = True

    def _cmd_joint_cb(self, idx: int, msg: Float64):
        self.joint_cmd[idx] = float(msg.data)
        self.has_cmd = True

    def _contact_cb(self, idx: int, msg):
        self.foot_contacts[idx] = len(msg.contacts) > 0
        self.has_contacts = True

    def _cmd_vel_cb(self, msg: Twist):
        self.live_cmd_vel = np.array([msg.linear.x, msg.linear.y, msg.angular.z], dtype=np.float64)

    def _current_omni_command(self, eval_t: float) -> Tuple[np.ndarray, str]:
        acc = 0.0
        for dur, vx, vy, wz, label in OMNI_BENCHMARK_SCHEDULE:
            if eval_t < acc + dur:
                return np.array([vx, vy, wz], dtype=np.float64), label
            acc += dur
        return np.zeros(3, dtype=np.float64), "Tamamlandı"

    def _publish_twist(self, cmd: np.ndarray):
        if self.cmd_vel_pub is None:
            return
        msg = Twist()
        msg.linear.x = float(cmd[0])
        msg.linear.y = float(cmd[1])
        msg.angular.z = float(cmd[2])
        self.cmd_vel_pub.publish(msg)

    def _tick(self):
        if self.finished:
            return

        if not (self.has_imu and self.has_odom and self.has_joints and self.has_cmd):
            return

        now = self._now_sec()
        if self.start_time_sec is None:
            self.start_time_sec = now
            self.get_logger().info(f"Sensörler ve RL komutları bağlandı. {self.warmup_sec:.1f}s ısınma bekleniyor...")
            return

        elapsed_total = now - self.start_time_sec
        if elapsed_total < self.warmup_sec:
            if self.mode == "omni" and self.auto_cmd:
                self._publish_twist(np.zeros(3))
            return

        eval_t = elapsed_total - self.warmup_sec
        if not self.eval_started:
            self.eval_started = True
            self.get_logger().info(f"Ölçüm başladı! ({self.duration_sec:.1f}s boyunca veri toplanıyor...)")

        # Omni modunda otomatik parkur komutunu yayınla
        if self.mode == "omni" and self.auto_cmd:
            cmd, phase_label = self._current_omni_command(eval_t)
            self.live_cmd_vel = cmd
            self._publish_twist(cmd)
            if phase_label != self._last_logged_phase:
                self._last_logged_phase = phase_label
                self.get_logger().info(
                    f"[Omni Parkur] {phase_label} -> vx={cmd[0]:.2f}, vy={cmd[1]:.2f}, wz={cmd[2]:.2f}"
                )

        # Örnek kaydet
        self.samples.append(
            Sample(
                t=eval_t,
                pos=(float(self.base_pos[0]), float(self.base_pos[1]), float(self.base_pos[2])),
                rpy_deg=(
                    float(self.base_rpy_deg[0]),
                    float(self.base_rpy_deg[1]),
                    float(self.base_rpy_deg[2]),
                ),
                lin_vel_body=(
                    float(self.base_lin_vel_body[0]),
                    float(self.base_lin_vel_body[1]),
                    float(self.base_lin_vel_body[2]),
                ),
                ang_vel_body=(
                    float(self.base_ang_vel_body[0]),
                    float(self.base_ang_vel_body[1]),
                    float(self.base_ang_vel_body[2]),
                ),
                cmd_vel=(
                    float(self.live_cmd_vel[0]),
                    float(self.live_cmd_vel[1]),
                    float(self.live_cmd_vel[2]),
                ),
                joint_pos=self.joint_pos.tolist(),
                joint_vel=self.joint_vel.tolist(),
                joint_cmd=self.joint_cmd.tolist(),
                joint_effort=self.joint_effort.tolist() if self.joint_effort is not None else None,
                foot_contacts=list(self.foot_contacts) if self.has_contacts else None,
            )
        )

        # Süre dolduğunda veya robot ağır şekilde devrildiyse testi bitir
        if eval_t >= self.duration_sec:
            self._finish()

    def _finish(self):
        self.finished = True
        self.timer.cancel()

        if self.mode == "omni" and self.auto_cmd:
            self._publish_twist(np.zeros(3))

        metrics = compute_raw_metrics(
            self.samples,
            target_duration=self.duration_sec,
            target_height=self.target_height,
        )
        scorecard = score_model(self.mode, metrics)

        summary = format_terminal_summary(self.mode, self.model_name, metrics, scorecard)
        print(summary, flush=True)

        json_path, md_path, comp_path = save_evaluation(
            output_dir=self.output_dir,
            mode=self.mode,
            model_name=self.model_name,
            metrics=metrics,
            scorecard=scorecard,
        )
        self.get_logger().info(f"JSON sonuç kaydedildi  : {json_path}")
        self.get_logger().info(f"Markdown rapor yazıldı : {md_path}")
        if comp_path:
            self.get_logger().info(f"Karşılaştırma raporu   : {comp_path}")

        rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = A1AutoEvaluator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        if node.samples and not node.finished:
            node.get_logger().info("Kullanıcı durdurdu; şu ana kadar toplanan veriler raporlanıyor...")
            node._finish()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
