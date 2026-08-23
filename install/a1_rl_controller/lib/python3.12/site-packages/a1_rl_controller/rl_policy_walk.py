import rclpy
from rclpy.node import Node
import numpy as np
import pickle
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64
from nav_msgs.msg import Odometry
from stable_baselines3 import PPO
from scipy.spatial.transform import Rotation as R

class A1RLPolicyNode(Node):
    def __init__(self):
        super().__init__('a1_rl_policy_node')

        self.declare_parameter('model_path', '/home/halit/a1_ws/src/a1_rl_controller/rl_model/a1_walk.zip')
        self.declare_parameter('vecnorm_path', '/home/halit/a1_ws/src/a1_rl_controller/rl_model/a1_walk_vecnorm.pkl')
        
        model_path = self.get_parameter('model_path').get_parameter_value().string_value
        vecnorm_path = self.get_parameter('vecnorm_path').get_parameter_value().string_value

        self.get_logger().info(f"Model yükleniyor: {model_path}")
        self.model = PPO.load(model_path)
        
        self.get_logger().info(f"VecNormalize yükleniyor: {vecnorm_path}")
        with open(vecnorm_path, "rb") as f:
            self.vec_normalize = pickle.load(f)

        self.joint_names = [
            'FR_hip', 'FR_thigh', 'FR_calf',
            'FL_hip', 'FL_thigh', 'FL_calf',
            'RR_hip', 'RR_thigh', 'RR_calf',
            'RL_hip', 'RL_thigh', 'RL_calf'
        ]

        self.publishers_dict = {
            joint: self.create_publisher(Float64, f'/{joint}_cmd', 10)
            for joint in self.joint_names
        }

        self.imu_sub = self.create_subscription(Imu, '/imu', self.imu_callback, 10)
        self.joint_sub = self.create_subscription(JointState, '/joint_states', self.joint_callback, 10)
        self.odom_sub = self.create_subscription(Odometry, '/a1_ign/odometry', self.odom_callback, 10)

        # Gözlem (Observation) Değişkenleri
        self.joint_positions = np.zeros(12)
        self.joint_velocities = np.zeros(12)
        self.base_ang_vel = np.zeros(3)
        self.projected_gravity = np.array([0.0, 0.0, -1.0])
        self.base_lin_vel = np.zeros(3)
        self.base_quat = [0.0, 0.0, 0.0, 1.0] 
        
        # --- YÜRÜYÜŞ (WALK) PARAMETRELERİ ---
        self.cmd_vx = 0.5 # Hedef İleri Hızı (m/s)
        self.cmd_velocity = np.array([self.cmd_vx, 0.0, 0.0])
        
        self.gait_freq = 1.5
        self.dt = 0.02
        self._dphi = 2.0 * np.pi * self.gait_freq * self.dt
        self._phase0 = 0.0 # Başlangıç fazı
        self.step_count = 0
        
        # History (Geçmiş) Kurulumu
        self.history_len = 3
        self.single_obs_dim = 36 # [12 qpos, 12 qvel, 3 grav, 3 ang_vel, 3 lin_vel, 3 cmd]
        self.obs_history = np.zeros((self.history_len, self.single_obs_dim), dtype=np.float32)
        self.history_initialized = False 
        
        # Aksiyon Ölçekleri ve Limitler
        self.action_scale = 0.6
        self.max_ctrl_delta = 0.075 # Walk Env'de güncellenmiş değer (0.02 -> 0.075)
        self.default_pose = np.array([
            0.0,  0.67, -1.3,
            0.0,  0.67, -1.3,
            0.0,  0.67, -1.3,
            0.0,  0.67, -1.3,
        ])
        self.prev_action = np.zeros(12)

        self.prev_ctrl = np.array([
            0.0, 1.0, -2.0,
            0.0, 1.0, -2.0,
            0.0, 1.0, -2.0,
            0.0, 1.0, -2.0
        ])

        # Gecikme
        self.startup_delay_steps = int(2.0 / self.dt) 
        self.current_step = 0

        self.timer = self.create_timer(self.dt, self.control_loop)

    def imu_callback(self, msg: Imu):
        self.base_ang_vel = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
        self.base_quat = [msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w]
        
        rot = R.from_quat(self.base_quat)
        self.projected_gravity = rot.inv().apply(np.array([0.0, 0.0, -1.0]))

    def odom_callback(self, msg: Odometry):
        local_vel = np.array([msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z])
        rot = R.from_quat(self.base_quat)
        self.base_lin_vel = rot.apply(local_vel)

    def joint_callback(self, msg: JointState):
        for i, name in enumerate(self.joint_names):
            matching_names = [n for n in msg.name if name in n]
            if matching_names:
                idx = msg.name.index(matching_names[0])
                self.joint_positions[i] = msg.position[idx]
                self.joint_velocities[i] = msg.velocity[idx]

    def normalize_observation(self, obs: np.ndarray) -> np.ndarray:
        obs = obs.astype(np.float32)
        mean = self.vec_normalize.obs_rms.mean
        var = self.vec_normalize.obs_rms.var
        epsilon = self.vec_normalize.epsilon
        clip_obs = self.vec_normalize.clip_obs
        return np.clip((obs - mean) / np.sqrt(var + epsilon), -clip_obs, clip_obs)

    def control_loop(self):
        # 1. Tekil Gözlemi (36) Oluştur
        single_obs = np.concatenate([
            self.joint_positions,
            self.joint_velocities,
            self.projected_gravity,
            self.base_ang_vel,
            self.base_lin_vel,
            self.cmd_velocity
        ]).astype(np.float32)

        # 2. History Güncelleme
        if not self.history_initialized:
            self.obs_history = np.tile(single_obs, (self.history_len, 1))
            self.history_initialized = True
        else:
            self.obs_history = np.roll(self.obs_history, -1, axis=0)
            self.obs_history[-1] = single_obs

        # --- BEKLEME (STARTUP) KONTROLÜ ---
        if self.current_step < self.startup_delay_steps:
            self.current_step += 1
            if self.current_step == 1:
                self.get_logger().info("Robot yerleşiyor... RL modeli 2 saniye sonra devreye girecek.")
            
            for i, joint in enumerate(self.joint_names):
                msg = Float64()
                msg.data = float(self.prev_ctrl[i])
                self.publishers_dict[joint].publish(msg)
            return
        
        elif self.current_step == self.startup_delay_steps:
            self.get_logger().info("RL Modeli Aktif Edildi! Yürüyüş başlıyor...")
            self.current_step += 1

        self.step_count += 1

        # 3. YÜRÜYÜŞ FAZI (GAIT PHASE CLOCK) EKLENTİSİ (2 Eleman)
        if abs(self.cmd_vx) > 0.1:
            phi = (self._phase0 + self.step_count * self._dphi) % (2.0 * np.pi)
            phase = np.array([np.sin(phi), np.cos(phi)], dtype=np.float32)
        else:
            phase = np.array([0.0, 1.0], dtype=np.float32)
            
        # 4. ARAZİ YÜKSEKLİK TARAMASI (SCANDOTS) EKLENTİSİ (25 Eleman)
        # Gazebo'da düzlem üzerinde yürüdüğümüzü varsayarak her yeri "0.0" (düz) kabul ediyoruz.
        scan = np.zeros(25, dtype=np.float32)

        # 5. FİNAL GÖZLEM VEKTÖRÜ (36x3) + 2 + 25 = 135 Eleman
        flat_obs = np.concatenate([
            self.obs_history.flatten(),
            phase,
            scan
        ]).astype(np.float32)

        # 6. Çıkarım ve Kontrol
        norm_obs = self.normalize_observation(flat_obs)
        actions, _ = self.model.predict(norm_obs, deterministic=True)

        actions = np.clip(actions, -1.0, 1.0)
        smoothed_action = 0.8 * self.prev_action + 0.2 * actions
        self.prev_action = smoothed_action

        target_angles = self.default_pose + smoothed_action * self.action_scale

        ctrl = self.prev_ctrl + np.clip(target_angles - self.prev_ctrl, -self.max_ctrl_delta, self.max_ctrl_delta)
        self.prev_ctrl = ctrl

        for i, joint in enumerate(self.joint_names):
            msg = Float64()
            msg.data = float(ctrl[i])
            self.publishers_dict[joint].publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = A1RLPolicyNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()