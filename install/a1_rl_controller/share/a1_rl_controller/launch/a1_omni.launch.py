import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument, AppendEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    pkg_dir = get_package_share_directory('a1_rl_controller')
    pkg_ros_gz_sim = get_package_share_directory('ros_gz_sim')

    gz_resource_path = AppendEnvironmentVariable(
        'GZ_SIM_RESOURCE_PATH',
        os.path.join(pkg_dir, 'models')
    )

    model_path_arg = DeclareLaunchArgument(
        'model_path',
        default_value='/home/halit/a1_ws/src/a1_rl_controller/rl_model/a1_omni.zip',
        description='Path to the trained SB3 model (.zip)'
    )
    
    vecnorm_path_arg = DeclareLaunchArgument(
        'vecnorm_path',
        default_value='/home/halit/a1_ws/src/a1_rl_controller/rl_model/a1_omni_vecnorm.pkl',
        description='Path to the VecNormalize statistics (.pkl)'
    )

    world_path = os.path.join(pkg_dir, 'worlds', 'a1_empty.sdf')
    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_ros_gz_sim, 'launch', 'gz_sim.launch.py')),
        launch_arguments={'gz_args': f'-r {world_path}'}.items()
    )

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        parameters=[{
            'config_file': os.path.join(pkg_dir, 'config', 'bridge_config.yaml'),
            'qos_overrides./tf_static.publisher.durability': 'transient_local',
        }],
        output='screen'
    )

    # Yeni yazdığımız omni düğümü çağrılıyor
    rl_node = Node(
        package='a1_rl_controller',
        executable='rl_policy_omni',
        output='screen',
        parameters=[{
            'model_path': LaunchConfiguration('model_path'),
            'vecnorm_path': LaunchConfiguration('vecnorm_path')
        }]
    )

    ui_node = Node(
        package='a1_rl_controller',
        executable='omni_ui_node',
        output='screen'
    )

    return LaunchDescription([
        gz_resource_path,
        model_path_arg,
        vecnorm_path_arg,
        gz_sim,
        bridge,
        rl_node,
        ui_node
    ])