import math

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, TiledCameraCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from go2_demo.assets.robot.unitree import UNITREE_GO2_CFG as RobotCFG
from go2_demo.tasks.manager_based.go2_demo import mdp
from go2_demo.tasks.manager_based.go2_demo.mdp.env_spacing import install_xy_env_spacing

install_xy_env_spacing()

USE_CURRICULM = False  # 平地版本：高度指令跟踪用世界系 z，先在 plane 地形上训练；切回 True 即恢复课程地形
COBBLESTONE_ROAD_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=None,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.20),
        # 原项目 smooth slope 共 10%，内部包含正反坡
        "smooth_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.05,
            slope_range=(0.0, 0.04),
            platform_width=3.0,
            border_width=0.25,
        ),
        "smooth_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.05,
            slope_range=(0.0, 0.04),
            platform_width=3.0,
            border_width=0.25,
        ),

        # 近似原项目 rough slope
        # 原项目实际是 slope + random rough 的叠加，内置配置无法直接组合
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.15,
            noise_range=(0.0, 0.05),
            noise_step=0.005,
            downsampled_scale=0.2,
            border_width=0.25,
        ),

        # 原项目楼梯比例：35% / 25%
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.20,
            step_height_range=(0.05, 0.07),
            step_width=0.31,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.05, 0.07),
            step_width=0.31,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),

        # 对齐原项目 discrete obstacles，而不是密集砖缝 boxes
        "discrete_obstacles": terrain_gen.HfDiscreteObstaclesTerrainCfg(
            proportion=0.20,
            obstacle_height_mode="choice",
            obstacle_width_range=(1.0, 2.0),
            obstacle_height_range=(0.05, 0.07),
            num_obstacles=20,
            platform_width=3.0,
            border_width=0.25,
        ),
    },
)
@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    # 超平坦地形
    if not USE_CURRICULM:
        terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="plane",
            collision_group=-1,
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
            ),
            debug_vis=False,
        )
    else:
        terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="generator",  # "plane", "generator"
            terrain_generator=COBBLESTONE_ROAD_CFG,  # None, ROUGH_TERRAINS_CFG
            max_init_terrain_level=0,
            use_terrain_origins = True,
            collision_group=-1,
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
            ),
            # 离线修复：不使用云端 MDL 地面贴图（原版走 ISAACLAB_NUCLEUS_DIR，会触发 S3 下载）
            debug_vis=False,
        )
    robot: ArticulationCfg = RobotCFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    # 高度传感
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True, debug_vis=True)
    # 离线修复：纯色天光（原版 HDR 贴图走 ISAAC_NUCLEUS_DIR 云端，启动时 S3 下载会卡死）
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=750.0),
    )

@configclass
class CrawlSceneCfg(RobotSceneCfg):
    """固定悬空平板钻洞场景：3.2 m 宽赛道，前方一块水平桌板，下沿净空 0.34 m。

    平板/侧墙是独立静态碰撞 prim，不并入 /World/ground，因此不会污染下视 height_scanner。
    """

    env_spacing: tuple[float, float] = (60.0, 10.0)  # (x 间距 60 m, y 间距 10 m，配合 env_spacing patch)

    crawl_plate = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/CrawlPlate",
        spawn=sim_utils.CuboidCfg(
            size=(1.2, 3.0, 0.20),  # 长 1.2 m、宽 3.0 m、厚 4 cm
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.2, 0.8)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(1.5, 0.0, 0.34 + 0.1)),
    )

    crawl_wall_left = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/CrawlWallLeft",
        spawn=sim_utils.CuboidCfg(
            size=(4.0, 0.10, 1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.55, 0.55)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 1.60, 0.5)),
    )

    crawl_wall_right = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/CrawlWallRight",
        spawn=sim_utils.CuboidCfg(
            size=(4.0, 0.10, 1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.55, 0.55)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, -1.60, 0.5)),
    )

@configclass
class CrawlNoWallSceneCfg(CrawlSceneCfg):
    """无左右围墙的钻洞场景 + 前置深度相机（用于蒸馏/无墙学生）。

    平板使用单位厚度的 kinematic RigidObject，prestartup 事件按 env 在 Z 方向缩放
    [0.04, 0.15] m 并保持底面 0.34 m。缩放 USD 需要独立 physics 实例。
    """

    replicate_physics: bool = False
    crawl_wall_left = None
    crawl_wall_right = None

    crawl_plate = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/CrawlPlate",
        spawn=sim_utils.CuboidCfg(
            size=(1.2, 3.0, 1.0),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.2, 0.8)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.5, 0.0, 0.84)),
    )

    forward_camera = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base/forward_camera",
        update_period=0.1,
        width=64,
        height=48,
        data_types=["distance_to_image_plane"],
        depth_clipping_behavior="max",
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=11.4,
            focus_distance=2.5,
            horizontal_aperture=20.955,
            # 显式指定垂直 aperture，把垂直 FOV 从默认 69° 提到约 90°，
            # 蹲下/接近平板时能看到更多板子下沿。
            vertical_aperture=22.8,
            clipping_range=(0.03, 2.5),
        ),
        offset=TiledCameraCfg.OffsetCfg(
            # Go2 头部最前约 base +0.29 m，相机再前伸一点避免看到自己的头。
            # 下蹲时基座约 0.25 m，板底 0.34 m；相机 z 偏移必须低于 0.09 m，
            # 否则相机会进入 0.34~0.38 m 的板体内部。
            pos=(0.45, 0.0, 0.04),
            # 约 20° 向下俯视；parent 是 Robot/base。
            # 蹲下时相机约 0.29 m，仍低于 0.34 m 板底，且上视场能覆盖板沿。
            rot=(0.9848078, 0.0, 0.1736482, 0.0),
            convention="world",
        ),
    )


@configclass
class CrawlCurriculumSceneCfg(CrawlSceneCfg):
    """可移动平板的钻洞场景：初始净空 0.36 m，由 clearance curriculum 逐步降到 0.32 m。"""

    crawl_plate = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/CrawlPlate",
        spawn=sim_utils.CuboidCfg(
            size=(1.2, 3.0, 0.04),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.2, 0.8)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.5, 0.0, 0.36 + 0.02)),
    )


@configclass
class CrawlParkourSceneCfg(CrawlSceneCfg):
    """Parkour 式钻洞场景：初始净空 0.40 m，由 curriculum 逐步降到 0.32 m。"""

    crawl_plate = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/CrawlPlate",
        spawn=sim_utils.CuboidCfg(
            size=(1.2, 3.0, 0.04),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.2, 0.8)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.5, 0.0, 0.40 + 0.02)),
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # 机体根部线速度（坐标系：asset/root frame，也就是机器人根坐标系，不是世界坐标系）
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-100.0, 100.0), scale=1.0)
        # 相对出生点的位移（机体系表示），实机上由里程计/动捕得到，教师和学生都可部署获取
        base_root_pos = ObsTerm(func=mdp.base_root_pos, noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-100.0, 100.0))
        # 机体根部角速度（坐标系：asset/root frame）
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, clip=(-100, 100), noise=Unoise(n_min=-0.2, n_max=0.2))
        # 重力方向在机器人根坐标系下的投影（坐标系：asset/root frame）
        # 常用来表征机器人当前姿态，比如有没有侧倾、俯仰
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100, 100), noise=Unoise(n_min=-0.05, n_max=0.05))
        # 速度指令（由 command manager 生成）
        velocity_commands = ObsTerm(func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"})
        # 高度指令（目标；平地版本直接是世界系目标高度，由 command manager 生成）
        height_command = ObsTerm(func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "height_command"})
        # 当前基座高度（反馈；平地地形 z=0，世界系 root z 即离地高度）
        base_height = ObsTerm(func=mdp.base_pos_z, clip=(-100.0, 100.0))
        # 相对关节位置（相对默认关节位置的偏差）
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, clip=(-100, 100), noise=Unoise(n_min=-0.01, n_max=0.01))
        # 相对关节速度（相对默认关节速度的偏差）
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel, scale=0.05, clip=(-100, 100), noise=Unoise(n_min=-1.5, n_max=1.5)
        )
        # 关节输出力 / 力矩（单位通常是 N 或 N·m）
        joint_effort = ObsTerm(func=mdp.joint_effort, scale=0.01, clip=(-100, 100))
        # 上一时刻的动作输出
        # 一般就是上一拍策略网络送给环境的 action，可用于提升控制平滑性或提供时序信息
        last_action = ObsTerm(func=mdp.last_action, clip=(-100, 100))
        # 高度扫描结果（坐标系：sensor frame，也就是 height_scanner 这个传感器自己的坐标系）
        # 本质上是传感器射线打到地面后得到的局部高度信息
        # 这里的 sensor_cfg 指向你在 scene 里定义好的 "height_scanner"
        height_scanner = ObsTerm(func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 5.0),
        )
        def __post_init__(self):
            # self.history_length = 5
            self.enable_corruption = True
            self.concatenate_terms = True
    policy: PolicyCfg = PolicyCfg()

    @configclass
    class StudentCfg(ObsGroup):
        """Deployable observations used by the recurrent student policy.

        65 维 = 教师 252 维去掉 187 维 height_scanner；排列顺序与教师 policy 组一致，
        即学生 obs 前 65 维与教师 obs 前 65 维逐项对齐（height_scanner 在教师组末尾）。
        """

        base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel,
            noise=Unoise(n_min=-0.1, n_max=0.1),
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        base_root_pos = ObsTerm(
            func=mdp.base_root_pos,
            noise=Unoise(n_min=-0.1, n_max=0.1),
            clip=(-100.0, 100.0),
        )
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            scale=0.2,
            clip=(-100, 100),
            noise=Unoise(n_min=-0.2, n_max=0.2),
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            clip=(-100, 100),
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            clip=(-100, 100),
            params={"command_name": "base_velocity"},
        )
        # 高度指令 + 当前基座高度：平地上两项都可部署获取（目标高度来自指令源，
        # 当前 z 由里程计/动捕给出），故下放到学生组，使学生能跟踪高度指令
        height_command = ObsTerm(
            func=mdp.generated_commands,
            clip=(-100, 100),
            params={"command_name": "height_command"},
        )
        base_height = ObsTerm(func=mdp.base_pos_z, clip=(-100.0, 100.0))
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            clip=(-100, 100),
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            scale=0.05,
            clip=(-100, 100),
            noise=Unoise(n_min=-1.5, n_max=1.5),
        )
        joint_effort = ObsTerm(func=mdp.joint_effort, scale=0.01, clip=(-100, 100))
        last_action = ObsTerm(func=mdp.last_action, clip=(-100, 100))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    student: StudentCfg = StudentCfg()  # 这里是一个类型注释，表示student是StudentCfg类型的，默认值为StudentCfg

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-100.0, 100.0), scale=1.0)
        base_root_pos = ObsTerm(func=mdp.base_root_pos, noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-100.0, 100.0))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, clip=(-100, 100), noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100, 100), noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"})
        # 高度指令 + 当前基座高度（与 policy 组保持一致，critic 信息不少于 actor）
        height_command = ObsTerm(func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "height_command"})
        base_height = ObsTerm(func=mdp.base_pos_z, clip=(-100.0, 100.0))
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, clip=(-100, 100), noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel, scale=0.05, clip=(-100, 100), noise=Unoise(n_min=-1.5, n_max=1.5)
        )
        joint_effort = ObsTerm(func=mdp.joint_effort, scale=0.01, clip=(-100, 100))
        last_action = ObsTerm(func=mdp.last_action, clip=(-100, 100))
        height_scanner = ObsTerm(func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 5.0),
        )
    critic: CriticCfg = CriticCfg()


@configclass
class PrivilegedObservationsCfg:
    """特权教师观测：前 65 维与 StudentCfg 完全一致，后 187 维是头顶净空图。

    用 187 维 overhead_clearance 替代原来的地面 height_scanner，总维度仍为 252，
    因此教师/学生网络宽度和蒸馏配置不需要改动；平地阶段净空图全为 1.0（clear）。
    """

    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-100.0, 100.0), scale=1.0)
        base_root_pos = ObsTerm(func=mdp.base_root_pos, noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-100.0, 100.0))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, clip=(-100, 100), noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100, 100), noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"})
        height_command = ObsTerm(func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "height_command"})
        base_height = ObsTerm(func=mdp.base_pos_z, clip=(-100.0, 100.0))
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, clip=(-100, 100), noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel, scale=0.05, clip=(-100, 100), noise=Unoise(n_min=-1.5, n_max=1.5)
        )
        joint_effort = ObsTerm(func=mdp.joint_effort, scale=0.01, clip=(-100, 100))
        last_action = ObsTerm(func=mdp.last_action, clip=(-100, 100))
        overhead_clearance = ObsTerm(func=mdp.overhead_clearance_scan, clip=(0.0, 1.0))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    student: ObservationsCfg.StudentCfg = ObservationsCfg.StudentCfg()

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-100.0, 100.0), scale=1.0)
        base_root_pos = ObsTerm(func=mdp.base_root_pos, noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-100.0, 100.0))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, clip=(-100, 100), noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100, 100), noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"})
        height_command = ObsTerm(func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "height_command"})
        base_height = ObsTerm(func=mdp.base_pos_z, clip=(-100.0, 100.0))
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, clip=(-100, 100), noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel, scale=0.05, clip=(-100, 100), noise=Unoise(n_min=-1.5, n_max=1.5)
        )
        joint_effort = ObsTerm(func=mdp.joint_effort, scale=0.01, clip=(-100, 100))
        last_action = ObsTerm(func=mdp.last_action, clip=(-100, 100))
        overhead_clearance = ObsTerm(func=mdp.overhead_clearance_scan, clip=(0.0, 1.0))

    critic: CriticCfg = CriticCfg()


@configclass
class AERParkourObservationsCfg:
    """AER height_s2 的 252 维观测 + Parkour 特权观测 10 维 = 262 维。

    保留 AER 原版顺序：65 维本体（含 height_command/base_height）+ 187 维 height_scanner；
    末尾追加 base_pose 6 + obstacle_info 4。
    这样平地教师可以沿用 AER 的机体速度/能量/高度奖励和步态。
    """

    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        base_pose = ObsTerm(func=mdp.base_pose, clip=(-100, 100))
        obstacle_info = ObsTerm(func=mdp.crawl_obstacle_info, clip=(-100, 100))

    policy: PolicyCfg = PolicyCfg()
    student: ObservationsCfg.StudentCfg = ObservationsCfg.StudentCfg()

    @configclass
    class CriticCfg(ObservationsCfg.CriticCfg):
        base_pose = ObsTerm(func=mdp.base_pose, clip=(-100, 100))
        obstacle_info = ObsTerm(func=mdp.crawl_obstacle_info, clip=(-100, 100))

    critic: CriticCfg = CriticCfg()


@configclass
class EndToEndPrivilegedObservationsCfg:
    """端到端教师观测：去掉 height_command，保留 64 维本体 + 187 维头顶净空。

    平地阶段净空图全为 1.0；后续加入悬空平板时同一套网络可直接续训。
    """

    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-100.0, 100.0), scale=1.0)
        base_root_pos = ObsTerm(func=mdp.base_root_pos, noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-100.0, 100.0))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, clip=(-100, 100), noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100, 100), noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"})
        base_height = ObsTerm(func=mdp.base_pos_z, clip=(-100.0, 100.0))
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, clip=(-100, 100), noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel, scale=0.05, clip=(-100, 100), noise=Unoise(n_min=-1.5, n_max=1.5)
        )
        joint_effort = ObsTerm(func=mdp.joint_effort, scale=0.01, clip=(-100, 100))
        last_action = ObsTerm(func=mdp.last_action, clip=(-100, 100))
        overhead_clearance = ObsTerm(func=mdp.overhead_clearance_scan, clip=(0.0, 1.0))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class StudentCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-100.0, 100.0), scale=1.0)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, clip=(-100, 100), noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100, 100), noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            clip=(-100, 100),
            params={"command_name": "base_velocity"},
        )
        base_height = ObsTerm(func=mdp.base_pos_z, clip=(-100.0, 100.0))
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, clip=(-100, 100), noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel, scale=0.05, clip=(-100, 100), noise=Unoise(n_min=-1.5, n_max=1.5)
        )
        joint_effort = ObsTerm(func=mdp.joint_effort, scale=0.01, clip=(-100, 100))
        last_action = ObsTerm(func=mdp.last_action, clip=(-100, 100))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    student: StudentCfg = StudentCfg()

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-100.0, 100.0), scale=1.0)
        base_root_pos = ObsTerm(func=mdp.base_root_pos, noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-100.0, 100.0))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, clip=(-100, 100), noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100, 100), noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"})
        base_height = ObsTerm(func=mdp.base_pos_z, clip=(-100.0, 100.0))
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, clip=(-100, 100), noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel, scale=0.05, clip=(-100, 100), noise=Unoise(n_min=-1.5, n_max=1.5)
        )
        joint_effort = ObsTerm(func=mdp.joint_effort, scale=0.01, clip=(-100, 100))
        last_action = ObsTerm(func=mdp.last_action, clip=(-100, 100))
        overhead_clearance = ObsTerm(func=mdp.overhead_clearance_scan, clip=(0.0, 1.0))

    critic: CriticCfg = CriticCfg()


@configclass
class ParkourTeacherObservationsCfg:
    """Parkour Go1 风格教师观测：64 本体 + base_pose 6 + obstacle_info 4 + sidewall 2 = 76。"""

    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-100.0, 100.0), scale=1.0)
        base_root_pos = ObsTerm(func=mdp.base_root_pos, noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-100.0, 100.0))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, clip=(-100, 100), noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100, 100), noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"})
        base_height = ObsTerm(func=mdp.base_pos_z, clip=(-100.0, 100.0))
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, clip=(-100, 100), noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel, scale=0.05, clip=(-100, 100), noise=Unoise(n_min=-1.5, n_max=1.5)
        )
        joint_effort = ObsTerm(func=mdp.joint_effort, scale=0.01, clip=(-100, 100))
        last_action = ObsTerm(func=mdp.last_action, clip=(-100, 100))
        base_pose = ObsTerm(func=mdp.base_pose, clip=(-100, 100))
        obstacle_info = ObsTerm(func=mdp.crawl_obstacle_info, clip=(-100, 100))
        sidewall_distance = ObsTerm(func=mdp.sidewall_distance, clip=(-100, 100))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    student: EndToEndPrivilegedObservationsCfg.StudentCfg = EndToEndPrivilegedObservationsCfg.StudentCfg()

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-100.0, 100.0), scale=1.0)
        base_root_pos = ObsTerm(func=mdp.base_root_pos, noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-100.0, 100.0))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, clip=(-100, 100), noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100, 100), noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"})
        base_height = ObsTerm(func=mdp.base_pos_z, clip=(-100.0, 100.0))
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, clip=(-100, 100), noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel, scale=0.05, clip=(-100, 100), noise=Unoise(n_min=-1.5, n_max=1.5)
        )
        joint_effort = ObsTerm(func=mdp.joint_effort, scale=0.01, clip=(-100, 100))
        last_action = ObsTerm(func=mdp.last_action, clip=(-100, 100))
        base_pose = ObsTerm(func=mdp.base_pose, clip=(-100, 100))
        obstacle_info = ObsTerm(func=mdp.crawl_obstacle_info, clip=(-100, 100))
        sidewall_distance = ObsTerm(func=mdp.sidewall_distance, clip=(-100, 100))

    critic: CriticCfg = CriticCfg()


@configclass
class AERDistillObservationsCfg:
    """DAgger 采集观测：teacher 252 维，student 61 维（无 base_root_pos），depth 单独 1×48×64 组。"""

    policy: ObservationsCfg.PolicyCfg = ObservationsCfg.PolicyCfg()
    student: EndToEndPrivilegedObservationsCfg.StudentCfg = EndToEndPrivilegedObservationsCfg.StudentCfg()

    @configclass
    class DepthCfg(ObsGroup):
        forward_depth = ObsTerm(func=mdp.forward_depth, params={"depth_max": 2.5}, clip=(0.0, 1.0))

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    depth: DepthCfg = DepthCfg()
    critic: ObservationsCfg.CriticCfg = ObservationsCfg.CriticCfg()


@configclass
class ActionsCfg:
    JointPositionAction = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale={
            ".*_hip_joint": 0.125,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
        },
        use_default_offset=True,        # 使用相对于默认/静止位置的偏移，这样没有动作时网络输出就是0，好优化
        clip={".*": (-100.0, 100.0)},
    )

@configclass
class CommandsCfg:
    """Command specifications for the MDP."""
    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        debug_vis=True,  # 这里的ranges表示指令范围，limit_ranges表示课程学习的扩展范围
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(0.2, 1.2), lin_vel_y=(0.0, 0.0), ang_vel_z=(-1.0, 1.0)
        ),
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(0.2, 6.0), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-1.0, 1.0)
        ),
    )
    # 高度指令（阶段1：范围常数 0.30 = 默认站高，等价纯速度任务；阶段2见 GO2RobotDemoHeightWideEnv）
    height_command = mdp.UniformHeightCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        debug_vis=False,
    )


@configclass
class BaseVelocityOnlyCommandsCfg:
    """只保留速度指令，移除 height_command，供端到端高度决策任务使用。"""

    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        debug_vis=True,
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(0.2, 1.2), lin_vel_y=(0.0, 0.0), ang_vel_z=(-1.0, 1.0)
        ),
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(0.2, 6.0), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-1.0, 1.0)
        ),
    )


@configclass
class CrawlForwardOnlyCommandsCfg:
    """钻洞阶段专用：正向速度 + 航向保持，禁止随机偏航和站立。

    heading_command=True、heading=(0,0) 时，命令管理器会用当前 world yaw 与 0 的误差
    计算纠偏 ang_vel_z；ang_vel_z 范围不能设成 0，否则纠偏量会被 clip 掉。
    """

    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.0,
        heading_command=True,
        rel_heading_envs=1.0,
        heading_control_stiffness=1.0,
        debug_vis=True,
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(0.3, 0.8), lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-0.5, 0.5), heading=(0.0, 0.0),
        ),
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(0.3, 0.8), lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-0.5, 0.5), heading=(0.0, 0.0),
        ),
    )


@configclass
class WorldForwardCommandsCfg:
    """Parkour 式教师：世界系前向速度指令，yaw 目标由 yaw_abs reward 约束。"""

    base_velocity = mdp.WorldForwardVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        vx_range=(0.3, 1.2),
        debug_vis=False,
    )


@configclass
class CrawlLateralCommandsCfg:
    """钻洞阶段：世界 +x 速度叠加小幅横向速度，学习斜着钻板。

    vy 限制在 ±0.15 m/s，resample 5 s，避免长时间横向漂移直接撞侧墙；
    yaw_abs 和 lin_pos_y 仍保留，让机身朝前并尽量留在赛道中心。
    """

    base_velocity = mdp.WorldForwardVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(5.0, 5.0),
        vx_range=(0.3, 1.2),
        vy_range=(-0.15, 0.15),
        debug_vis=False,
    )


@configclass
class AERCrawlCommandsCfg:
    """AER 教师 crawl 验证/数据采集用：body-frame 前向速度 + supervisor 高度指令。"""

    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.0,
        heading_command=True,
        rel_heading_envs=1.0,
        heading_control_stiffness=1.0,
        debug_vis=False,
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(0.3, 1.2), lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-0.5, 0.5), heading=(0.0, 0.0),
        ),
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(0.3, 1.2), lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-0.5, 0.5), heading=(0.0, 0.0),
        ),
    )
    height_command = mdp.CrawlSupervisorHeightCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        low_target=0.25,
        high_target=0.35,
        approach_distance=1.0,
        exit_margin=0.6,
        debug_vis=False,
    )


@configclass
class AERCrawlRandomHeadingCommandsCfg(AERCrawlCommandsCfg):
    """AER crawl + 随机世界航向目标（约 ±14°），保持板子固定。"""

    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.0,
        heading_command=True,
        rel_heading_envs=1.0,
        heading_control_stiffness=1.0,
        debug_vis=False,
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(0.3, 1.2), lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-0.5, 0.5), heading=(-0.25, 0.25),
        ),
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(0.3, 1.2), lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-0.5, 0.5), heading=(-0.25, 0.25),
        ),
    )


@configclass
class AERCrawlRandomSpawnV2CommandsCfg(AERCrawlRandomHeadingCommandsCfg):
    """randspawn 重训用：速度指令范围 0.0 ~ 1.0，其余同随机航向配置。"""

    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.0,
        heading_command=True,
        rel_heading_envs=1.0,
        heading_control_stiffness=1.0,
        debug_vis=False,
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 1.0), lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-0.5, 0.5), heading=(-0.25, 0.25),
        ),
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 1.0), lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-0.5, 0.5), heading=(-0.25, 0.25),
        ),
    )


@configclass
class WorldOmniCommandsCfg:
    """平地教师用：世界系全方向速度指令，随机方向和速度大小。"""

    base_velocity = mdp.WorldOmniVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        speed_range=(0.3, 1.2),
        heading_range=(-math.pi, math.pi),
        debug_vis=False,
    )


@configclass
class RewardsCfg:
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=1.0, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=0.5, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    # 高度跟踪（exp 形式；替代原先钉死 0.30 的 base_height_l2，改为跟踪指令）
    track_base_height = RewTerm(
        func=mdp.track_base_height_exp,
        weight=1.5,
        params={"command_name": "height_command", "std": 0.1},
    )
    energy_new_actual = RewTerm(
        func=mdp.energy_new_actual,
        weight=0.8,
        params={
                "asset_cfg": SceneEntityCfg("robot"),
                # 这个数值是论文里面给的
                "sigma_lin": 1000.0,
                "sigma_ang": 500.0,
                "clip_lin": 0.2,
                "clip_ang": 0.2,
            },
    )
    base_linear_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.05)
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.001)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-5.0)

    # 惩罚关节输出力矩过大
    joint_torques = RewTerm(func=mdp.joint_torques_l2, weight=-1e-4)
    # 惩罚关节速度
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1e-4)
    # 惩罚关节加速度
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    # 惩罚相邻时刻动作变化过大
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    action_smoothness_2 = RewTerm(func=mdp.action_smoothness_2, weight=-0.01)
    feet_slip = RewTerm(
        func=mdp.feet_slip,
        weight=-0.04,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
        },
    )
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-10.0)
    # 限制那些本来不应该着地的身体部位不要乱碰?
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-5.0,
        params={
            "threshold": 1,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_thigh", ".*_calf"]),
        },
    )
    # 原先的 base_height_l2（weight=-30，钉死 0.30）已删除：
    # 高度目标改由 track_base_height 跟随 height_command 指令，两项并存会互相打架


@configclass
class ParkourRewardsCfg(RewardsCfg):
    """Parkour Go1 风格的教师奖励：世界系速度跟踪 + yaw/横向位置约束。

    没有显式高度目标奖励，下蹲由 obstacle_info 与碰撞/终止信号隐式学习。
    """

    track_lin_vel_xy = RewTerm(
        func=mdp.track_world_lin_vel_xy_exp,
        weight=5.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=0.05,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    # 不使用高度目标奖励；保留项但权重置 0。
    track_base_height = RewTerm(
        func=mdp.track_base_height_target_exp,
        weight=0.0,
        params={"target": 0.32, "std": 0.06},
    )
    energy_new_actual = RewTerm(
        func=mdp.energy_new_actual,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "sigma_lin": 1000.0,
            "sigma_ang": 500.0,
            "clip_lin": 0.2,
            "clip_ang": 0.2,
        },
    )
    yaw_abs = RewTerm(func=mdp.yaw_abs, weight=-0.1)
    lin_pos_y = RewTerm(func=mdp.lin_pos_y, weight=-0.1)


@configclass
class TerminationsCfg:
    # 训练时间到了
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # 机身碰撞地，此项需要场景类中配置接触力传感器
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 1.0},
    )
    # 机器人倾斜太厉害，超过配置的阈值0.8
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})
    # 塌陷保护（平地版本：世界系下限；高度指令最低 0.20，明显低于指令下限视为失控）
    # 注意：该函数是世界系 z，仅适用于平地；切回课程地形前需改成地形感知版本
    base_height_below_min = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.18})

@configclass
class EventCfg:
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )
    foot_material = EventTerm(      # 脚底摩擦系数
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
                "static_friction_range": (0.6, 1.2),
                "dynamic_friction_range": (0.6, 1.2),
                "restitution_range": (0.0, 0.05),
                "num_buckets": 64,
            },
        )

    base_mass = EventTerm(      # 机身质量
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="base"),
                "mass_distribution_params": (-1.0, 1.0),
                "operation": "add",
                "recompute_inertia": True,
            },
        )

    base_com = EventTerm(   # 机身质心偏移
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="base"),
                "com_range": {
                    "x": (-0.02, 0.02),
                    "y": (-0.015, 0.015),
                    "z": (-0.01, 0.01),
                },
            },
        )

    actuator_gains = EventTerm( # 电机PD增益
            func=mdp.randomize_actuator_gains,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "stiffness_distribution_params": (0.9, 1.1),
                "damping_distribution_params": (0.9, 1.1),
                "operation": "scale",
            },
        )
    reset_robot_joints = EventTerm(
            func=mdp.reset_joints_by_scale,
            mode="reset",
            params={
                "position_range": (1.0, 1.0),
                "velocity_range": (-0.5, 0.5),
            },
        )

@configclass
class CrawlThicknessEventCfg(EventCfg):
    """随机板厚：单位厚板在 startup 前按 env 缩放 Z，底面统一保持 0.34 m。"""

    randomize_plate_thickness = EventTerm(
        func=mdp.randomize_crawl_plate_thickness,
        mode="prestartup",
        params={
            "asset_name": "crawl_plate",
            "thickness_range": (0.04, 0.15),
        },
    )
    align_plate_bottom = EventTerm(
        func=mdp.align_crawl_plate_bottom,
        mode="startup",
        params={
            "asset_name": "crawl_plate",
            "bottom_height": 0.34,
            "plate_x": 1.5,
            "plate_y": 0.0,
        },
    )


@configclass
class CurriculumCfg:
    # lin_vel_cmd_levels = CurrTerm(
    #     func=mdp.lin_vel_cmd_levels
    # )
    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)


@configclass
class CrawlCurriculumCfg(CurriculumCfg):
    # 400 envs、24 steps/iter 下，4800 步约 200 iter；之后每 200 iter 降一次净空。
    crawl_clearance = CurrTerm(
        func=mdp.crawl_clearance_curriculum,
        params={
            "plate_name": "crawl_plate",
            "stage_steps": (4800, 9600),
            "clearances": (0.36, 0.34, 0.32),
            "plate_x": 1.5,
            "plate_y": 0.0,
            "plate_thickness": 0.04,
        },
    )


@configclass
class ParkourCrawlCurriculumCfg(CurriculumCfg):
    crawl_clearance = CurrTerm(
        func=mdp.crawl_clearance_curriculum,
        params={
            "plate_name": "crawl_plate",
            "stage_steps": (4800, 9600),
            "clearances": (0.40, 0.36, 0.32),
            "plate_x": 1.5,
            "plate_y": 0.0,
            "plate_thickness": 0.04,
        },
    )


@configclass
class GO2RobotDemoEnv(ManagerBasedRLEnvCfg):
    """Configuration for the locomotion velocity-tracking environment."""
    # Scene settings
    scene: RobotSceneCfg = RobotSceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()


    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 4
        self.episode_length_s = 20.0
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        # update sensor update periods
        # we tick all the sensors based on the smallest update period (physics update period)
        if self.scene.height_scanner is not None:
            self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = self.sim.dt

        # check if terrain levels curriculum is enabled - if so, enable curriculum for terrain generator
        # this generates terrains with increasing difficulty and is useful for training
        if USE_CURRICULM:
            if getattr(self.curriculum, "terrain_levels", None) is not None:
                if self.scene.terrain.terrain_generator is not None:
                    self.scene.terrain.terrain_generator.curriculum = True
            else:
                if self.scene.terrain.terrain_generator is not None:
                    self.scene.terrain.terrain_generator.curriculum = False

        # plane 地形没有 terrain_generator（为 None），地形关卡课程无从执行
        # 必须把该课程项置为 None 让 manager 跳过，否则第一次 reset 时
        # terrain_levels_vel 访问 terrain_generator.size 会报 NoneType 错误
        if self.scene.terrain.terrain_generator is None:
            self.curriculum.terrain_levels = None


@configclass
class GO2RobotDemoHeightWideEnv(GO2RobotDemoEnv):
    """阶段2：放宽高度指令范围 [0.20, 0.38]。

    观测/网络结构与阶段1（Go2-velocity-v0）完全一致，只是指令范围不同，
    可直接 --resume --load_run <阶段1运行目录> 热启动。
    上限 0.38：Go2 大小腿各约 0.2 m，站直约 0.40 且受关节软限位约束，0.45 不可达。
    """

    def __post_init__(self):
        super().__post_init__()
        self.commands.height_command.ranges.min_h = 0.20
        self.commands.height_command.ranges.max_h = 0.38


@configclass
class GO2RobotDemoHeightTwoEnv(GO2RobotDemoEnv):
    """两档离散高度任务：0.25 m 趴下走 / 0.35 m 正常走。

    观测维度、网络结构、奖励项与 GO2RobotDemoEnv 相同，仅把高度指令改为离散采样，
    可直接用 height_s2 的 checkpoint 热启动。
    """

    def __post_init__(self):
        super().__post_init__()
        self.commands.height_command = mdp.DiscreteHeightCommandCfg(
            asset_name="robot",
            resampling_time_range=(10.0, 10.0),
            debug_vis=False,
        )
        # 两档仅差 0.1 m：std=0.1 时站错档仍能拿 exp(-1)≈0.37 的奖励，区分度偏弱。
        self.rewards.track_base_height.params["std"] = 0.06


@configclass
class GO2RobotDemoHeightTwoTurnEnv(GO2RobotDemoHeightTwoEnv):
    """两档高度 + 原地转向的混合速度指令任务。

    速度指令分布：约 30% 原地转向（vx=vy=0，wz 随机）、约 68% 正常前进、2% 完全站立。
    高度仍为 0.25 / 0.35 两档离散采样，观测和网络维度不变，可直接从两档高度教师热启动。
    """

    def __post_init__(self):
        super().__post_init__()
        base_velocity = self.commands.base_velocity
        self.commands.base_velocity = mdp.TurnInPlaceVelocityCommandCfg(
            asset_name=base_velocity.asset_name,
            resampling_time_range=base_velocity.resampling_time_range,
            rel_standing_envs=base_velocity.rel_standing_envs,
            rel_turn_in_place_envs=0.30,
            debug_vis=base_velocity.debug_vis,
            ranges=base_velocity.ranges,
            limit_ranges=base_velocity.limit_ranges,
        )
        # 原地转时线速度奖励接近满分，需提高角速度跟踪权重，避免学会“站着不转”。
        self.rewards.track_ang_vel_z.weight = 0.8


@configclass
class GO2RobotDemoHeightTwoCrawlEnv(GO2RobotDemoHeightTwoEnv):
    """第一步验证场景：两档高度 + 固定悬空平板障碍。

    平板下沿净空固定 0.34 m、位于机器人前方 1.5 m（x 范围 0.9~2.1 m），
    两侧有 3.2 m 宽赛道墙；先验证 0.25 m 策略能否从板下通过，再决定随机化范围。
    """

    scene: CrawlSceneCfg = CrawlSceneCfg(num_envs=4096, env_spacing=(60.0, 10.0))

    # 悬空平板在环境局部坐标下的范围 (x_min, x_max, y_min, y_max, 下沿 z)。
    # 放在 env cfg 上而不是 scene cfg 上，避免被 InteractiveScene 当成待 spawn 的资产字段。
    overhead_plate_bounds: tuple[float, float, float, float, float] = (0.9, 2.1, -1.5, 1.5, 0.34)

    def __post_init__(self):
        super().__post_init__()
        # 钻洞任务固定从平板正后方、朝向 +x 出发；默认的 yaw 随机化会让一半环境背对平板。
        self.events.reset_base.params["pose_range"] = {
            "x": (-1.0, -1.0),
            "y": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }


@configclass
class GO2RobotDemoHeightTwoPrivilegedEnv(GO2RobotDemoHeightTwoEnv):
    """平地阶段特权教师环境：两档高度行走 + 187 维头顶净空图（全 clear）。"""

    observations: PrivilegedObservationsCfg = PrivilegedObservationsCfg()


@configclass
class GO2RobotDemoHeightTwoCrawlPrivilegedEnv(GO2RobotDemoHeightTwoCrawlEnv):
    """钻洞阶段特权教师环境：两档高度 + 悬空平板，头顶净空图能看到 0.32 m 板底。"""

    observations: PrivilegedObservationsCfg = PrivilegedObservationsCfg()


@configclass
class GO2RobotDemoAERParkourFlatEnv(GO2RobotDemoEnv):
    """AER 原版步态平地教师：完整沿用 height_s2 的 AER 配置，仅附加特权观测。

    - 观测：AER 252 维（65 本体 + 187 height_scan）+ base_pose 6 + obstacle_info 4
      = 262 维
    - 速度/高度指令：AER body-frame base_velocity + height_command(0.20~0.38)
    - 奖励：AER 原版（机体速度 1.0、角速度 0.5、高度 1.5、能量 0.8 等）
    - 场景：平地，无平板；obstacle_info 全 clear
    """

    observations: AERParkourObservationsCfg = AERParkourObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        # 对齐 AER height_s2 的高度指令范围，而不是 GO2RobotDemoEnv 默认的固定 0.38。
        self.commands.height_command.ranges.min_h = 0.32
        self.commands.height_command.ranges.max_h = 0.32


@configclass
class GO2RobotDemoFlat032PrivilegedEnv(GO2RobotDemoEnv):
    """端到端教师阶段 1：平地固定目标高度 0.32 m，无 height_command。

    观测为 64 维本体 + 187 维头顶净空图（平地全 clear），共 251 维；
    动作直接输出 12 维关节位置。高度只通过奖励约束，不作为观测输入。
    """

    observations: EndToEndPrivilegedObservationsCfg = EndToEndPrivilegedObservationsCfg()
    commands: BaseVelocityOnlyCommandsCfg = BaseVelocityOnlyCommandsCfg()

    def __post_init__(self):
        super().__post_init__()
        # 去掉 height_command 后，高度目标固定在 reward 里。
        self.rewards.track_base_height.func = mdp.track_base_height_target_exp
        self.rewards.track_base_height.params = {"target": 0.32, "std": 0.06}


@configclass
class GO2RobotDemoCrawl032EndToEndEnv(GO2RobotDemoEnv):
    """端到端教师阶段 2：固定悬空平板钻洞，无 height_command。

    观测沿用阶段 1 的 251 维（64 本体 + 187 头顶净空），可直接从平地 0.32 教师热启动。
    平板下沿 0.34 m、x=0.9~2.1；reward 中目标高度在接近/位于平板下方时切到 0.25，
    完全通过后回到 0.32。目标只用于 reward，不进入 policy 观测。
    """

    scene: CrawlSceneCfg = CrawlSceneCfg(num_envs=4096, env_spacing=(60.0, 10.0))
    observations: EndToEndPrivilegedObservationsCfg = EndToEndPrivilegedObservationsCfg()
    commands: CrawlForwardOnlyCommandsCfg = CrawlForwardOnlyCommandsCfg()
    overhead_plate_bounds: tuple[float, float, float, float, float] = (0.9, 2.1, -1.5, 1.5, 0.34)

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_base_height.func = mdp.track_crawl_height_exp
        self.rewards.track_base_height.params = {
            "low_target": 0.25,
            "high_target": 0.32,
            "std": 0.06,
            "approach_distance": 1.0,
            "exit_margin": 0.6,
        }
        # 固定从平板正后方、朝向 +x 出发。
        self.events.reset_base.params["pose_range"] = {
            "x": (-1.0, -1.0),
            "y": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }


@configclass
class GO2RobotDemoCrawlLightweightEnv(GO2RobotDemoEnv):
    """轻量版钻洞教师：航向保持 + 净空课程 0.36 -> 0.34 -> 0.32。

    观测/动作与 flat032 教师一致（251 维，无 height_command），可直接热启动。
    """

    scene: CrawlCurriculumSceneCfg = CrawlCurriculumSceneCfg(num_envs=4096, env_spacing=(60.0, 10.0))
    observations: EndToEndPrivilegedObservationsCfg = EndToEndPrivilegedObservationsCfg()
    commands: CrawlForwardOnlyCommandsCfg = CrawlForwardOnlyCommandsCfg()
    curriculum: CrawlCurriculumCfg = CrawlCurriculumCfg()
    # 初始净空 0.36 m，由 curriculum 在训练中降到 0.32。
    overhead_plate_bounds: tuple[float, float, float, float, float] = (0.9, 2.1, -1.5, 1.5, 0.36)

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_base_height.func = mdp.track_crawl_height_exp
        self.rewards.track_base_height.params = {
            "low_target": 0.25,
            "high_target": 0.32,
            "std": 0.06,
            "approach_distance": 1.0,
            "exit_margin": 0.6,
        }
        self.events.reset_base.params["pose_range"] = {
            "x": (-1.0, -1.0),
            "y": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }


@configclass
class GO2RobotDemoParkourFlatEnv(GO2RobotDemoEnv):
    """Parkour 式教师阶段 1：平地世界系速度跟踪 + 固定 0.32 m 高度目标。

    观测 76 维 = 64 本体 + base_pose 6 + obstacle_info 4（全 clear）+ sidewall 2。
    高度目标只用于 reward，不作为观测输入。
    """

    observations: ParkourTeacherObservationsCfg = ParkourTeacherObservationsCfg()
    commands: WorldForwardCommandsCfg = WorldForwardCommandsCfg()
    rewards: ParkourRewardsCfg = ParkourRewardsCfg()
    sidewall_half_width: float = 20.0

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_base_height.func = mdp.track_base_height_target_exp
        self.rewards.track_base_height.weight = 1.5
        self.rewards.track_base_height.params = {"target": 0.32, "std": 0.06}


@configclass
class GO2RobotDemoParkourFlatAEREnv(GO2RobotDemoParkourFlatEnv):
    """AER 奖励混合实验：平地、不钻洞、76 维观测。

    相比当前 Parkour flat teacher，主要对齐 AER 的正奖励权重：
    - world track_lin_vel_xy: 5.0 -> 1.0
    - track_ang_vel_z: 0.05 -> 0.5
    - energy_new_actual: 0.0 -> 0.8
    - yaw_abs: 重新启用 -0.1，避免世界系速度下学会倒着/侧着走
    - lin_pos_y: 关闭（平地不限制横向位置，只约束机头朝向）
    高度目标仍为固定 0.32。
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy.weight = 2.0
        self.rewards.track_ang_vel_z.weight = 0.5
        self.rewards.energy_new_actual.weight = 0.8
        self.rewards.yaw_abs.weight = -0.2
        self.rewards.lin_pos_y.weight = 0.0


@configclass
class GO2RobotDemoAERCrawlEnv(GO2RobotDemoEnv):
    """AER 教师 crawl 场景：原版 252 维 AER 观测 + supervisor height_command。

    用于验证 height_two_turn_distill 的 teacher 权重能否在 crawl 场景里按高度指令
    下蹲通过 0.34 m 平板；后续也可作为 DAgger 教师采集环境。
    """

    scene: CrawlSceneCfg = CrawlSceneCfg(num_envs=4096, env_spacing=(60.0, 10.0))
    observations: ObservationsCfg = ObservationsCfg()
    commands: AERCrawlCommandsCfg = AERCrawlCommandsCfg()
    overhead_plate_bounds: tuple[float, float, float, float, float] = (0.9, 2.1, -1.5, 1.5, 0.34)

    def __post_init__(self):
        super().__post_init__()
        self.events.reset_base.params["pose_range"] = {
            "x": (-1.0, -1.0),
            "y": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }


@configclass
class GO2RobotDemoAERCrawlNoWallEnv(GO2RobotDemoAERCrawlEnv):
    """无围墙 AER 教师 crawl 场景 + depth camera；后续 DAgger 采集也用它。"""

    scene: CrawlNoWallSceneCfg = CrawlNoWallSceneCfg(num_envs=4096, env_spacing=(60.0, 10.0))


@configclass
class GO2RobotDemoAERDistillEnv(GO2RobotDemoAERCrawlNoWallEnv):
    """DAgger 采集环境：无墙 + 深度相机，teacher 252 / student 61 / depth 48×64。"""

    observations: AERDistillObservationsCfg = AERDistillObservationsCfg()
    events: CrawlThicknessEventCfg = CrawlThicknessEventCfg()


@configclass
class GO2RobotDemoAERDistillRandomHeadingEnv(GO2RobotDemoAERDistillEnv):
    """随机航向的 DAgger 采集环境；板子尺寸/位置保持固定。"""

    commands: AERCrawlRandomHeadingCommandsCfg = AERCrawlRandomHeadingCommandsCfg()


@configclass
class GO2RobotDemoAERDistillRandomSpawnEnv(GO2RobotDemoAERDistillRandomHeadingEnv):
    """随机航向 + 随机出生距离的 DAgger 环境。

    出生 x 在 [-6.0, -0.5] 均匀采样，相对固定平板前沿(0.9 m)的距离为 1.4~6.9 m；
    y 小范围随机 ±0.2 m；yaw 仍为 0，航向由 heading_command 随机。
    注意：student 观测已去掉 base_root_pos；随机出发距离用于进一步打破
    “走固定距离就下蹲”的捷径，迫使策略依赖深度。
    """

    def __post_init__(self):
        super().__post_init__()
        # 给远出生点留出足够时间：plate 前沿 0.9，x=-6 时距离 6.9 m。
        self.episode_length_s = 30.0
        self.events.reset_base.params["pose_range"] = {
            "x": (-6.0, -0.5),
            "y": (-0.2, 0.2),
            "yaw": (0.0, 0.0),
        }


@configclass
class GO2RobotDemoAERDistillRandomSpawnV2Env(GO2RobotDemoAERDistillRandomSpawnEnv):
    """randspawn + 61 维 student + 速度指令 0.0~1.0 的 DAgger 任务。"""

    commands: AERCrawlRandomSpawnV2CommandsCfg = AERCrawlRandomSpawnV2CommandsCfg()


@configclass
class GO2RobotDemoParkourCrawlEnv(GO2RobotDemoEnv):
    """Parkour 式教师阶段 2：加入悬空平板，净空课程 0.40 -> 0.36 -> 0.32。

    观测维度与阶段 1 完全一致（76 维），可从平地教师热启动。
    """

    scene: CrawlParkourSceneCfg = CrawlParkourSceneCfg(num_envs=4096, env_spacing=(60.0, 10.0))
    observations: ParkourTeacherObservationsCfg = ParkourTeacherObservationsCfg()
    commands: CrawlLateralCommandsCfg = CrawlLateralCommandsCfg()
    rewards: ParkourRewardsCfg = ParkourRewardsCfg()
    curriculum: ParkourCrawlCurriculumCfg = ParkourCrawlCurriculumCfg()
    overhead_plate_bounds: tuple[float, float, float, float, float] = (0.9, 2.1, -1.5, 1.5, 0.40)
    sidewall_half_width: float = 1.55

    def __post_init__(self):
        super().__post_init__()
        # 阶段 2：高度目标按平板位置切换：平板区 0.25，其余 0.32。
        self.rewards.track_base_height.func = mdp.track_crawl_height_exp
        self.rewards.track_base_height.weight = 1.5
        self.rewards.track_base_height.params = {
            "low_target": 0.25,
            "high_target": 0.32,
            "std": 0.06,
            "approach_distance": 1.0,
            "exit_margin": 0.6,
        }
        # 固定从平板正后方、朝向 +x 出发；后续可再随机化。
        self.events.reset_base.params["pose_range"] = {
            "x": (-1.0, -1.0),
            "y": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
