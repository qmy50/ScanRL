"""给 go2_ros_tutorial.usda 应用方案 B：训练场景物理对齐。"""
import re

SCENE = '/workspace/go2_demo/deploy/go2_ros_tutorial.usda'
s = open(SCENE).read()
orig_len = len(s)

# ---------- 1. PhysicsScene 补齐 Isaac Lab 训练默认参数 ----------
s = s.replace('''def PhysicsScene "PhysicsScene" (
        prepend apiSchemas = ["PhysxSchemaPhysxSceneAPI"]
    )
    {
        # 对齐训练: sim.dt = 0.005 (200Hz 物理, decimation 4 → 50Hz 策略)
        int physxScene:timeStepsPerSecond = 200
        vector3f physics:gravity = (0, 0, -9.81)
    }''',
'''def PhysicsScene "PhysicsScene" (
        prepend apiSchemas = ["PhysxSchemaPhysxSceneAPI"]
    )
    {
        # 对齐训练: sim.dt = 0.005 (200Hz 物理, decimation 4 → 50Hz 策略)
        int physxScene:timeStepsPerSecond = 200
        vector3f physics:gravity = (0, 0, -9.81)
        # 对齐训练 Isaac Lab SimulationCfg 默认 PhysX 场景参数
        bool physxScene:enableGPUDynamics = 1
        bool physxScene:enableStabilization = 1
        bool physxScene:enableCCD = 0
        uniform token physxScene:solverType = "TGS"
        float physxScene:bounceThresholdVelocity = 0.5
        float physxScene:frictionOffsetThreshold = 0.04
        float physxScene:frictionCorrelationDistance = 0.025
    }''')

# ---------- 2. 出生高度 0.40 → 0.38 (训练 init_state.pos z) ----------
s = s.replace('double3 xformOp:translate = (0, 0, 0.4)',
              'double3 xformOp:translate = (0, 0, 0.38)')

# ---------- 3. 关节 over 块补充: 速度上限30 + 目标位置=默认蹲姿 + 初始状态 ----------
DEFAULT = {'hip': 0.0, 'thigh': 0.8, 'calf': -1.5}
for jtype, q0 in DEFAULT.items():
    pat = re.compile(
        r'(over "[^"]*' + jtype + r'_joint"\s*\{[^}]*?float drive:angular:physics:maxForce = 23\.5)\s*\}')
    def repl(m):
        return (m.group(1) +
                f'\n                float drive:angular:physics:maxJointVelocity = 30'
                f'\n                float drive:angular:physics:targetPosition = {q0}'
                f'\n                float drive:angular:physics:targetVelocity = 0'
                f'\n                float state:angular:physics:position = {q0}'
                f'\n            }}')
    s, n = pat.subn(repl, s)
    print(f'{jtype}_joint: 改了 {n} 个 (期望 4)')

# ---------- 4. 在 over "joints" 结束后插入 base + 全部 body 的 over ----------
bodies = ['base'] + [f'{leg}_{part}' for leg in ('FL','FR','RL','RR')
                     for part in ('hip','thigh','calf','foot')] + ['Head_upper','Head_lower']
body_overs = '\n'.join(
    f'''        over "{b}"{' (prepend apiSchemas = ["PhysxSchemaPhysxRigidBodyAPI"])' if b != 'base' else ''}
        {{
            float physxRigidBody:maxDepenetrationVelocity = 1
            float physxRigidBody:maxLinearVelocity = 1000
            float physxRigidBody:maxAngularVelocity = 1000
        }}''' for b in bodies)

articulation_over = '''        over "base"
        {
            # 对齐训练 articulation_props
            bool physxArticulation:enabledSelfCollisions = 1
            int physxArticulation:solverPositionIterationCount = 4
            int physxArticulation:solverVelocityIterationCount = 0
        }'''

# 找 over "joints" {...} 块的结束: 用最后一个 calf over 的收尾 + joints 块闭合
marker = '''                float state:angular:physics:position = -1.5
            }
        }'''
assert s.count(marker) == 1, f"joints 块结尾标记异常: {s.count(marker)}"
s = s.replace(marker,
'''                float state:angular:physics:position = -1.5
            }
        }

''' + articulation_over + '''

''' + body_overs)

open(SCENE, 'w').write(s)
print(f'完成: {orig_len} → {len(s)} 字符')
