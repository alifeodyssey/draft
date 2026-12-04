# Galileo X 四关节轮足概念模型

这是用户指定拓扑的概念模型，不是商业 Galileo X 的尺寸复刻。旧球足模型的生成
目录继续保留；当前配置为 `J1 pitch -> J2 局部 yaw -> J3 pitch -> J4 连续轮轴`。

## 运行与编辑

在 Conda `joint` 环境和 Draft 仓库目录运行：

```powershell
python -X utf8 scripts/generate_robot.py --robot galileo_x
python -X utf8 scripts/robot_tuner.py
python -X utf8 scripts/inspect_galileo_x.py generated/galileo_x_<timestamp> --render
```

编辑器选择 `galileo_x`，从 `New from defaults` 新建当前轮足设计，或加载本轮保存
的新设计。`Generate` 会更新当前输出目录；要保留旧球足或旧参数，先新建/另存设计。
编辑器将各机器人最后成功加载的 `Folder` 写入 `generated/.editor-selection.json`。
重启后优先恢复上次项目，缺失或无法加载时会选择最新可加载的项目。
没有项目时保持空选项，用 `New from defaults` 新建。
旧生成目录不会自动升级。迁移旧设计时只带入机体、腿长、斜角、姿态、限位、颜色及
轮胎等非电机独立输入；使用当前型号映射和派生表达式，不带入旧 L 类或 `j*_mot: L`，
也不要让旧球足或旧电机包络表达式覆盖新高度。

首次打开时，`Compact Mode` 显示三维视口和 `Pose Editor`。在 `View` 中勾选
面板，或用 `Full Mode` 显示完整界面。点击面板标题可折叠内容，`Hide` 隐藏整块
面板，可在菜单中勾选恢复。隐藏全部编辑面板后，页面会提供 `Show Pose Editor`
和 `Restore Compact Layout`。浏览器分别记住两套布局。重新显示三维视口时，
视口会重新连接当前模型。

暂停物理运行后，在 `Torso Pitch` 拖动滑块，或输入 −180° 至 +180° 的角度并按
Enter。步长为 0.5°。正角绕世界 +Y 轴使机头向下。`Pitch Reset` 将 Pitch
归零，保留基座位置和腿关节角。四条腿的 J1、J2、J3 在 `Leg Joints` 中分组。
同一区域的 `Base Z` 显示基座的世界 Z 坐标，滑块按 1 mm 调整，也可直接输入小数。
保存姿态时以 m 记录。下方使用 MuJoCo 的轮胎、躯干与地面接触报告穿透，
超过 2 mm 时显示部件及深度。

用 `Save Pose` 为当前姿态命名。姿态保存在所选设计目录的 `poses.json` 中，
包括浮动基座位置、四元数和全部关节角。在 `Pose to load` 中选择已保存姿态或
模型自带关键帧，再点 `Load Pose` 读取。工具栏的 `Save…` 用于另存设计参数。
`Reset pose` 恢复原生 `standing` 关键帧，`Zero pose` 检查机械零位。

`Simulation Settings` 提供 `Simulate`、`Stop physics` 和四轮独立预览。
角速度范围取模型的速度能力元数据，界面只对显示相位取模。`Stop wheel preview`
清零四个预览速度。切换模型、读取或重置姿态及进入物理运行也会清零轮速。
停止物理运行时恢复站姿。

## 结构、轴向和质量

采用 `+X` 向前、`+Y` 向左、`+Z` 向上：

```text
torso + J1 定子（躯干前后 x 端面）
  J1 -y（躯干高度中心 z=0）：转子 + 同轴外展连杆 + J2 定子
    J2 左 -z / 右 +z：转子 + 轴向连接件 + 固定斜接大腿 + J3 定子
      J3 +y：外侧输出连接件 + 外侧小腿 + 末端外侧 J4 定子
        J4 +y：外侧车轮，连续旋转
```

前后腿结构同向，左右装配镜像；J1/J3/J4 的轴正方向前后左右一致。J1 正转向机头
摆腿，J2 正转外展，J3 负转屈膝。J4 正转在站姿下对应向 `+X` 滚动。
J4 始终平行于 **J3 的局部 pitch 轴**；J2 转动会带着膝轴和轮轴一起转向，不能
将其理解为任意姿态下始终沿躯干或世界 Y。固定大腿斜角不改变 J2 轴线。

J3 轴心保留在大腿末端，小腿中心线向外偏移
`J3_length/2 + clearance + shank_radius`。轮毂中心向小腿外侧偏移
`shank_radius + clearance + wheel_width/2`，保证轮侧面和小腿有净空。
小腿长度定义为 J3 与 J4 平行轴之间的垂直距离；轴向偏置不增加这段结构长度。
连接件与小腿共用原有 `shank` 结构趋势质量，按现有长度分配规则计重。

每腿四个电机整体包络各计一次质量，归属上游刚体；J4 电机随小腿运动，净车轮
质量随 J4 转动。沿用 Draft 的整体执行器与反射惯量简化，没有实测定转子拆分数据。
轮胎采用带碰撞的圆柱和净质量等效惯量；转动标记无质量、无碰撞。
J1/J2/J3 使用 `motor_catalog.json` 中的 JM150/JM100/JM250，质量和圆柱尺寸按
用户提供的数据表固定；J4 沿用 AK70-10。反射惯量仍由现有趋势估算，中心孔径与
内/外转子类型保留为元数据，外包络碰撞不建孔。资料图片位于工作区 `motor/`，
本地电机表保存图片哈希及数据来源，不更改原论文的 114 款电机数据。

## 躯干顶部载荷

`payload_mass_kg` 默认为 60 kg，`payload_lx`、`payload_ly`、`payload_lz` 默认是
0.30、0.25、0.10 m。均匀箱体在躯干顶部居中固定，其质量与惯量参与动力学，
碰撞几何随躯干运动。设置 `payload_mass_kg: 0` 可移除箱体。
`feasibility_report.yaml` 的 `mass_kg.payload` 单独列出载荷质量。

暂停物理运行后，可从 `View → Top Payload` 装卸箱体。卸载会重新生成当前设计，
保留编辑中的姿态。再次启动 `Simulate` 时，使用已移除箱体及其碰撞几何、质量
和惯量的模型。重新装载时恢复上次的正载荷质量，保留箱体尺寸。

带载起立沿用 MATLAB 导出的几何参数和 `standup_reference.csv`。
使用默认载荷时直接以 MATLAB 的 JSON 作为 `--overrides`。
自定义工况时，将载荷参数与 MATLAB 几何参数一起写在同一份覆盖文件中。
生成模型后将其目录和轨迹 CSV 传给 `scripts/simulate_galileo_standup.py`。
起立结果默认写入 `eval_results/galileo_x/<设计目录>/standup/<运行时间>/`。
设计 MJCF、参数与 `poses.json` 保存在原设计目录。
逐步日志中的 `hardware_ground_normal_n` 和摘要中的 `hardware_floor_contact`
记录膝部等非轮部件是否分担地面载荷。

## MATLAB 多关键帧起立

在 Vitruvio 使用 `exportGalileoMuJoCoReference(S.motion)` 导出原始
`keyframe_trajectory.mat` 中的运动。用 `exportGalileoDraftDesign()` 导出设计 JSON。
将设计 JSON 复制到另一个目录，保留文件名 `galileo_x_override.json`，
在副本中设定 `"payload_mass_kg": 0`。在 Draft 根目录运行以下 PowerShell 命令，
将两个路径替换为本次文件。Python 路径对应本机的 Conda `joint` 环境。

```powershell
$python = 'D:\software\dev\conda\envs\joint\python.exe'
$design = '<空载 galileo_x_override.json 路径>'
$reference = '<mujoco_reference.csv 路径>'
$model = Join-Path (Get-Location).Path ('generated\biped_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
& $python -X utf8 scripts/generate_robot.py --robot galileo_x --overrides $design --output-dir $model --fixed-output-dir
& $python -X utf8 scripts/simulate_galileo_standup.py $model $reference --mode reference --wheel-mode passive
& $python -X utf8 scripts/simulate_galileo_standup.py $model $reference --mode reference --wheel-mode locked
```

通用模式至少读取两个采样点，从 CSV 第一行设置自由基座和 J1–J4 初始角，初速度为零。
CSV 的 J4 初始列为 `<leg>_j4_initial_rad`，程序只读取首行的这四个值。
J1–J3 的 PD 伺服跟踪角度和角速度，躯干轨迹由重力、接触和关节驱动决定。
两种模式都保留轮地接触。`passive` 允许轮轴被动滚动，`locked` 以关节等式约束
将轮轴保持在初始角度，并单独记录约束反力矩。J4 的执行器输出在两个模式均为零。
原有启动方式默认使用 `--mode legacy --wheel-mode passive`，检查 crouched 和
standing 端点。

通用模式在积分前检查空载、MATLAB 交换版本、腿长、J1 壳体净距、JM 配置、质量、
关节轴方向与限位。设计 JSON 默认取场景旁的 `galileo_x_override.json`，也可由
`--matlab-design` 指定。总质量允许 0.001 kg 的绝对误差，超差时程序给出两边
质量并退出。

- `standup_dynamics.csv` 记录关节施加力矩、PD 请求力矩和跟踪误差、轮胎法向力与
  滑移速度、硬件接触力、实际与参考躯干姿态。跟踪误差为实际角度减参考角度。
  `*_j4_locked` 为锁止状态，`*_j4_lock_torque_nm` 为等式约束反力矩。
- `motor_torques.png` 绘制 12 个 J1–J3 的施加力矩。`base_tracking.png` 比较
  MATLAB 与 MuJoCo 的基座 XYZ 和 Pitch，Pitch 以抬头为正。
- `standup_summary.json` 记录模型核对、最后一个参考时刻的跟踪误差、扭矩峰值及接触统计。

## 起立动作与力矩回放

将生成的 `scene.xml` 与同一工况的 `standup_dynamics.csv` 传给回放脚本。
`$galileoScene` 和 `$galileoDynamics` 分别指向这两个文件。

```powershell
python -X utf8 scripts/render_galileo_standup.py $galileoScene $galileoDynamics --play
```

默认把 `standup_replay.mp4` 和 `standup_replay.html` 写入动力学结果旁的 `replay` 目录。
读取旧设计目录里的动力学 CSV 时，回放也写入 `eval_results`。
打开 HTML 可播放、暂停、拖动进度和全屏。支持用 `--output-dir` 指定新的输出目录。
渲染使用 MuJoCo、Matplotlib 和 FFmpeg。FFmpeg 可通过 `--ffmpeg` 指定，也可从
`PATH` 或 Python 的 `imageio-ffmpeg` 获取。

脚本按编译模型的关节地址恢复每条记录的 23 个位置坐标，包含浮动躯干的 wxyz
四元数和四个 J4 轮轴角。默认按 60 fps 取最近的已记录样本并保留首尾姿态，
可用 `--fps` 调整。上方的模型、下方的关节输出力矩和时间游标共用同一个样本。

## 当前默认参数与来源

| 参数 | 当前默认值 | 来源 |
|---|---|---|
| 机体长宽高 | 0.5 / 0.30 / 0.20 m | 用户指定厚度 200 mm；J1 保持躯干高度中心 z=0 |
| 躯干倒角系数 | 0.1 | 用户指定 |
| 大腿 / 小腿长 | 0.26 / 0.24 m | 与 MATLAB 版本对齐 |
| 大腿固定斜角 | 30 deg | 用户保存设计，显式转为 rad |
| 站姿 J1 / J2 / J3 | -20 / 0 / -100 deg | J3 默认 `2*(standing_j1_deg-thigh_cant_deg)`，也可独立调整 |
| J1 / J2 / J3 行程 | [-2.5,2.5] / [-pi/2,pi/2] / [-2.8,pi/2] rad | 保留原概念验证行程 |
| J4 | 无角度限位 | 用户指定连续旋转 |
| J1 电机 | JM150，150 N·m（10s）、150.6 rpm、30:1 | 用户数据表与近似数字化曲线 |
| J2 电机 | JM100，100 N·m（10s）、159.3 rpm、36:1 | 用户数据表与近似数字化曲线 |
| J3 电机 | JM250，250 N·m（10s）、145 rpm、25:1 | 用户数据表与近似数字化曲线 |
| J4 电机 | AK70-10，24 N·m、32.46 rad/s、10:1 | 用户指定；独立 J4 类，目录锚定 |
| 装配净空 / 胎厚 | 5 / 15 mm | 可调示例 |
| 轮半径 / 轮宽 | 64.5 / 60.25 mm | `J4_radius+clearance+tire_thickness` / `J4_length+2*clearance` |
| 净车轮质量 | 0.5 kg/个 | 可调示例，不含电机 |

四组 `J*_motor_mode` 均为 `torque_speed`。JM 系列转速从用户曲线的 rpm 显式
转换到 rad/s，并分别保留数据表的空载转速下限；两种来源数值不互相覆盖。
型号通过 `J1_motor: JM150` 等字段声明，`j1_mot: J1` 等字段绑定关节角色。
数据表包络与质量：JM150 为 Ø75×80 mm、0.800 kg；JM100 为 Ø75×55 mm、
0.590 kg；JM250 为 Ø90×80 mm、1.150 kg；AK70-10 为 Ø89×50.25 mm、0.521 kg。
16 个电机共计 12.244 kg。摩擦 0.1、阻尼 0.01 继续作为示例损耗输入。
固定数据表电机的尺寸、工作点和质量不能通过设计滑块缩放；改选另一个 JM 型号时
重新载入该型号的物理参数。普通目录锚定和群体趋势仍保留原有参数化行为。

JM100/JM150/JM250 的连续力矩为 30/45/80 N·m，10s 峰值为 100/150/250 N·m，
3s 峰值为 140/210/350 N·m。默认关节限幅采用 10s 峰值。原始电流、效率曲线
完整保存在参数和可行性报告，MuJoCo numeric 输出每关节的力矩-角速度点及三档
力矩限值。曲线只在采样域内分段线性插值，不补造零速点或外推；峰值功率采用采样
点的 `torque*speed` 最大值。图像数字化是近似数据，不等于热模型验证，也没有运行时
10s/3s 计时保护。原始额定功率和效率等额定参数另行保留。

为避免较厚的 JM250 在坐下时碰到躯干，外展连杆同时按 J2 半径和 J3 轴向
半长取包络净空，默认从 82.5 mm 增至 90 mm；J1 没有抬高。

`standing_height` 是机械零位根高度，`standing_pose_height` 是站姿根高度，分别
按对应 FK 与轮半径计算；J4 的零位和站姿初值均为零。修改角度和杆长后重新生成
会更新高度和关键帧，站姿超限明确报错。

四个原生 MuJoCo `<motor>` 驱动器名为 `fl_j4_drive`、`fr_j4_drive`、
`rl_j4_drive`、`rr_j4_drive`。`data.ctrl[actuator_id]` 输入输出轴力矩 N·m，
传动系数为 1，控制及输出力矩受限于 ±24 N·m。减速比不在驱动器上重复相乘。
32.46 rad/s 是无负载速度元数据，也是编辑器预览速度范围，并非理想 torque motor
的硬速度限制。J1–J3 继续
由消费方提供控制器；本轮不含站姿保持、地面驾驶、RL、优化器或 CAD 导出。

## 坐下检查

运行 `inspect_galileo_x.py`，每次修改参数后重新检查。工具将机体保持水平，从
站姿降至 `torso_lz/2`，J3 插值至 -145°；前段用接地 FK 求 J1，躯干离地最后
50 mm 内平滑增加折叠量，终点 J1=-140°，允许轮子抬起，保留原髋部安装高度。
这些检查角度是可调示例，不是新的关节限位或控制轨迹。

检查步长不超过 0.5°/1 mm，直接计算关键实体之间的距离，绕过默认父子/祖孙
碰撞排除；只列明豁免实际法兰、刚接处和电机嵌套轮毂代理。其余实体保持 5 mm
净空，轮胎和躯干允许接地，其他硬件不允许穿地。无解、超限或干涉返回非零退出码，
并保存错误报告；不截断角度、不移动安装点。

默认模型硬件最小离地间隙约 20 mm；具体腿长设计的轮子抬升量以新报告为准。
`eval_results/galileo_x/<设计目录>/inspection/sitting_clearance.json` 记录最小间隙、几何对、
对应姿态和模型/参数哈希，`sitting_path.csv` 保存完整采样。`--render` 另输出
站姿侧视图、三维图、关节轴图、转轮 GIF 和坐下路径 GIF。

这些是采样几何检查，不证明接触稳定性、承载能力或真实硬件可执行该动作。
当前配置为 `allow_hypothetical: false`，保留严格可行性和装配门槛。通用密度
上限读取原参考目录的全精度值，拟合文件和分位数不变。JM 固定数据表电机按用户
提供的独立规格接入，超出原调查范围会明确记录为参考诊断；不能修改这些固定规格
来获得虚假的轻量化收益。参数化执行器的原有可行性拒绝和装配门槛继续生效。

## 回归测试

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:MPLBACKEND = 'Agg'
python -X utf8 -m pytest -q
```

覆盖连续旋转与独立力矩映射、内外侧装配、质量归属、解析 FK、四腿对称、站姿
与零位、目录边界精度、编辑器锚定保存/加载/生成和预览重置、坐下采样及失败诊断；原 humanoid/quadruped
和论文变体质量断言继续作为回归检查。
