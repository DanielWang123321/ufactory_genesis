# UFACTORY 六维力矩传感器（AI1500）

[English](README.md)

适用于 **xArm5 / xArm6 / xArm7 / UF850** 末端工具法兰（`flange: xarm`，ISO 9409-1-50-4-M6；**不兼容 Lite 6**）的 UFACTORY AI1500 六维力矩传感器。

## 机械与惯量参数

坐标系 `ft_sensor_ai1500` 原点位于机械臂末端法兰中心（`z = 0`，`+Z` 朝外）。

- **默认 TCP 偏移（官方）**：`[0, 0, 58.6, 0, 0, 0]`（mm / deg；下游部件装在 `+58.6 mm` 输出面并在此基础上叠加）
- **TCP 负载与质心（官方）**：`0.6 kg`，质心 `[0, 0, 22]` mm（含安装紧固件）
- **外形包络（STEP 导出）**：`Ø77.6 mm`，`z ∈ [-5.0, +58.6] mm`（底面定位止口至 `-5.0 mm`，安装裙边 `-3.0…0 mm`）
- **URDF 近似惯量**（按均匀圆柱体 `R = 38.8 mm`、`H = 63.6 mm` 估算，非实测）：`ixx = iyy = 0.000428064`、`izz = 0.000451632 kg·m²`，非对角项为 `0`
- **URDF 参考坐标系**：`ft_sensor_ai1500_flange_mount`（`z = 0`）、`ft_sensor_ai1500_output` 与 `ft_sensor_ai1500_measurement`（`z = +58.6 mm`）

## 堆叠顺序

由于 AI1500 底部安装裙边（`r ∈ [31.5, 38.8] mm`，`z ∈ [-3.0, 0.0] mm`）包裹机械臂法兰，相机支架不能垫在传感器下方。下游部件统一按以下顺序串联安装于 `ft_sensor_ai1500_output`：

`arm flange -> ft_sensor_ai1500 (+58.6 mm) -> [camera_stand (+3.0 mm) + camera] -> [robotiq_mounting (+11.0 mm)] -> end_effector`

> **真机提示**：当在 AI1500 下游加装相机支架/相机时，其质量由传感器承载并需在 `iden_ft_sensor_load_offset` 辨识中一并计入；请固定好相机线缆以减少拖拽扰动。

## 传感器规格（参考）

- **采样频率**：`200 Hz`
- **额定测量范围**：`±400 N`（`Fx/Fy/Fz`）、`±20 N·m`（`Tx/Ty/Tz`）
- **安全过载极限**：`±600 N`、`±30 N·m`
- **分辨率**：`0.4 N`（力）、`0.01 N·m`（力矩）

## 真机验证与静态观测

### 裸传感器功能验证（`xArm6`，控制器 `v2.8.2`，AI1500 `v1.1.1`）

- **通过 `ufactory-ft-sensor-check`（原 `scripts/ft_sensor_check.py`）验证**：裸传感器通信、`enable`/`disable`、序列号与固件版本回读、静态置零（置零前后各读取一次外力进行核对，并非定时采样噪声测量）、导纳持位（`ft_mode=1`）以及恒力模式（`ft_mode=2`，`coord=TOOL`，`f_ref=-2 N`）。
- **通过额外真机 SDK 测试验证**：`J5 ±45°` 倾转重力符号约定（即输出面所受外力在工具坐标系下的表达，`+Z` 朝外；按重力增量反推裸传感器远端端盖等效质量约 `154 g`）与恒力闭环运动方向/增益（`f_ref=-2 N`、`kp=0.005` 时沿工具 `-Z` 轴移动约 `2.0 mm/s`）。
- **待完成**：下游挂载工具后的负载辨识（`identify-load`，需在传感器输出端安装有效外负载）以及动力学惯量标定。

### 静态保持观测（`xArm7`，控制器 `v2.8.2`，裸 AI1500）

- **数据集**：[`datasets_ft_static/ai1500_xarm7/20261216_142506`](https://github.com/DanielWang123321/ufactory_dynamics_dataset/tree/main/datasets_ft_static/ai1500_xarm7/20261216_142506)（两段各约 30 s 静止保持，分别采集 `5,947` / `5,946` 帧，TCP 30000 端口平均上报频率约 `198.2 Hz`，同时记录原始 `raw` 与控制器处理后的外力 `external` 两路通道，未追加软件滤波）。
- **通道说明**：
  - `raw`（`ft_raw_force` / `get_ft_sensor_data(is_raw=True)`）：控制器直接上报的原始六维力/力矩，保留静态零偏与重力分量，未经控制器负载/偏置补偿和外力通道滤波。
  - `external`（`ft_ext_force` / `get_ft_sensor_data(is_raw=False)`）：经控制器内部滤波、零偏扣除与工具负载重力补偿后的外力/外力矩（导纳/恒力控制与 `ufactory-ft-sensor-check zero` 均使用该通道）。
- **`0 g` 段内样本标准差（分母 `n - 1`）**：
  - `Fx`：`raw` `0.0652 N` / `external` `0.0308 N`
  - `Fy`：`raw` `0.0617 N` / `external` `0.0294 N`
  - `Fz`：`raw` `0.0487 N` / `external` `0.0233 N`
  - `Tx`：`raw` `0.00099 N·m` / `external` `0.00047 N·m`
  - `Ty`：`raw` `0.00107 N·m` / `external` `0.00050 N·m`
  - `Tz`：`raw` `0.00150 N·m` / `external` `0.00070 N·m`
- **单次 `50 g` 加载对比**（传感器 `+Z` 朝上，先采 30 s 空载，间隔 `88.4 s` 放置 50 g 砝码后再采 30 s，未做卸载复测）：`raw` 与 `external` 通道的 `Fz` 均值均变化 `−0.5073 N`（标准重力下 50 g 理论值为 `−0.4903 N`）。
- **适用范围**：上述标准差反映该套机械臂与传感器在 30 s 静止时段内的整体波动；由于仅完成一次加载对比且未复测卸载后的空载读数，无法区分零点漂移与载荷响应。这些记录不替代官方规格，也不能作为重复性、准确度、噪声指标或最小可检测力的依据。

## 文件说明

```
ft_sensor_ai1500/
├── ft_sensor_ai1500.urdf
└── meshes/
    ├── collision/ft_sensor_ai1500_col_00.stl
    └── visual/
        ├── ft_sensor_ai1500.glb
        └── ft_sensor_ai1500.stl
```

- `ft_sensor_ai1500.urdf`：部件 URDF（GLB 视觉模型 + 1 个凸包碰撞体 + 参考坐标系）
- `meshes/collision/ft_sensor_ai1500_col_00.stl`：水密凸包（48 顶点、92 三角面）
- `meshes/visual/ft_sensor_ai1500.glb`：多材质 Draco 压缩 GLB
- `meshes/visual/ft_sensor_ai1500.stl`：合并后的米制视觉 STL（`visual="stl"`）

## 来源

通过 `dev/accessories/ai1500/export_ft_sensor_ai1500.py`（维护者本地工具，未包含在公开仓库中）从复制自 `ufactory_mujoco` 的冻结源快照（`model.glb`、`collision.json`，衍生自 `6 Axis Force Torque Sensor(AI1500)_20260413.STEP`，已通过 SHA-256 校验）导出。
