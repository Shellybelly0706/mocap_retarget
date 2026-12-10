# Neon with markers

独立版本：`neon_with_markers.xml`；检查场景：`scene_with_markers.xml`。
原来的 `neon.xml`、`scene.xml`、眼镜网格以及相机/IMU 变换均保持不变。

- 3 个标记球（保留编号 1、2、4），直径 10 mm；球心沿每个圆形安装底座的外法线偏移 8.5 mm，球底间隙 3.5 mm。
- 测试时有意移除了最长外伸杆上的 3 号标记球及其跟踪 site；杆、螺栓、螺母保留。该底座比其他底座向外多伸出 12 mm。`marker_mount.json` 保留四个源 CAD 安装位置，并用 `marker_present` 标明实际标记球是否存在。
- 黑色载板和红色夹块来自 Onshape 的原始 `neon_holder_m4`，包含 3 个零件。
- 镜腿铰链转轴中心线到红色夹块前端，沿镜腿向后相距 8 mm。轴线取自前镜框安装侧 4 个同轴、半径 0.65 mm 的圆柱轴承面，详见 `marker_mount.json`。此基准替代此前的“前镜框后表面到夹块 10 mm”。
- 简化的 M4x12 螺栓与 M4 六角螺母用于显示；未建螺纹/驱动槽，球内螺纹深度未测量，不作为加工或采购图。
- 三个球心分别有 `neon_marker_1_center`、`neon_marker_2_center`、`neon_marker_4_center` site，方便跟踪/标定；不重编号。
- 标号按源 CAD 的 Z 从前到后排序，仅为模型内编号，不假设对应任何动捕系统 ID。
- 延续现有 Neon 的视觉参考模型设置：不新增质量、惯量或碰撞。

运行：在项目根目录执行

```bash
python -m mujoco.viewer --mjcf assets/neon/scene_with_markers.xml
```

球心最终坐标和安装基准保存在 `marker_mount.json`，单位为米。

`neon_with_markers_preview.png` 已按当前三球配置重新渲染；`marker_mount_validation.json` 保留移除前的四球几何检查，当前配置以 XML 为准。
