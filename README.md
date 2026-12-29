# CoNest Fit

面向 **Sipeed MaixCAM2（松果 CAM）** 的**纯视觉、零穿戴、多人健身房目标锁定与 AI 自动计组**独立应用（`MaixApp ID: conest_fit`）。

> 撸铁大重量力竭或组间闲聊时，经常忘记“刚才做到了第几组”；现有运动手环/手表大多仍需手动点开始、暂停和翻菜单选动作。**CoNest Fit** 将一台架在旁边的 MaixCAM2 变成纯视觉 AI 健身记录员——不戴手环、不碰手机、无需语音指令，自动识别你是否在练、在练什么动作，并实时记录每组起止时间、组数与组间休息节奏。

---

## 核心特性

1. **多人健身房精准锁人（板端 AX630C NPU 本地运行）**
   - 对齐 MaixCAM2 原生最高 RGB888 摄像头分辨率 **`1280×720`**，`YOLO11-Pose`（17 点 COCO 骨骼）与 `FaceRecognizer` 同驻运行（实测板端 CMM 仅占 `170 MB / 512 MB`）。
   - 一键录入本人人脸特征保存在设备本地 `/var/lib/conest-cam/fit_faces.bin`（`0600`，永不出板端）；识别到的其他健身房成员自动标记为 `bystander` 并剔除。
   - **双层外观 + 位移跳框门控**：当目标转身、卧推或趴地看不到正脸时，结合躯干外观直方图无缝续接；当多人贴脸前景穿越导致目标框单帧剧烈跳变时，自动拦截并重置运动幅度窗口，防止路人劫持或阻断休息闭环。

2. **端云协同动作识别与标准库收敛**
   - **端侧零 Token 切组**：基于锁定目标的归一化肢体速度、滚动动作幅度与低占空比迟滞，自动切分「起势 → 正在练习 → 组间休息」，兼容慢速离心控制与顶峰停顿，同时屏蔽坐姿休息时的零星微动。
   - **云端多帧语义审片**：仅对目标人绿框高分辨率裁切并弱化旁人后，调用 OpenBMB `MiniCPM-V-4.7-35B-A3B`（或任意 OpenAI 兼容多模态视觉接口）核验是否处于正式训练组，自动过滤热身拉伸、泡沫轴、木棍绕肩、喝水、看手机与走动。
   - **收敛至 `one-more-rep` 标准动作库**：内置 80 项核心力量/自重动作（含中文健身房等效别名）+ 1,324 项全库兜底索引 + 8 套常见分化训练计划（源自 MIT 协议 `one-more-rep` 文本结构，不含第三方版权媒体）。

3. **完全独立运行 & 可选 CoNest 联动**
   - 原子落盘至 `/var/lib/conest-cam/fitness_log.json`（`0600`），实时统计每个动作的组数、起止时刻、做功时长、组间歇与估算次数。
   - 内置轻量局域网节奏看板（`http://<CAM_IP>:8091/`）与 640×480 板端触控界面（`录入本人` / `清人脸` / `训练记录` / `新场次` / `退出`）。
   - **可选联动**：若检测到 CoNest 配对信息或环境变量，会自动向 `POST /lan/events` 上报紧凑的结构化 `workout_set` 事件（原始视频帧永不出板端）；未配置 CoNest 时 100% 独立运行。

---

## 仓库结构

```text
CoNest-Fit/
├── app.yaml                # MaixCAM2 应用清单 (id: conest_fit)
├── main.py                 # MaixCAM2 实机入口 (1280x720 采集 + NPU + 触控 UI + :8091 看板)
├── pose_tracker.py         # 多人 YOLO11-Pose + 人脸重识别 + 外观防劫持追踪器
├── workout_engine.py       # 端侧骨骼运动学切组 + 跳框门控 + 云端 VLM 分类收敛
├── exercise_catalog.py     # one-more-rep 动作库加载与确定性收敛
├── catalog_data.json       # 80 核心动作 + 1,324 全库索引 + 8 份分化计划 (MIT 文本)
├── workout_log.py          # 原子日志存储、:8091 局域网看板、可选 CoNest 事件推送
├── fitness_ui.py           # 640x480 触控屏绘制与按键命中检测
├── build_package.py        # 打包便携 MaixCAM2 应用包 (.zip)
├── replay_eval.py          # 离线视频闭环回放评估脚本 (支持板端实机 NPU)
├── test_fitness.py         # 11 项零硬件/零网络确定性单测与集成测试
├── requirements.txt        # 桌面测试依赖 (Pillow + numpy)
├── .env.example            # 运行时环境变量示例
└── THIRD_PARTY_NOTICES.md  # 第三方开源协议与模型说明
```

---

## 依赖说明

- **桌面端运行单测与打包**：Python 3.10+、`Pillow>=10.0.0`（`numpy>=1.24.0` 可选加速，无 `numpy` 时自动退回纯 Python）。无需 MaixPy 硬件、无需网络或 API Key。
- **MaixCAM2 实机运行**：
  - 使用设备出厂预装的 `maix`（MaixPy）、`Pillow`、`numpy`。
  - 依赖设备 `/root/models/` 下预装（或从 Sipeed ModelZoo 获取）的 NPU 模型文件（本仓库**不**随仓分发模型权重）：
    - 姿态模型：`/root/models/yolo11s_pose.mud`（或 `/root/models/yolo11n_pose.mud`）
    - 人脸检测：`/root/models/yolo11s_face.mud`（或 `/root/models/yolov8n_face.mud`）
    - 人脸特征：`/root/models/insghtface_webface_r50.mud`（沿用板端默认拼写；可通过环境变量覆盖）
- **云端视觉识别（可选自定义端点）**：默认对接 OpenBMB MAP（`MiniCPM-V-4.7-35B-A3B`），支持通过环境变量切换为任意 OpenAI 兼容多模态视觉接口。

---

## 快速开始

### 1. 桌面端离线测试与构建安装包

```bash
pip install -r requirements.txt

# 运行 11 项离线单元测试（零网络、零 MaixPy 依赖）
python test_fitness.py

# 构建 MaixCAM2 应用包
python build_package.py dist/CoNest-Fit-0.1.0.zip
```

### 2. 部署到 Sipeed MaixCAM2

1. 从 [Releases](https://github.com/cc8887/CoNest-Fit/releases) 下载 `CoNest-Fit-0.1.0.zip`（或使用上一步本地构建的压缩包）。
2. 解压至 MaixCAM2 的 `/maixapp/apps/conest_fit/` 并刷新应用列表：
   ```bash
   mkdir -p /tmp/fit_stage
   python3 -c "import zipfile; zipfile.ZipFile('/tmp/CoNest-Fit-0.1.0.zip').extractall('/tmp/fit_stage')"
   rm -rf /maixapp/apps/conest_fit
   mv /tmp/fit_stage/apps/conest_fit /maixapp/apps/conest_fit
   chmod +x /maixapp/apps/conest_fit/main.py
   python3 /maixapp/apps/gen_app_info.py
   ```
3. 在板端配置你的视觉大模型 API Key（权限 `0600`，不要写入代码）：
   ```bash
   mkdir -p /var/lib/conest-cam
   printf '%s\n' 'YOUR_API_KEY' > /var/lib/conest-cam/map.key
   chmod 600 /var/lib/conest-cam/map.key
   ```
4. 从 MaixCAM2 桌面点击 **CoNest Fit** 启动（注意先退出其他正在占用摄像头/屏幕的应用）。
5. 面对镜头点击屏幕左下角 **`录入本人`** 建档，随后即可开练；手机同局域网访问 `http://<CAM_IP>:8091/` 可查看实时状态与动作节奏明细。

### 3. 环境变量配置

完整示例见 [.env.example](.env.example)：

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `VLM_API_KEY` / `MAP_API_KEY` | 读取 `/var/lib/conest-cam/map.key` | 云端视觉大模型 API Key |
| `VLM_API_ENDPOINT` | `https://api.modelbest.cn/v1/chat/completions` | OpenAI 兼容多模态聊天接口地址 |
| `VLM_CLASSIFY_MODEL` | `MiniCPM-V-4.7-35B-A3B` | 主审片与动作收敛模型名 |
| `VLM_SCOUT_MODEL` | `MiniCPM-V-4.7-1B` | 可选轻量哨兵模型名 |
| `CONEST_FIT_DATA_DIR` | `/var/lib/conest-cam` | 人脸特征库与训练日志保存目录 |
| `CONEST_FIT_PORT` | `8091` | 局域网节奏看板端口 |
| `CONEST_FIT_POSE_MODEL` | 自动探测 `/root/models/yolo11{s,n}_pose.mud` | 覆盖板端姿态模型路径 |
| `CONEST_BASE_URL` / `CONEST_DEVICE_TOKEN` | 未设置（独立运行） | 可选：向 CoNest 推送 `POST /lan/events` |

### 4. 板端视频闭环回放评估

```bash
python3 replay_eval.py \
  --video /path/to/workout_720p.mp4 \
  --target-face /path/to/target_face.jpg \
  --width 1280 --height 720 --fps 4 \
  --pose-model /root/models/yolo11n_pose.mud \
  --output /tmp/report.json
```

---

## 隐私与安全设计

- **人脸特征不出设备**：录入特征仅存于本地 `0600` 文件，不上传云端。
- **训练日志本地原子持久化**：默认 `0600` 权限，防断电损坏。
- **最小化视觉上传**：仅在端侧检测到完整疑似训练组时，才将最多 8 帧目标绿框裁切图发往用户配置的 VLM 接口；不录制、不持久化、不回传原始视频流。

---

## 开源协议与致谢

本项目采用 [MIT License](LICENSE) 开源；第三方数据集与模型声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
