# CoNest Fit

面向 **Sipeed MaixCAM2（松果 CAM）** 的**纯视觉、零穿戴、多人健身房目标锁定与 AI 自动计组**独立应用（`MaixApp ID: conest_fit`）。

> 撸铁大重量力竭或组间闲聊时，经常忘记“刚才做到了第几组”；现有运动手环/手表大多仍需手动点开始、暂停和翻菜单选动作。**CoNest Fit** 将一台架在旁边的 MaixCAM2 变成纯视觉 AI 健身记录员——不戴手环、不碰手机、无需语音指令，自动识别你是否在练、在练什么动作，并实时记录每组起止时间、组数与组间休息节奏。

---

## 项目背景

力量训练的核心在于稳定把控**训练容量（组数 × 次数）**与**组间休息节奏**，但现有方案在真实商业健身房中普遍存在痛点：

- **力竭与闲聊极易忘组数**：大重量力竭喘气或组间与肌友闲聊几句，回到器械前常常忘记刚做完第几组。
- **手环/手表智能程度低**：大多依赖手动点“开始/暂停”与小屏翻菜单选动作，双手沾镁粉或戴护腕/助力带时操作不便，且纯手腕 IMU 难以分辨固定器械与下肢动作。
- **嘈杂多人场景的挑战**：商业健身房音乐嘈杂不适合语音交互；多人走动与落地镜反射容易导致普通视觉方案串人误记。

**CoNest Fit** 通过“**板端 NPU 本地锁人切组 + 云端视觉大模型语义收敛**”的纯视觉端云协同架构，让设备架好即可忘掉操作，专注于每一次发力。

---

## 核心功能

1. **多人健身房一键锁人**（`pose_tracker.py`）
   - 轻触板端屏幕 **`录入本人`** 完成本地人脸建档（`/var/lib/conest-cam/fit_faces.bin`，`0600`，永不出设备）。
   - `YOLO11-Pose`（17 点骨骼）与 `FaceRecognizer` 在板端同驻运行，绿框锁死目标本人，明确标记并剔除其他路人（`bystander`）。
   - 转身、卧推、俯身或趴地看不到正脸时，依托空间连续性与躯干外观特征无缝续接追踪。
2. **全自动切组与运动节奏计时**（`workout_engine.py`）
   - 基于锁定目标的归一化肢体速度与滚动活动占空比，自动切换 `待机观察 → 动作起势 → 正在练习 → 组间休息`，无需按任何按键。
   - 兼容慢速离心下放与顶峰静力停顿，同时屏蔽坐姿休息时的偶发抖动与走动。
3. **AI 动作识别与标准库收敛**（`exercise_catalog.py` + `catalog_data.json`）
   - 自动过滤热身拉伸、泡沫轴、木棍/PVC 杆绕肩、单次拿放哑铃、喝水、看手机与日常非训练行为。
   - 收敛至源自 MIT 协议 `one-more-rep` 的标准动作库：**80 项核心力量/自重动作（含中文俗称别名）+ 1,324 项全库索引 + 8 套分化训练计划**（纯文本元数据，不含第三方版权媒体）。
4. **触控屏 + `:8091` 局域网看板 + 可选 CoNest 联动**（`fitness_ui.py` + `workout_log.py`）
   - 原子落盘 `/var/lib/conest-cam/fitness_log.json`（`0600`），实时汇总各动作组数、起止时间、做功秒数、组间歇与估算次数。
   - 内置轻量网页 `http://<CAM_IP>:8091/` 查看节奏明细并切换训练计划；未配对 CoNest 时 **100% 独立运行**，配对后可选通过 `POST /lan/events` 推送结构化 `workout_set` 事件。

---

## 核心优势

| 对比维度 | 传统运动手环 / 手表 | 手机健身打卡 App | 纯云端连续视频流 | **CoNest Fit** |
| :--- | :--- | :--- | :--- | :--- |
| **操作方式** | 需手动点开始/暂停/选动作 | 每组手动填写 | 需持续推流 | **零手动触发，全程自动计组** |
| **穿戴与干扰** | 需佩戴，易与护腕冲突 | 频繁拿放手机 | 额外推流设备 | **零穿戴、无语音、不占手机** |
| **动作覆盖** | 依赖手腕 IMU，器械/下肢弱 | 依赖手选 | 泛化强但开销高 | **视觉识别 + 1,324 项标准动作库** |
| **多人健身房** | 单人穿戴 | 人工记录 | 易把旁人算进镜头 | **人脸强绑定 + 旁人变暗 + 跳框门控** |
| **隐私与成本** | 无视觉隐私 | 无视觉隐私 | 带宽与 Token 昂贵 | **人脸不出设备，端侧 0 Token，每组 ≤8 帧** |

---

## 技术亮点

```mermaid
flowchart LR
    A["MaixCAM2 摄像头<br/>1280×720 RGB888"] --> B["AX630C 本地 NPU<br/>YOLO11-Pose + FaceRecognizer"]
    B --> C["多人目标锁定器<br/>外观直方图 + 防劫持门控"]
    C --> D["端侧运动学状态机<br/>占空比迟滞切组 + 跳框门控"]
    D -->|"组结束上传 ≤8 帧<br/>目标绿框高清裁切"| E["云端视觉大模型<br/>MiniCPM-V-4.7-35B / OpenAI 兼容"]
    E --> F["one-more-rep 收敛引擎<br/>80 核心 + 1,324 全库索引"]
    F --> G["本地 0600 账本<br/>触控 UI + :8091 看板 + 可选 CoNest"]
```

1. **端云协同两阶段架构**：端侧 NPU 以 0 Token 成本完成全天候实时锁人与起止切组；云端仅在完整疑似组结束时，对目标绿框高清裁切图（非重叠路人亮度压暗至 32%）做多帧语义审片，兼顾识别泛化、隐私与极低调用成本。
2. **对齐 MaixCAM2 原生 `1280×720` 分辨率与低显存同驻**：实测对齐设备最高原生 `FMT_RGB888` 采集模式 `1280×720`，摄像头、触控显示、`YOLO11-Pose`、`FaceRecognizer` 与 `:8091` 服务全量同驻仅占用 **170.3 MB / 512 MB CMM**（`yolo11n_pose` 实测 `15.6–21.5 ms/帧`），显著提升 8–10m 远景杠铃、推胸机与绳索的辨识清晰度。
3. **双层外观防劫持 + 瞬时位移跳框门控**：追踪器层将躯干 48-bin RGB 直方图融入关联评分，拒绝横向跨步的异色路人劫持同时保留原地站姿↔卧姿转换；运动学层拦截单帧中心瞬移（`≥13%` 宽）、异常换 ID 与前景尺度剧变（`≥2.15×`）并清空 1.8s 滚动幅度窗口，在同屏 5–6 人遮挡穿越的实测场景中将虚高幅度由 `3.35` 压降至 `0.19–0.41` 且实现 **0 次持续劫持**。
4. **滚动占空比休止迟滞**：以 8 秒窗口活动占空比（`<28%`）替代脆弱的单帧静止计时，既保证慢放离心/顶峰停顿不误拆组，又避免坐姿休息偶发抬手微动导致无法闭环。
5. **强负样本拒识与高可移植性**：实机闭环测试中对热身甩臂及 3 分钟超市买菜/厨房炒菜负样本实现 **0 误报**；核心代码零 MaixPy 顶层耦合，桌面端仅需 `Pillow` 即可运行全部 11 项确定性单测，支持通过环境变量接入任意 OpenAI 兼容多模态模型。

> 详细选型与真机踩坑复盘见：[纯视觉健身计组踩坑实录：为什么选择将「Pose 精裁图」上传给视觉大模型](docs/tech-blog.md)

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
├── docs/
│   ├── ci.example.yml      # GitHub Actions CI 工作流模板
│   └── tech-blog.md        # 选型与真机踩坑复盘文章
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
