# 短视频人物关键帧提取工具 (CharacterFrames)

一款运行在 **Windows 10 / 11** 上的本地桌面工具（Python + Flet）。导入单主体人物短视频后，利用本地 CUDA GPU 自动完成姿态检测、人脸关键点与朝向识别、清晰度/曝光/闭眼评分及去重多样性筛选，经人工确认后导出**原始分辨率无损 PNG**（不做裁剪）与 `metadata.json`。

---

## 核心特性

- **全程本地视觉分析**：基于 Ultralytics YOLO Pose（CUDA）+ MediaPipe Face Landmarker + OpenCV，无需大模型 API，绝不上传任何视频、截图或人脸数据。
- **多维度自动筛选**：支持正脸 / 左·右 45° / 左·右侧脸朝向识别，近景 / 半身 / 全身景别打标，自动过滤模糊、过曝/欠曝、边缘截断及闭眼眨眼帧，并聚类去重。
- **原分辨率无损导出**：分析时缩放提速，导出时按时间戳重解码原始帧并自动旋正（正确处理手机 90°/180°/270° 旋转元数据），保存原尺寸 PNG + `metadata.json`。
- **免重跑模型即时调优**：内置「权重调优」面板，可自由调节质量打分权重、各方向角度权重、景别权重、扣分项与偏航角阈值，基于内存缓存约 50ms 完成重筛对比。
- **支持 URL 下载导入**：支持视频直链（`.mp4/.mov/.avi/.mkv/.webm`）与主流短视频平台链接（支持直接粘贴中文分享文案自动提取链接），下载前自动校验 30 秒 / 600 MB 限制。
- **可选同步复制到 Google Drive**：导出完成后自动单次复制一份到本地挂载的 Google Drive 目录（默认 `G:\我的云端硬盘\CharacterFrames\`），复制失败不重试且不影响本地导出结果。

---

## 运行环境要求

- **操作系统**：Windows 10 / 11（64 位）
- **显卡**：支持 CUDA 的 NVIDIA 独立显卡（推荐 8 GB 及以上显存，如 RTX 2070 Super）
- **Python**：3.11 及以上（已验证 Python 3.14 + PyTorch 2.11+cu128）

---

## 快速启动与拖放快捷处理

### 方式 1：双击启动（完整图形界面）
直接双击项目根目录的 `start.bat` 启动桌面界面。

### 方式 2：拖放到 `FastStart.bat` 一键自动导出（无需二次确认，支持批量拖入）
把单个或多个视频文件直接拖到项目根目录的 `FastStart.bat`（或其桌面快捷方式）上松手：
- 按当前默认配置（`settings.json` 中的权重与默认张数）自动完成校验、GPU 分析、原分辨率 PNG + `metadata.json` 导出；
- 结果直接保存在项目目录下的 `CharacterFrames\<视频名_时间戳>\`；
- 同时按配置单次同步复制一份到 Google Drive（默认 `G:\我的云端硬盘\CharacterFrames\`；同步失败仅在终端警告，不影响本地导出）；
- **全程无需打开 GUI 或二次确认**，导出结束后自动打开本地结果目录并在终端展示汇总结果。

### 方式 3：拖放到 `start.bat` 快速进入界面人工确认（无需打包 `.exe`）
1. **直接拖放到 `start.bat`**：在资源管理器里把任意视频文件直接拖到 `start.bat` 图标上松手，软件会自动打开、校验视频，校验通过后**立即开始分析**并进入进度页 → 候选帧确认页（校验不通过则停留在导入页显示原因）。
2. **创建桌面快捷方式（推荐）**：右键 `start.bat` 或 `FastStart.bat` → **发送到 → 桌面快捷方式**，之后把任意视频直接拖到桌面图标上即可一键处理。
3. **加入右键「发送到」菜单**：按 `Win + R` 输入 `shell:sendto` 回车，把 `FastStart.bat`（或 `start.bat`）的快捷方式放进去。以后在任意文件夹右键视频 → **发送到 → FastStart** 即可一键自动导出。

### 方式 4：局域网手机 Web 服务（扫码即用，免密直连）
双击项目根目录的 `StartLanServer.bat`，终端会自动打印局域网地址（例如 `http://192.168.x.x:8765`）和**二维码**，手机连接同一 Wi-Fi 扫码即可打开移动端网页：
1. 粘贴抖音或小红书分享文案/链接，自动调用本机 `downloads/` 下的 `DouK-Downloader V5.8`（Web API 端口 `5555`）或 `XHS-Downloader V2.9`（CLI）下载超清无水印原片到 `lan_workspace/`；
2. 视频下载完成后**立即同步源视频到 Google Drive**（`G:\我的云端硬盘\CharacterFrames\`，单次复制，失败仅提示），手机端可在线预览或直接**下载原视频到手机**；
3. 如视频满足分析条件（≤30 秒 / ≤600 MB），可点击 **「一键提取人物关键帧」**（单卡 GPU 串行队列自动出图，无需手机端手工调参），完成后手机可直接**保存单张原分辨率 PNG** 或 **一键下载全部 ZIP**，且分析结果自动同步到同一个 Google Drive 文件夹。

### 方式 5：命令行启动
```powershell
# 普通启动图形界面
.\.venv\Scripts\python.exe -m charframes.main

# 载入指定视频并自动开始分析（进入人工确认页）
.\.venv\Scripts\python.exe -m charframes.main "D:\videos\sample.mp4"

# 仅预载入视频，停留在导入页不自动开始
.\.venv\Scripts\python.exe -m charframes.main "D:\videos\sample.mp4" --no-auto

# 无界面一键自动导出（同 FastStart.bat）
.\.venv\Scripts\python.exe -m charframes.cli_fast --output-dir ".\CharacterFrames" --open-dir "D:\videos\sample.mp4"

# 启动局域网移动 Web 服务（同 StartLanServer.bat）
.\.venv\Scripts\python.exe -m charframes.server.run --port 8765
```

---

## 使用流程

1. **导入视频与设置**
   - 点击「选择本地视频」、粘贴/拖入本地路径，或在下方 URL 栏粘贴视频链接/平台分享文案点击「下载并载入」。
   - 自动校验：格式（`MP4 / MOV / AVI / MKV / WebM`）、时长 ≤ 30 秒、体积 ≤ 600 MB、可解码性与旋转方向。
   - 设置目标输出数量（3 ~ 10 张，默认 6 张）、输出目录（默认源视频同级 `CharacterFrames`）以及 Google Drive 同步开关与路径。
2. **分析进度**
   - 首次运行时会自动下载本地模型（`yolo11s-pose.pt` 约 20 MB、`face_landmarker.task` 约 3.8 MB）到 `%LOCALAPPDATA%\CharacterFrames\models\`，之后可完全离线运行。
   - 支持随时安全取消并清理临时目录。
3. **候选帧确认与多轮权重调优**
   - 网格预览所有自动筛选出的候选图，每张卡片展示朝向、景别、综合质量分及透明子分数（`yaw` / 脸清 / 身清 / 曝光 / 扣分）。
   - 支持取消勾选、恢复勾选以及从下方「备用候选帧」补选；至少选中 3 张方可导出。
   - 如想调整偏好，点击右上角 **「调整权重」** 进入权重调优页，拖动滑块后点击 **「保存并立即重筛（免重跑模型）」**，瞬间刷新候选结果。
4. **导出完成**
   - 保存原分辨率 PNG 与 `metadata.json` 至唯一时间戳子目录。
   - 如开启 Google Drive 同步，自动单次复制副本至云盘并展示同步结果（失败时仅提示，不影响本地导出）。

---

## 本地目录与文件说明

应用默认数据目录位于 `%LOCALAPPDATA%\CharacterFrames\`（可通过环境变量 `CHARFRAMES_DATA_DIR` 覆盖）：

```text
%LOCALAPPDATA%\CharacterFrames\
├─ config\
│  └─ settings.json        # 所有阈值、质量/角度/景别权重及 Google Drive 同步配置
├─ models\
│  ├─ yolo11s-pose.pt      # 本地 YOLO Pose 模型权重
│  └─ face_landmarker.task # 本地 MediaPipe 人脸关键点模型
├─ downloads\              # 通过 URL 下载保存的短视频
├─ logs\
│  └─ charframes.log       # 本地轮转运行日志（不上传）
└─ temp\                   # 任务临时目录（完成、取消或启动时自动清理）
```

---

## 隐私说明

- **视频与人脸数据绝不离机**：所有视频解码、姿态识别、人脸关键点检测、清晰度评分、缩略图预览与 PNG 导出均在你的本机完成。
- **不落地中间截图**：分析与候选确认阶段的缩略图仅在内存中流转，不向磁盘写入中间截图文件。
- **不保存人脸特征向量**：`metadata.json` 仅记录输出文件名、时间点、朝向标签、景别标签与综合质量分，不保存任何生物特征向量。
- **仅有的网络访问场景**：
  1. 首次使用时自动下载公开的 YOLO Pose 与 MediaPipe 模型权重（只读 GET）；
  2. 当你主动粘贴链接并点击「下载并载入」时，从该 URL 只读下载视频文件。
- **Google Drive 同步机制**：仅通过本机文件系统将结果复制到你指定的本地挂载共享盘路径（如 `G:\我的云端硬盘`），本软件不调用任何云端 API，也不请求你的 Google 账号授权。

---

## 公开测试样片

仓库内置一段遵循 **CC BY 4.0** 协议的公开测试样片 [`demo_samples/head_pose_female_demo_22s.mp4`](demo_samples/head_pose_female_demo_22s.mp4)（来源：`intel-iot-devkit/sample-videos`，裁切为 22 秒，约 0.73 MB，包含正脸及左右转头画面；详细署名见 [`demo_samples/ATTRIBUTION.md`](demo_samples/ATTRIBUTION.md)），克隆仓库后可直接拖放到 `start.bat` 或 `FastStart.bat` 体验。

---

## 开发与测试

```powershell
# 代码规范检查
.\.venv\Scripts\ruff.exe check src tests

# 运行全部自动化测试
.\.venv\Scripts\pytest.exe -v
```
