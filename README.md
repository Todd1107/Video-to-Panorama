# 路面视频正投影全景

把 MarsLogger 录制的路面视频、相机日志和 IMU 日志转换为带透明背景的路面正投影全景。脚本校正镜头畸变，结合影像和 IMU 估计各帧的姿态，再把确认可见的路面投到同一地面坐标系。同一地面位置由一张经过验证的原帧供图，未拍到或证据不足的区域保持透明。

**验证状态** 项目目前只在少量实录和合成样例上做过验证，未经大规模验证。使用前请结合实际场景检查覆盖、拼接和精度。[验证范围与局限性](#7-验证范围与局限性)

## 1. 环境和依赖

项目在 Windows PowerShell 和 Anaconda 中验证。以下用 `road-panorama` 作为环境名示例。已有环境时，激活自己的环境，并在项目根目录检查依赖版本。

```powershell
python -c "import sys, cv2, numpy, scipy; print(sys.version); print(cv2.__version__, numpy.__version__, scipy.__version__)"
```

| 依赖 | 已验证版本 | 用途 |
| --- | --- | --- |
| Python | 3.11.17 | 运行脚本。全景文件校验使用 Python 3.11 引入的 `hashlib.file_digest` |
| `opencv-python` | 5.0.0.93（`cv2.__version__` 为 5.0.0） | MP4 解码、棋盘角点、相机标定、光流、SIFT、稳健单应估计、投影和 PNG 编码 |
| `numpy` | 2.4.6 | 日志读取、矩阵运算和图像数组 |
| `scipy` | 1.17.1 | 旋转表示、稳健最小二乘和稀疏位姿优化 |

需要从头建立环境时，可按下列版本安装。视频解码走 OpenCV 的视频后端，命令行直接调用 Python。内参、联合标定和转换可在 CPU 上运行。

```powershell
conda create -n road-panorama python=3.11 pip
conda activate road-panorama
python -m pip install opencv-python==5.0.0.93 numpy==2.4.6 scipy==1.17.1
```

### 可选 GPU 加速

默认 `--device auto` 会尝试使用当前可见的 NVIDIA CUDA 设备。只用 CPU 时无需安装额外依赖，也可用 `python panorama.py --device cpu` 跳过 GPU 探测。下列可选组合在 Windows、Python 3.11 和兼容 CUDA 12.8 的驱动上验证过。请根据驱动选择兼容的 CuPy 发行包，同一环境只安装一种 CuPy。

```powershell
python -m pip install cupy-cuda12x==13.6.0 nvidia-cuda-runtime-cu12==12.8.90 nvidia-cuda-nvrtc-cu12==12.8.93
python panorama.py --device auto
```

自动模式检查当前设备的计算能力（至少 6.1）、空闲显存（至少 512 MiB）及内核编译结果。转换器的独立临时显存池上限取启动时空闲显存的一半和 768 MiB 中较小者，CUDA 上下文及驱动自身开销另计。没有合适的显卡、CuPy、运行库或驱动时，程序直接使用 CPU。运行中遇到 CUDA 错误或显存不足时，当前计算由 CPU 重试，本次进程的后续转换继续走 CPU。已完成的有效观测保留。`metadata.json` 的 `accelerator.active` 是完成时启用的后端，`fallback` 记录手动选择 CPU 或自动回退的原因，正常启用 CUDA 时为 `null`。首次编译、数据传输和视频长度均会影响实际耗时。

## 2. 目录结构与录制数据

| 位置 | 内容 |
| --- | --- |
| `calibrate.py`、`panorama.py` | 根目录的两个 Python 入口，分别运行标定和转换 |
| `calibration/` | 一键标定流程，调度内参、联合标定及汇总报告 |
| `conversion/` | 转换主流程。位姿配准在 `registration/`，覆盖、方向与图像渲染在 `rendering/` |
| `toBeConverted/checkerboard/` | 一次完整的棋盘格录制，供两步标定共同使用 |
| `toBeConverted/YYYY_MM_DD_HH_MM_SS/` | 一段完整的路面录制。每段录制独立转换 |
| `camera-calibration/` | 内参脚本、标定参数、角点缓存和棋盘姿态 |
| `uni-calibration/` | 相机与 IMU 联合标定脚本、参数和报告 |
| `converted/` | 按录制目录名存放全景和元数据 |

将自己的 MarsLogger 录制放入相应目录，依次生成内参和联合标定文件，再转换路面视频。保留原视频和对应日志。编辑、转码、裁切或提前旋转 MP4 会改变标定使用的像素或帧时间约定。输入使用原始编码像素，坐标 `x` 向右、`y` 向下，脚本关闭 MP4 自动旋转。路面视频和标定视频应使用相同的镜头、变焦和编码尺寸。

| 文件 | 脚本读取的内容 |
| --- | --- |
| `movie.mp4` | 原始 MP4 |
| `frame_timestamps.txt` | 首行为表头，此后每帧一个纳秒时间戳，按视频顺序严格递增 |
| `gyro_accel.csv` | 首行为表头。列顺序为纳秒时间戳、三轴角速度（rad/s）、三轴加速度（m/s²） |
| `movie_metadata.csv` | 全景转换时读取。用 `Timestamp[nanosec]` 配对可用的 `Exposure time[nanosec]` 和 `Frame readout time[nanosec]` 数据 |
| `edge_epochs.txt` | MarsLogger 导出的附带记录，可和录制目录一起保留 |

标定默认对应 **7 列 × 10 行方格**，即 **6 列 × 9 行内角点**，共 54 点，默认方格边长为 **22.5 mm（0.0225 m）**。使用其他棋盘时，通过内参命令指定实际内角点数和实测方格边长。拍摄时固定棋盘，移动手机，从不同距离和角度拍到完整棋盘，并让棋盘覆盖画面的中央与四周。联合标定还需要绕三个轴的转动，以及几段低动态观测。对于旋转对称的棋盘，保持连续可见有助于跟踪同一角点顺序。MarsLogger 的 `IMU Frequency` 使用 `Delay Normal`，计算使用日志中的实际时间间隔。

拍路面时保持相邻画面有足够的共同地面。在转弯和掉头处，尽量让前后画面共同看到有辨识度的裂缝、接缝或路面纹理。过快摆动、运动模糊、积水反光和长时间遮挡都会降低可靠覆盖。

## 3. 一次完成标定

将一份包含视频、帧时间戳和 IMU 日志的棋盘录制放入 `toBeConverted/checkerboard/`。激活 Python 环境，在项目根目录运行一次即可完成两步标定。

```powershell
python calibrate.py
```

脚本先标定内参，再用同一次录制的 IMU 日志和刚生成的棋盘姿态做联合标定。内参、IMU 到相机的旋转、重力方向和时差通过验证后，才更新转换用的两份参数。

- `camera-calibration/intrinsics.json`、`camera-calibration/report.md` 保存内参和详细报告。
- `uni-calibration/joint.json`、`uni-calibration/report.md` 保存联合标定结果和详细报告。
- `uni-calibration/calibration-summary.md` 汇总两步报告和本次验证状态。如果失败，汇总记录未通过的步骤，已有正式标定参数继续保留。

已有与本次手机及拍摄设置匹配的标定文件时，可直接执行 `python panorama.py`。要将新标定结果保存到独立目录，可以用以下命令。示例棋盘为 8 列 × 5 行内角点，每格 30 mm。

```powershell
python calibrate.py --session ".\data\new-checkerboard" --output .\calib-run --cols 8 --rows 5 --square-size-mm 30
```

### 一次标定命令参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--session 目录` | `toBeConverted/checkerboard` | 两步共同使用的棋盘录制目录 |
| `--output 目录` | 项目根目录 | 在指定目录下建立 `camera-calibration` 和 `uni-calibration`，两步产物及汇总报告都保存在其中 |
| `--reuse-observations` | 关闭，重新检测角点 | 读取输出目录下 `camera-calibration/checkerboard_observations.npz`，使用匹配的角点缓存重新拟合 |
| `--cols 列数` | `6` | 棋盘横向内角点数 |
| `--rows 行数` | `9` | 棋盘纵向内角点数 |
| `--square-size-mm 毫米` | `22.5` | 单个方格的实测边长 |
| `--radius-s 秒` | `0.23` | 联合标定的视觉轨迹拟合半窗口 |
| `-h`、`--help` | 关闭 | 打印帮助并退出 |

### 单步相机内参标定

需要单独调试内参时，可直接运行子脚本。

```powershell
python camera-calibration/calibrate.py
```

脚本检测并跟踪完整棋盘，检查外圈方格的交替亮度来排除黑框误检，再在原始分辨率精化角点。原始帧时间戳和 MP4 帧数、呈现时间也需要对应。按连续两秒区段划分训练、模型选择和独立测试视图，同时比较径向和切向畸变模型，并检查选定模型在全画幅上的可逆性。

在输出目录查看这些结果。

| 文件 | 内容 |
| --- | --- |
| `intrinsics.json` | 相机矩阵 `K`、畸变系数 `dist`、原始编码尺寸、留出误差和 `validated` 标志 |
| `board_poses.csv` | 逐帧时间戳及棋盘到相机的位姿。旋转用 Rodrigues 向量，平移用米。仅写入重投影 RMS 小于 2.5 px 的姿态 |
| `checkerboard_observations.npz` | 角点、帧号、时间戳及源文件指纹，供复用 |
| `board_preview.jpg` | 完整棋盘角点的检查图 |
| `report.md` | 输入覆盖、候选畸变模型和验证结果 |

通过条件为训练与留出测试的重投影 RMS 均小于 1.5 px，留出逐帧 RMS 的 P95 小于 2.5 px。应检查 `intrinsics.json` 的 `validated: true`。全画幅可逆性和棋盘实际覆盖范围是两项不同的检查，覆盖范围外的畸变精度依赖模型外推。

### 内参命令参数

表中的默认路径相对于项目根目录。手动传入的相对路径由当前工作目录解析。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--session 目录` | `toBeConverted/checkerboard` | 棋盘录制的目录路径，读取其中的 `movie.mp4` 和 `frame_timestamps.txt` |
| `--out 目录` | `camera-calibration` | 参数、报告和角点缓存的输出目录 |
| `--reuse-observations` | 关闭，重新检测角点 | 从 `--out` 目录读取现有角点缓存。视频、时间戳指纹及内角点行列需一致 |
| `--cols 列数` | `6` | 棋盘横向内角点数，整数，最少 3 |
| `--rows 行数` | `9` | 棋盘纵向内角点数，整数，最少 3 |
| `--square-size-mm 毫米` | `22.5` | 单个方格的实测边长，单位为毫米，允许小数 |
| `-h`、`--help` | 关闭 | 打印帮助并退出 |

复用当前输出中的棋盘角点，重新拟合内参。

```powershell
python camera-calibration/calibrate.py --reuse-observations
```

方格数在每个方向上各减 1，即为传给脚本的内角点数。更换内角点行列时应重新检测。单独修正格边长时，可复用同一视频、同一内角点行列的缓存来重新拟合内参和棋盘位姿。使用一次标定入口可同步重做联合标定。

## 4. 单步相机与 IMU 联合标定

内参通过后，使用**同一次棋盘录制**的 IMU 日志和刚生成的棋盘姿态。联合标定从 `intrinsics.json` 读取内角点行列和格边长。

```powershell
python uni-calibration/calibrate_imu.py
```

联合标定以固定棋盘为参考系。它将棋盘到相机的姿态转成相机轨迹，用带时间权重的局部三次拟合估计角速度、角加速度和光心加速度，再用 SciPy 拟合 IMU 到相机的旋转、陀螺仪常偏和有效时间偏移。时间符号为 `t_camera = t_imu + time_offset_camera_minus_imu_s`，搜索范围固定为 ±0.30 s。这个偏移可包含传感器滤波和曝光取样造成的有效延迟。

加速度模型考虑固定重力模长、加速度计常偏和相机到 IMU 的杠杆臂，并用零杠杆臂基线作对照。低动态下的重力方向以留出时间段独立复核。估计结果保存在 `joint.json`，训练与留出结果见输出目录的 `report.md`。项目通过 OpenCV 和 SciPy 完成离线估计，Kalibr 可作为标定原理参考。

进入转换前，检查以下三个布尔值都为 `true`。联合标定脚本会保存各分量的验证状态，检查这些字段才能确认标定可用于转换。

```powershell
$joint = Get-Content -Raw .\uni-calibration\joint.json | ConvertFrom-Json
$joint | Select-Object rotation_validated, gravity_direction_validated, time_offset_validated
```

杠杆臂结果单独记录在 `translation_validated`。全景转换使用经验证的旋转、时间偏移和重力相关信息，地面位移由影像配准估计。

### 联合标定命令参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--poses 文件` | `camera-calibration/board_poses.csv` | 内参阶段导出的棋盘姿态。联合标定使用误差不超过 2.0 px 的姿态 |
| `--intrinsics 文件` | `camera-calibration/intrinsics.json` | 与该姿态文件配套且已通过验证的内参 |
| `--session 目录` | `toBeConverted/checkerboard` | 同一次棋盘录制目录，从中读取 `gyro_accel.csv` |
| `--output 目录` | `uni-calibration` | `joint.json` 和 `report.md` 的输出目录 |
| `--radius-s 秒` | `0.23` | 视觉轨迹三次拟合的时间半窗口 |
| `-h`、`--help` | 关闭 | 打印帮助并退出 |

每次重做内参后都要同步重做联合标定。转换会核对 `joint.json` 中记录的 `intrinsics.json` 的 SHA-256，所以自定义标定目录时保持内参文件名为 `intrinsics.json`，并把同一份文件传给两条命令。例如，将新的标定结果保存在独立目录。

```powershell
python camera-calibration/calibrate.py --session ".\data\checkerboard" --out .\calib-run\camera-calibration
python uni-calibration/calibrate_imu.py --session ".\data\checkerboard" --poses .\calib-run\camera-calibration\board_poses.csv --intrinsics .\calib-run\camera-calibration\intrinsics.json --output .\calib-run\uni-calibration
```

## 5. 转换路面视频

在项目根目录执行以下命令。第一条转换默认输入目录中全部按时间命名的录制，第二条只转换指定录制并固定为横向，其中的日期目录是示例。第三条使用自定义路径和上节生成的一对标定文件。

```powershell
python panorama.py
python panorama.py --session 2025_01_01_12_00_00 --orientation horizontal
python panorama.py --input ".\data\road" --output ".\road-results" --intrinsics .\calib-run\camera-calibration\intrinsics.json --joint .\calib-run\uni-calibration\joint.json
```

结果保存在输出根目录下对应的录制子目录。重跑同一段会更新该目录中的本次输出。要并排比较两个结果，可为第二次运行指定其他 `--output`。横向或竖向以道路主方向为准，转弯保有原来的平面几何。

### 全景命令参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--input 目录` | `toBeConverted` | MarsLogger 录制目录的上一级 |
| `--output 目录` | `converted` | 全景输出根目录 |
| `--session 录制目录名` | 省略时按名称依次转换输入根目录中符合 `YYYY_MM_DD_HH_MM_SS` 形式的目录 | 例如 `2025_01_01_12_00_00` |
| `--device 模式` | `auto` | 自动探测并在不可用时回退到 CPU。指定 `cpu` 强制全程使用 CPU |
| `--orientation 模式` | `auto` | `auto` 对齐到最近的水平或竖直轴，`horizontal` 对齐到水平轴，`vertical` 对齐到竖直轴 |
| `--intrinsics 文件` | `camera-calibration/intrinsics.json` | 使用已验证的相机内参文件 |
| `--joint 文件` | `uni-calibration/joint.json` | 使用与内参指纹一致且旋转、重力方向、时差检查通过的联合标定文件 |
| `--road-masks 文件` | 项目根目录的 `road_masks.json`，文件缺失时使用空配置 | 指定按录制目录名组织的人工复核 JSON。传入内容为 `{}` 的文件可对全部录制使用自动选区 |
| `-h`、`--help` | 关闭 | 打印帮助并退出 |

人工复核条目按目录名查找，并用 `first_timestamp_ns` 与首帧核对。多边形字段 `include_ground_polygon` 和 `occluded_ground_polygons` 使用重建地面坐标。高级字段 `curb_observations` 使用去畸变画面中的归一化点坐标和从零开始的帧号，包含分组及留出标记，适用于已观测路沿的录制。其余录制由姿态和多视图一致性确定选区。

### 结果和坐标

| 文件或字段 | 如何使用 |
| --- | --- |
| `panorama.png` | 8 位彩色 PNG，带透明通道。裂缝识别等处理时，用 alpha 或 `coverage.png` 屏蔽空白 |
| `coverage.png` | 单通道覆盖图，0 为未覆盖，255 为有效路面。与全景的 alpha 对齐 |
| `source_frame.png` | 像素来源图。0 为未覆盖，其余值为原视频从零开始的帧号加 1。最多 65,535 帧使用单通道 uint16；更长视频使用三通道 uint16，以 OpenCV 的 B 保存低 16 位、G 保存高 16 位、R 为 0 |
| `metadata.json` | 尺寸、输出方向、帧位姿和单应矩阵、配准诊断、覆盖统计、产品 SHA-256 |
| `detail_tiles.zip` | 大范围录制触发缩小总览时生成。按 `detail_atlas.tiles` 读取 `panorama/` 及配套的 `source_frame/` PNG 图块和各块原点 |

`H_ground_units_to_png` 将地面坐标变换到最终 PNG，已包含旋转、比例和画布平移。每帧的 `H_undistorted_original_px_to_png` 将**原始编码尺寸下已去畸变的像素**映射到总览。由原始视频像素开始时，可先用 `cv2.undistortPoints(..., P=K)` 去畸变；再对齐次点乘单应矩阵，最后除以第三分量。细节图块使用 `detail_atlas.H_ground_units_to_px` 得到细节全图像素，再减去该图块的 `origin_px`。总览与细节图块方向相同，各自使用自己的比例和原点。

地面坐标以首帧相机高度为尺度单位。`scale.pixels_per_first_camera_height` 保存实际栅格比例，`metres_per_pixel` 为 `null`。将裂缝宽度换算为毫米需要额外的实际尺度参考。`orientation` 记录选择的轴、参考方向和顺时针旋转角。

### 如何检查转换

- 查看 `registration_status`、`registered_frame_range`、`unmatched_keyframes` 和 `unsupported_keyframes`。配准完整时状态为 `complete`；只能定位部分录制时会保存可定位区域并标为 `partial`，命令返回退出码 2。全部目标录制完整时返回 0。命令用法错误也可能返回 2，可结合终端错误和元数据判断。
- 查看 `validation` 中留出边的重投影误差和 3 px 内的匹配数。指标采用去畸变后的**工作图像像素**。用 `optimizer` 检查路沿或跨程校正是否获准采用。
- 在 `motion_events` 核对转弯、掉头和已验证的远距离回访。在 `turn_sampling` 查看通过验证的补采帧。用覆盖图和来源图判断特定区域是否有原帧支持。

## 6. 算法实现

1. **时间配对与去畸变。** 用日志的实际纳秒时间统一视频和 IMU，应用验证过的有效时差。加速度变换到相机坐标，以时间邻近性及与重力模长的接近程度加权，作为俯仰和横滚先验。去偏后的角速度沿竖直方向积分，提供相对航向变化。工作分辨率保持原画幅比例，近地射线与有效去畸变范围限制参与匹配的像素。[日志与姿态初始化](conversion/pipeline.py)
2. **关键帧跟踪和位姿图。** 自动模式以金字塔 Lucas–Kanade 光流跨中间原帧传递地面特征，辅以 SIFT 匹配。先留出部分匹配，再用 USAC MAGSAC 拟合单应，并检查留出误差及内点分布。相邻帧建立时序边，近距离重访与远距离外观检索建立候选回访边。稀疏稳健最小二乘联合优化平面位置、航向、相对高度和倾角；地面对应点在同一平面内相互约束。自动模式在连接不完整时尝试更密的关键帧。[位姿图](conversion/pipeline.py) · [回访检索](conversion/registration/road_loops.py) · [稀疏优化](conversion/registration/road_bundle.py)
3. **转弯、掉头和重复路面。** 结合 IMU 航向、视觉航向和行进方向标记运动事件。远距离回访把候选路面校正到近似统一视角，再用双向描述子匹配、留出几何及原片纹理复核。逆向通行和转弯重叠的合并以多组可靠的同地对应为依据。转弯附近还会用长间隔影像以及轨迹附近的地面纹理复核位姿。[回访检索](conversion/registration/road_loops.py) · [反向匹配](conversion/registration/road_crossing.py) · [转弯重叠](conversion/registration/road_turn_overlap.py)
4. **路沿与转弯补采。** 直行段用多帧观测估计路沿方向。转弯附近的路沿修正只用反复可识别的**路沿与路面接触线**，并比较多视角下同一纵向位置的投影。修正需要保持相邻帧与留出匹配的一致性。补采帧分别对前后已定位关键帧验证，并使用多个有平移的近时刻视角确认可见地面；已有关键帧的位姿保持不变。[直线观测](conversion/registration/road_geometry.py) · [直行修正](conversion/registration/road_refine.py) · [路沿接触线](conversion/registration/road_turn_curbs.py) · [像素支持](conversion/rendering/road_coverage.py)
5. **覆盖、清晰度与输出方向。** 将多帧地面射线正投影到同一平面，以近时刻的实际重叠判断有效地面，优先使用有平移的观测。行进轨迹的局部直行方向按距离投票，反向通行对同一轴投票；行进证据不足时，用覆盖轮廓或地面基准轴。旋转、逆投影和去畸变合入一次原帧取样。双向缩小时进行面积预滤波；原始尺度下使用受相邻源像素范围限制的双三次插值，覆盖边缘使用双线性插值。输出逐像素以清晰度、采样密度、预估模糊和覆盖支持选择一帧，并写入来源索引。[覆盖判定](conversion/rendering/road_coverage.py) · [方向判定](conversion/rendering/road_orientation.py) · [原帧取样和图块](conversion/rendering/road_raster.py)

每帧的位姿变量为 `[x, y, yaw, log(height), pitch, roll]`。去畸变后的像素经内参逆矩阵变成相机射线。俯仰和横滚将射线转到地面基准，再按射线深度求交、乘以该帧相对高度，并用航向与平面平移放到统一坐标。代码把这些运算组合成一个平面单应，再左乘地面到输出栅格的矩阵。首帧的平面位置、航向和相机高度定义重建的参考系。

在自动模式下，`optimizer.automatic_curb_refinement` 记录直行路沿校正及反向通行的 `opposite_pass_bundle`，`turn_geometry` 记录长间隔匹配和轨迹附近的地面复核，`turn_overlap` 记录急转弯重叠匹配及 `curb_contact` 检查。诊断只在对应流程运行时出现。

当两程的路沿无法配对，或第一次跨程校正未通过校验时，脚本还会从轨迹和航向中寻找相向直行段。每段按自己的行进方向校正视角，在两程相邻的一侧搜索共同纹理。搜索范围考虑去程和回程各自向前看到的距离以及累计漂移。这一步也适用于经过多个转弯才折返的路线，无需事先知道掉头次数。

匹配须通过双向描述子、局部相似变换、留出点和纹理相关性检查。两程各需多个不同视角相互印证，且对应区域要沿路分布。联合优化使用原始图像坐标，按训练匹配估计允许的漂移量。若存在稳定的路沿观测，也会一起约束位姿。留出整帧的跨程误差须明显下降，同时复核邻帧误差和可用的路沿观测。未通过的候选不会用来固定后续转弯位姿。

在 `opposite_pass_bundle` 中，`search = independent_pass_axes` 表示使用了分段搜索，`applied` 表示是否采用结果。`held_out_cross_pass_median_p90_ground_units` 给出校正前后留出点的中位数和第 90 百分位误差，单位为首帧相机高度。`local_holdout_median_p90_working_px` 使用工作图像像素。即使 `registration_status` 为 `complete`，也只说明关键帧已连通。两程没有共同纹理、直行段过短或漂移超出搜索范围时，仍可能出现分叉或重复。

对于短距离折返和间隔不一的多次掉头，自动模式在转弯几何复核后增加[跨程联合配准](conversion/registration/road_passes.py)。按时间抽取视角，用空间索引查找航向不同、地面视野接近的早期帧。对已有重叠区域，用正投影光流和局部纹理检查小偏差。对反向经过、初始偏差较大的区域，再用校正视角后的 SIFT 特征搜索。两种匹配都要求另一对不同帧给出相近的位移。优化时同时保留相邻帧和已有回环的可靠对应，无需指定掉头次数或间隔。

`optimizer.automatic_curb_refinement.pass_alignment` 中的 `flow_pairs` 和 `feature_pairs` 分别统计两种匹配通过复核的帧对数。`held_out_frames` 列出留出的查询帧，其作为查询端的跨程对应不参与拟合。至少要有 4 个留出查询帧和 5 个不同的来源帧。`cross_median_p90_heights` 按校正前、后的顺序记录跨程误差中位数及第 90 百分位，乘以 `scale.pixels_per_first_camera_height` 可换算成全景像素。`temporal_median_p90_px` 记录工作图像中的邻帧误差。只有跨程两项误差均下降、各匹配方法及邻帧和已有回环通过复核时才采用校正，否则保留原位姿并记录 `applied = false`。这些指标反映匹配的一致性，无法保证每处接缝都改善。频繁回访会增加搜索与优化耗时，明显起伏的路面、阴影变化和高度重复的纹理仍可能造成局部错位。

[可选 CUDA 后端](conversion/accelerator.py) 对整数型 SIFT 直方图执行精确平方距离搜索，按距离和原索引保留前两个候选。小规模或非整数描述子继续使用 OpenCV。比例测试、几何复核及稀疏位姿求解仍在 CPU 上进行。渲染时 GPU 计算逆投影坐标、局部采样密度和重叠区域的归一化滤波。接近曝光或残差阈值的比较交给 CPU 复核。原帧插值、来源帧竞争和透明通道规则由两种后端共用。不同硬件下应同时比较输出、覆盖和耗时，程序没有固定加速倍数。

转换入口按 CPU 数量限制并发。自动模式用单独的解码线程预读最多 3 帧，双向光流仍按时间顺序跟踪。近距离回访匹配和远距离回环的视角校正可以并行执行，结果按采集顺序汇总。多次复核路沿时，在单段录制内复用已解码的 Lab 色度通道，缓存的图像数据最多占用 384 MiB，开始渲染前释放。特征提取和各帧投影最多并行处理 5 帧，生成细节图块时投影上限为 2 帧。视频按顺序解码，投影结果按帧号合成，避免线程完成顺序改变同分像素的来源。OpenCV 最多使用 6 个线程。命令行入口在未设置时将 `OPENBLAS_NUM_THREADS` 和 `MKL_NUM_THREADS` 分别设为 1，减少小规模矩阵运算的线程调度开销。并发会增加峰值内存，实际耗时取决于视频长度、回访数量和硬件。不同数值库及线程设置可能带来浮点差异。

自动模式在转弯配准后还会检查[两侧路沿与尺度漂移](conversion/registration/road_corridor.py)。当估计相机对数高度的第 95 和第 5 百分位相差至少 0.09 时，按时间抽取原始视频帧。通过 Lab 色度变化寻找朝外、走向相近、沿路有共同覆盖范围的两组边界，再从路面向外追踪持续的色度变化。只有路宽变化趋势和相机尺度漂移一致，且有足够的跨方向匹配时，才尝试给两侧边界共用一个方向。间距由观测估计。联合求解会约束相邻帧、回访和回环，并保留校正区之前的位姿。校正直接用于原帧正投影，未观测区域仍为透明。原片中的缺漆、井盖错缝和被遮挡的线条不会被自动补画。

跨程对齐通过后，如果上述尺度修正已采用，或单次掉头两侧有足够长、近似平行且纵向重叠的路沿，程序会[复核两侧边界](conversion/registration/road_boundaries.py)。它从原帧重新定位接触线，联合估计相机位姿、两侧的共同方向及各自偏移。按帧留出约四分之一的路沿观测和跨程匹配进行检查。训练时，在同侧路沿的不同视角中选取纵向位置相近的点，每个观测最多配对一次。配对足够时，额外约束它们在路沿法线方向上的位置差，减少切换来源帧时的错台。该约束不限制沿路方向的位移。没有经过验证的远距离回环时，程序从每组跨程匹配中均匀选取最多 24 个训练点，同时加强对相邻帧和已有回访位姿的保护。依次尝试完整、65% 和 40% 的修正量，若路沿改善不足，或相邻帧、跨程、回环或回访误差增量超限，则保留复核前的位姿。不会把掉头区域拉伸到指定宽度。真实缓慢变宽的道路和高出地面的路缘仍可能引起误判。

两侧边界校正通过后，`contact_lines` 保存校正后地面坐标中的法向量、截距和有效纵向范围。渲染在这些路沿附近降低远距离斜视观测的选取权重，减小高起路沿在不同视角下产生的错台。权重沿边界外侧和观测区间端点渐变，只有单个有效来源的位置仍保留原观测。这一步不改变相机位姿或覆盖范围，无法消除所有立体物体的投影误差。

进入复核时，`optimizer.automatic_curb_refinement.boundary_alignment` 记录是否采用（`applied`）、实际参与约束的同侧路沿点对数（`contact_pairs`）及试用比例（`fraction`）。拟合完成后，`before` 和 `after` 分别记录两侧路沿的中位和第 90 百分位偏差，`cross_heights` 记录修正前后的跨程误差，均以首帧相机高度为单位。`temporal_px`、`revisit_px` 和 `loop_closure_px` 按存在的匹配类型记录修正前后的中位和第 90 百分位误差，单位为配准工作图像素。单项误差允许小幅增加，拒绝时的候选指标不代表最终成图。

`optimizer.automatic_curb_refinement.corridor` 记录该步骤。`applied` 表示是否采用结果，未进入拟合时只记录已有的诊断项。

| 字段 | 含义 |
| --- | --- |
| `segments`、`held_views`、`held_pairs` | 边界候选数、留出边界观测的视角数、复核用的跨程帧对数 |
| `width_slope`、`scale_slope` | 沿候选道路方向的相对宽度变化率和对数高度变化率 |
| `before`、`after`、`width` | 校正前后两侧留出边界到参考线距离的中位数和第 90 百分位，以及拟合间距。单位为首帧相机高度 |
| `temporal_px`、`revisit_px`、`loop_closure_px` | 邻帧、近距离回访及远距离回环校正前后的重投影误差中位数和第 90 百分位。单位为工作图像像素 |
| `cross_heights` | 重新检索的跨程留出匹配在校正前后的地面误差中位数和第 90 百分位。单位为首帧相机高度 |
| `rejected_window` | 若校正因局部退化被否决，记录邻帧或跨程检查类别 |

只有两侧留出边界误差均明显下降、跨程误差未增加且各类重投影误差增量在容差内时，才保留候选校正。另按 5 秒检查至少有 4 对观测的时间段。各阶段的诊断使用各自的匹配集，比较时应在同一字段内对照前后数值。色度差不足、急弯、真实变宽、手持高度大幅变化和路面起伏都可能使判断失效。该步骤增加了解码和优化开销，无法从单目影像独立验证真实路宽或保证所有接缝完全对齐。

当转弯处至少两条路沿接触线未通过首次校验，随后跨程配准更新了位姿，而上述尺度校正未采用时，程序会用新位姿重新检测直行段和相应转弯的路沿。只有两条以上接触线通过复核、转弯重叠误差的中位数和第 90 百分位均下降，并且全程邻帧、回访及回环误差增量在容差内，才采用这次修正。`optimizer.automatic_curb_refinement.turn_contact_recheck` 记录复核结果，外层的 `applied` 表示是否采纳整组修正。

同一帧对的多个光流轨迹合并计算，共用 OpenCV 的图像金字塔。渲染的双三次颜色限制通过原帧上的 2 × 2 最小值、最大值滤波计算，再按投影位置查询。总览通过掩模更新获选像素，细节图块使用兼容其磁盘布局的数组写入。每条轨迹的通过条件、颜色边界及单帧像素归属规则沿用同一套判定。

实际耗时随录制内容、覆盖面积及机器负载变化。

### 固定实现值

以下为代码中的实现值，和上面的命令行默认值一起影响结果。

| 项目 | 当前值 |
| --- | --- |
| 工作图像宽度 | 720 px；例如 1440 × 1920 输入对应 720 × 960 工作图像 |
| 关键帧间隔 | 初始最大 7 帧；转动较快时可缩短到 4 或 2 帧。自动模式断链时可尝试最大间隔 3 帧、2 帧 |
| 时间对齐验证 | MP4 呈现时间和帧日志的相对时间差上限为半个中位帧间隔 |
| 匹配留出 | 每 5 个候选匹配预先留出 1 个；几何验证包含 3 个工作像素内的一致性检查 |
| 分段反向匹配 | 每段至少持续 2.8 秒，位移至少为首帧相机高度的 2.5 倍。至少 8 个去程视角和 5 个回程视角相互印证。每对候选留出约 1/4 的匹配点，联合优化另留出约 1/5 的去程查询帧 |
| 栅格首选比例 | 每首帧相机高度 420 px；缩小总览时，细节图块按首选比例输出 |
| 重叠区选帧 | 当两个得分的较小值达到较大值的 85% 时，在 9 × 9 邻域内比较两者同时覆盖的像素。净票差达到 9 时按多数结果选帧，减少短距离内反复切换来源造成的接缝。细节图块在分块前完成同一判断 |
| 细节对比度 | 原始尺度取样时，在同一帧内对 3 × 3 高斯核按有效权重归一化。有效权重达到 70% 时，取亮度与平滑结果之差的 16% 并取整。每通道最多调整 4 个灰度级，再限制到相邻四个原像素的通道范围。边缘仍使用双线性取样，透明像素不参与计算 |
| 总览预算 | 64,000,000 像素，单边上限 28,000 px；超预算时等比例缩小总览 |
| 细节图块 | 以 1024 × 1024 px 划分，仅保存有支持像素的块，边缘块可更小 |

## 7. 验证范围与局限性

现有验证集中在少量标定与路面录制，以及用于检查特定行为的合成样例，覆盖了直行、转弯、掉头和部分重复经过的情况。跨手机、镜头、天气、光照、路面材质和路线长度的表现仍需用目标场景验证。留出重投影误差用于检查图像匹配和位姿的一致性，地面位置或尺寸的实际精度需要独立测量。

| 局限 | 对结果的影响 |
| --- | --- |
| 局部平面假设 | 坑洼、坡度突变、台阶、凸起路沿和其他高出地面的物体可能在投影中变形，也可能被覆盖检查剔除。 |
| 配准与回访 | 低纹理、重复铺装、反光、运动模糊或画面重叠不足可能导致漂移、错拼或同一地面重复出现。长路线以及转弯、掉头和回访区域尤其需要检查。 |
| 覆盖与接缝 | 未拍到或多视角证据不足的区域保持透明。邻域选帧可以减少零碎接缝，无法修正位姿漂移或高出地面的物体产生的视差。移动的物体、阴影和曝光变化可能造成缺口或可见接缝。`registration_status=complete` 表示采样关键帧已定位，路面是否拍全还需查看 `coverage.png`。 |
| 标定与拍摄 | 镜头、变焦或编码尺寸变化后需重新验证配套标定。标定模型在棋盘角点覆盖范围之外依赖外推。快速摆动可能产生模糊和滚动快门形变，当前投影使用逐帧位姿。 |
| 尺度与裂缝分析 | 图像是相对尺度，换算裂缝宽度或距离需要独立的实际尺度参考。细裂缝的可辨识度由原片、拍摄距离和投影采样决定，可用 `source_frame.png` 回查原帧。 |
| 长路线与资源 | 录制越长，配准、存储和渲染的开销通常越高。超出总览预算时使用缩小总览，并通过细节图块保留首选投影尺度的可用覆盖。 |

## 8. 文档维护

当功能、命令参数、默认值、依赖、输入要求、输出格式或算法行为改变时，在同一次提交中更新本 README。使用对应脚本的 `--help` 核对参数表，再检查示例和相关的标定或输出文件。标定数据和样例数值以对应报告、参数 JSON 和验收记录为准。

## 9. 许可证

代码以 MIT 许可证发布。完整条款见 [LICENSE](LICENSE)。
