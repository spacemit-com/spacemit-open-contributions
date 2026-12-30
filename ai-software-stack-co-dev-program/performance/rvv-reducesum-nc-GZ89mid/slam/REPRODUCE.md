# 在 K3 上复现 fastlio2RV 归约对照

## 从已提交数据复算

在 `slam/` 执行 `python3 -B analyze.py`，只需要 Python 3.9+ 标准库。脚本读取 [data](data/) 中每次回放的 JSON 与逐帧 CSV，核对传感器窗口、位姿和 TF 数、输出指纹、每帧分流签名、诊断前缀、间隔和延迟，再写出 [slam_summary.csv](slam_summary.csv)。时间戳与输出 SHA-256 由 [collect.py](collect.py) 在持有完整原始文件的机器上验证后导出。公开数据支持复算和交叉对照，重新计算地图和轨迹的哈希需要原始文件。

## 准备独立构建

按[作品报告](../README.md)准备干净的 SpineKernel、类型头和 SDK 头，沿用其中 `ROOT`、`TYPES`、`SDK` 三个绝对路径。前端构建还需安装与板端兼容的 SpeRT 开发环境（含 spert.hpp、libspert）、ROS 2 Humble、PCL、Eigen、Ninja、CMake、OpenMP、Python psutil、rclpy 和 tf2_msgs。其余 ROS 依赖见[前端安装说明](https://github.com/GZ89mid/fastlio2RV/blob/c67b569cb45d785fb817cf1fe1650aa372d155b9/README.md)。在可分配 8 个 A100 的 K3 上运行。先进入本文件所在目录，使用 Bash 同一会话执行。

```bash
set -eo pipefail
D=$PWD
W=$(mktemp -d)
cd "$W"
git clone https://github.com/GZ89mid/fastlio2RV.git release
git -C release checkout --detach c67b569cb45d785fb817cf1fe1650aa372d155b9
git clone --no-local release integrated
git -C integrated checkout --detach c67b569cb45d785fb817cf1fe1650aa372d155b9
git clone --no-local "$ROOT" fp64
git -C fp64 checkout --detach 00a592aedc74943edfd7e22deaebedfcbeddd6f2
git -C fp64 apply --check "$W/release/tools/spine-fp64.patch"
git -C fp64 apply "$W/release/tools/spine-fp64.patch"
sed 's/\r$//' "$ROOT/src/rvv/spe_reduce_sum_nc.cc" > base.cc
patch -s --fuzz=0 -o candidate.cc base.cc < "$D/upstream.patch"
echo '782076d30415dc3296b39a9cc33735b31195bcb048f5d28308b6d12bbc5e56b4  candidate.cc' | sha256sum -c -
unset BUILD_DIR INSTALL_DIR FASTLIO_SUM_ROOT FRAMES
FASTLIO_SPINE_ROOT="$W/fp64" FASTLIO_K3_FRONT=ON FASTLIO_WITH_LIVOX=OFF bash release/tools/build.sh
bash "$D/build-slam.sh" integrated "$ROOT" candidate.cc "$TYPES" "$SDK" "$W/fp64"
```

[build-slam.sh](build-slam.sh) 对干净的前端副本应用一次[接入补丁](fastlio2rv-reducesum.patch)。上游与[代码 PR 版](upstream.patch)同编进一个程序。主报告中的 `k3.patch` 是格式化前的独立微基准版。三份算子补丁都以相同上游为起点，每次只在新的副本上应用一份。前端原有的 FP64 扩展用另一份源码树构建。

## 无需真实录包的回归

```bash
bash "$D/simulate.sh" "$W/integrated" "$W/sim"
cat "$W/sim/simulation.json"
```

[simulate.sh](simulate.sh) 调用固定提交中的 [synthetic_bag.py](https://github.com/GZ89mid/fastlio2RV/blob/c67b569cb45d785fb817cf1fe1650aa372d155b9/tools/synthetic_bag.py)，生成无噪声房间、120 帧、每帧 21,600 点、沿 X 轴平移 3 m 的合成数据。运行 native、base、k3 和 check 四路，比较轨迹、地图、分流与无对齐误差。只用这组数据验证流程和已知真值下的数值表现。

## 两份真实录包

实测输入已放在 [fastlio2RV · k3-rosbags-v1](https://github.com/GZ89mid/fastlio2RV/releases/tag/k3-rosbags-v1)。两份 ZIP 共约 560 MB，下载和解压建议留出 2 GB 以上空间，另为测试输出预留空间。以下命令接续上面的 Bash 会话，使用 curl 和 unzip 下载数据，分别校验压缩包和实际回放的 SQLite 数据库。已持有相同录包的用户可直接将 `K` 指向已有的工作区并从第二个代码块开始。

```bash
cd "$W"
K="$W/replay"
URL=https://github.com/GZ89mid/fastlio2RV/releases/download/k3-rosbags-v1
for file in c01_new.zip mid360_03.zip; do
    curl --fail --location --retry 3 --continue-at - -o "$file" "$URL/$file"
done
sha256sum -c "$D/SHA256SUMS.txt"
mkdir -p "$K/ws/src/fastlio/rosbag"
unzip -n c01_new.zip -d "$K/ws/src/fastlio/rosbag"
unzip -n mid360_03.zip -d "$K/ws/src/fastlio/rosbag"
```

V65（C01）使用 `/skylandx/lidar` 与 `/skylandx/imu`，MID-360 使用 `/livox/lidar` 与 `/livox/imu`。两份均为 PointCloud2 和 Imu。选择未使用的 ROS 域，避免其他程序占用 SpeRT。每次使用新结果前缀。

```bash
cd "$W"
(
    cd "$K/ws/src/fastlio/rosbag"
    echo '6c807cfb9732a3a56a767b004766086152868cf435ee8cf273a8a566dc3ae2c2  c01_new/c01_new_0.db3' | sha256sum -c -
    echo 'c9a7b81c0b759420feae3c2297fa894463c40526cbc3a1b0742e59f54fffcb15  mid360_03/mid360_03_0.db3' | sha256sum -c -
)
export ROS_DOMAIN_ID=96
P=run_$(date +%Y%m%d_%H%M%S)
bash "$D/survey.sh" release "$K" "${P}r" c01:native:off:8 c01:native:pool:8 c01:native:host:8 mid:native:off:8 mid:native:pool:8 mid:native:host:8
FRAMES=180 bash "$D/survey.sh" integrated "$K" "${P}d" c01:check:pool:8 mid:check:pool:8
bash "$D/survey.sh" integrated "$K" "${P}i" c01:native:pool:8 c01:base:pool:8 c01:k3:pool:8 mid:k3:pool:8 mid:base:pool:8 mid:native:pool:8
python3 -B "$D/collect.py" integrated/tools "$W/$P/data" "$K"/results/"$P"*
python3 -B "$D/analyze.py" "$W/$P/data"
```

[survey.sh](survey.sh) 每次调用前端的 replay.py、cadence.py 和 verify.py。遇到失败应保留该目录并排查，确认日志有 K3_SPLIT、K3_PAIR、K3_SPINE 和工作核记录。collect.py 的数量断言绑定上述真实窗口，请勿混入仿真目录。使用其他录包时按其配置和实际计数独立验收。

## 逐帧字段

- `frame` 从 12 开始。前 11 帧用于初始化。分流输入以去畸变后的点数为准。签名按输入顺序对近远二值判定执行 64 位 FNV-1a。check 另做逐元素比对。
- `pack_ns` 计三个坐标的平方与打包，`sum_ns` 含一次或多次 API 调用和读钟开销，`split_ns` 已含前两者、边界处理、签名和按序写入。诊断仅使用 `base_ns` 与 `k3_ns`。native 无 NC 调用。发布版没有分流计时，汇总中未测项填 0。
- `voxel_ns` 含分流、日志和体素化，首个位姿没有该项。 `mapping_ns` 从处理开始到位姿就绪，`callback_ns` 延伸至回调结束，含后续地图工作。各区间有包含关系。
- `publish_latency_ns` 与 `receive_latency_ns` 从回放节点送出点云计时，分别止于发布及同机接收。连续模式按点云时间戳推进，发送前已补入至帧头后 115 ms 的 IMU。65 ms 是以起始回调为锚的目标发布相位。实车采集、缓冲等待和网络传输不在此次测量内。
- P99 取升序第 ⌈0.99 n⌉ 项。严格通过要求消息完整、发布间隔在 95–105 ms 内、发布和接收延迟均不超过 100 ms。接收间隔越界单列。X100 核秒由节点进程 CPU 时间减 A100 线程 schedstat 增量估算，占配额比例再除以窗口秒数和相应核数。回放进程单独绑核 6。未测硬件忙碌率、功耗或能效。
