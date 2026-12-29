# 实车与街景高斯场景

[新实车数据与车辆世界模型分项记录](world29/README.md)

三维高斯泼溅（3D Gaussian Splatting，3DGS）用于两条独立实验。海港与高架下试拍验证车辆资产可单独摆位、重放、移除。Switchyard 验证实测远景可以放在物理街区之外，沿同一摄影机轨迹提供天际线。

[15 秒车辆试拍](https://media.githubusercontent.com/media/AAAAyano206/epic-scene-replication/main/research/2026-12-14-vehicle-splats/outputs/splat-reel.mp4) · [第 35 和 116 帧去车对照](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-14-vehicle-splats/shots/removal.jpg) · [Switchyard 主机位](https://media.githubusercontent.com/media/AAAAyano206/epic-scene-replication/main/research/2026-12-17-switchyard/outputs/master.mp4)

## 实测结果

| 对照 | 结果 | 判断依据 |
| --- | --- | --- |
| 三辆独立扫描车 | 共 **165,280** 个高斯。海港 168 帧和高架 192 帧均有可播放样片 | 扫描车共享 CPU 投影器，两段分别设置路面、摄影和碰撞表现 |
| 同机位移除车辆 | 第 35 与 116 帧的变化像素占 **12.99% / 9.55%**，以任一通道变化超过 12/255 计。原帧回读最大误差为 1/255 | [逐帧记录](evidence/removal.json) |
| 高架下接触配准 | 七次车间接触的高斯中心最近距离中位数由 **23.98 cm 降到 1.30 cm**。另记三次接地 | 接触时刻参与拟合。该距离无法衡量受力或穿模深度 |
| Switchyard 远景放置 | 1,494,489 个输入中心保留 **1,262,566** 个，离路线最近 **205.001 m**，无中心进入保护矩形 | [历史资产和变换](evidence/switchyard-manifest.json) · [资产复算输出](evidence/recheck-switchyard.json) |
| Switchyard A 机 | **7/9** 个采样帧至少有 10,000 个远景中心位于视锥中，中位数 **461,616**。第 0、861 帧只有 179、4 个 | 只数中心投影。可见区域内仍可能有遮挡，近景街面由独立三维街区承担 |

## 离线运行

需要 Python 3.11、NumPy、SciPy、plyfile 和 C++17 编译器。以下校验仅使用随仓记录和微型数值夹具，依赖安装完成后可断网运行。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python verify.py
```

本次导出使用 Python 3.11.15、NumPy 2.3.5、SciPy 1.17.1、plyfile 1.1.5 和 Apple Clang 21，**12 项测试通过**。测试覆盖投影、遮挡顺序、裁剪、球谐颜色、四元数与 PLY 回读。历史汇总通过逐项校验。实际 Switchyard 资产复算也通过，九个帧的计数逐项一致。

有权限使用历史资产时，可再从原归档重新计算 Switchyard 的放置和投影。将 `district.npz` 放在自选位置，将 `019.npz`、`024.npz` 和对应的 `019-capture.json`、`024-capture.json` 放到同一个目录。文件沿用主仓历史路径，归档摘要写在清单中。 [Helsinki 归档](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-16-keel/city) · [PandaSet 归档与标定](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-17-slipstream/street)

```sh
python verify.py --district inputs/district.npz --street-root inputs/street
```

- `splat.cpp` 是原项目 CPU 投影器，以透视雅可比投影三轴协方差，按 16×16 图块深排和合成，支持 0–3 阶球谐。输出为预乘颜色、透明度及贡献加权的米制深度。
- `field.py` 提供 PLY 读取、刚体变换和 `draw(rows, width, height, camera, library)`。`scans.py` 保留车长归一化、绕车机位与实车姿态变换。调用 `draw` 时传入本地编译的共享库路径。
- `district.py` 以源坐标的 X 符号划分 Helsinki 的互斥两半，分别平移或绕竖轴旋转。PandaSet 两段立面按各自标定做相似变换。代码排除保护矩形内、低于底线及尺度过大的高斯。
- `evidence/a-camera.json` 是九个代表帧的历史 A 机参数，从已有时间线导出。校验器用 OpenCV 坐标约定 +Z 向前、+X 向右、+Y 向下，计算距相机 0.5–1100 m 的中心投影数。

## 适用范围与下一轮

海港事故镜头在撞击时切换预制车损。高架下保住扫描车身份和翻覆连续性，车底补建、轮胎、玻璃与撕裂细节仍欠实拍质感。原实验只通过资产和渲染复用，冻结参数后的跨模板表现待验证。Switchyard 的历史成片用到 1,536 张远景背景，当前离线复算只覆盖位置、净空、相机和中心投影。Helsinki 源资产的 24 视角指标只适用于该源资产。

下一轮的重开条件是同车轮拱、座舱、车底和受损分件的联合测量，以及带有视角重叠的街区采集。留出反向机位用于检验同一台车从完整到受损时的结构与遮挡连续性。

车辆扫描及远景数据的来源、许可与署名沿用主仓记录。 [车辆试拍与来源](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-14-vehicle-splats) · [车辆脚本原址](https://github.com/AAAAyano206/epic-scene-replication/tree/main/skills/vehicle-splats) · [Switchyard 远景实验](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-17-switchyard/gaussian)

## R99 · 同车六角从头重训

[点云融合前排除邻近机位的三组配对实验](rebuild99/README.md)。相同机位数量下，三倍训练步数未能修复缺失视角。
