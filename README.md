# 电影神经渲染引擎

**在 CPU 上以高斯代理生成可播放预演。** [五引擎四秒预演与实跑记录](https://github.com/AAAAyano206/epic-scene-replication/tree/main/contracts) · [宽机位画面](https://github.com/AAAAyano206/epic-scene-replication/blob/main/contracts/evidence/wide/preview.mp4)

## 架构

```mermaid
flowchart LR
    A["SceneState 与 CameraState"] --> B["部件姿态与损伤"] --> C["高斯投影和合成"] --> D["MP4、PNG 与覆盖回执"]
```

## 安装与快速开始

Python 3.10+、NumPy、Pillow，系统 FFmpeg 需包含 libx264。

```bash
python -m pip install ".[test]"
cnr examples/input.json --out output
python -m pytest -q
python examples/reproduce.py --out output
```

样例生成一段 12 帧、6 fps 的原创短预演。输出 `preview.mp4`、`still.png` 和含每帧投影覆盖率的 `result.json`。 [输入示例](examples/input.json) · [实际输出示例](examples/output.json) · [独立预演](examples/preview.mp4) · [独立静帧](examples/still.png)

## Python SDK

`project(points, camera)`、`rasterize(scene, camera, materials, light)`、`render_video(states, cameras, materials, light, fps, output)`。材料映射是实例 ID 到线性 RGB。 输入输出字段及坐标轴遵循[主仓协议](https://github.com/AAAAyano206/epic-scene-replication/tree/main/contracts)。命令执行失败时返回退出码 2，评价结果中的 fail 是实验结论，仍会写出报告。

## 技术边界

CPU 使用程序化各向同性高斯点、近面剔除、深度排序和线性合成，包含车轮相位和部件压入对代理几何的驱动。覆盖回执计算投影点中心入画比例。遮挡仍需另测，粗糙度字段留供后端，尚未接入实拍权重、训练式三维高斯泼溅（3D Gaussian Splatting，3DGS）、真实街区、镜头运动模糊或专用 GPU 光栅器。

## 来源与研究迁移

从同车扫描原型采用局部部件损伤与世界相机投影思路，重写为不依赖扫描资产的 CPU Gaussian 入口。 历史由项目归档入口管理。 [可追溯来源](docs/sources.md) · [许可证状态](LICENSE)

## 同工程仓库

[项目主仓](https://github.com/AAAAyano206/epic-scene-replication) · [车辆动力学](https://github.com/AAAAyano206/cinematic-vehicle-dynamics) · [神经渲染](https://github.com/AAAAyano206/cinematic-neural-rendering) · [制作](https://github.com/AAAAyano206/cinematic-production-engine) · [世界模型](https://github.com/AAAAyano206/cinematic-world-model) · [评价](https://github.com/AAAAyano206/cinematic-evaluation)

## 研究交接 · 2026-12-29
[日报](research/2026/12/29) · [知识库](knowledge) · [接力计划](roadmap) · [验收基准](baselines) · [同刻视频、慢放与消融](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-refit/shot)

车身扫描与底部几何共用投影与深度排序。首次能分清底护板，轮拱与玻璃仍有烘焙反光。 [五引擎集成验证](https://github.com/AAAAyano206/epic-scene-replication/tree/main/contracts)。下图来自主仓实跑的对照镜头，独立 CPU 示例的能力见上文。

![四秒抽帧](research/2026/12/29/eight.jpg)

### 保留原提交的研究来源

- [vehicle-gaussian-scenes](heritage/vehicle-gaussian-scenes) · 3737f9c679594664750f68d4927dc4ce5de021e6
- [dynamic-gaussian-parts](heritage/dynamic-gaussian-parts) · 0f19d00d7aaa5001bf825a3e14eff4c50cf30c07
- [vehicle-inverse-rendering](heritage/vehicle-inverse-rendering) · c41023a3b5c3889d3ed4ac1eb7e205614f713a5a
- [street-vehicle-fusion](heritage/street-vehicle-fusion) · 70f26a3a07099cb2ab99e0a29088e59ecb2ab2af
- [material-response-lab](heritage/material-response-lab) · 84c983e4def728cba2b85ae633835d7502236985
- [vehicle-capture-audit](heritage/vehicle-capture-audit) · 47636d7c2dc8e879de28b61b077efadf8e5b1dab
- [wheel-rim-registration](heritage/wheel-rim-registration) · ef4acbba66d50e7bb89961efdeae5c7d201c8d1e
- [splat-dlss-benchmark](heritage/splat-dlss-benchmark) · c9d631eb189d87e853fb18d7a177bdeaa198bbbb

旧脚本按当时环境保存，不随 SDK 执行。原路径和失效引用用[跨仓映射](https://github.com/AAAAyano206/epic-scene-replication/tree/main/docs/refit/migration)查找。原文件许可没有改变。

[epic-scene-replication](https://github.com/AAAAyano206/epic-scene-replication) · [cinematic-evaluation](https://github.com/AAAAyano206/cinematic-evaluation) · [cinematic-production-engine](https://github.com/AAAAyano206/cinematic-production-engine) · [cinematic-vehicle-dynamics](https://github.com/AAAAyano206/cinematic-vehicle-dynamics) · [cinematic-world-model](https://github.com/AAAAyano206/cinematic-world-model)

### 测试边界
默认 pytest 发现范围是当前发行包的 tests。首次整合的远端流水线误收集了历史实验的同名模块、外部包与独立工作目录测试，未能完成。旧环境按各自的说明在 heritage 子目录复现，不计入 SDK 的通过数。归档的完整性另由主仓逐文件、提交和媒体校验。
