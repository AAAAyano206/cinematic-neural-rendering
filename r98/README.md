# R98 · 同车实拍的非负固定项与镜向反射

从同一点跨视角的显示线性 RGB 拟合逐点非负固定项与共享非负方向场。方向场由球面基近似，乘以菲涅耳（Fresnel）权重。逐点固定项吸收同环境的漫反射与未分解成分。模型支持传入相同形状的纯视线对照、冻结后旋转方向的消融与指定角宽复测。

**同一次环拍的 11 张真实评分照片、911 条观测中，固定项、视线、镜向模型的误差分别为 17.822、17.641、17.674 色阶。** 镜向方向旋转 180° 后为 17.662，改变预测平均 0.077 色阶。同一点跨训练圈的固定项中位漂移为 2.103–16.519 色阶。单环境环拍数据未通过反射归属门槛。下一次加入同车同机位且曝光可校正的独立换灯或偏振对。跨模板待验证。

[协议与几何预检](protocol.md) · [逐帧统计](holdout.json) · [六组聚合审片](aggregate-review.png) · [主仓实拍复跑入口](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-paired98/material)

## 算法接口

- `reflect(normals, views)` 接受 N×3 外法线和指向相机的 N×3 向量，给出镜向和入射余弦。
- `sphere_directions()` 构建 32 个球面方向。将它们与镜向、入射余弦交给 `lobe_features`，输出 N×32 的非负设计矩阵。相机视线对照传入视线向量及同样的入射余弦。
- `fit_split(tracks, rgb, features, weights, track_count)` 按共同点索引拟合。RGB 用线性值，样本权重非负。返回的 `components(tracks, features)` 需要对应点曾在训练中拥有正权重，返回固定项和方向项。
- 留出按真实拍摄组划分。全部评分分支应共享训练掩膜、评分掩膜和样本权重。固定项和方向估计的绝对物理量需独立测光来约束。

使用 Python 与 NumPy。在专项仓根目录运行五项无数据测试。测试用已知方向和人造数组验证算法，留出成绩来自真实照片。

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s r98 -v
```
