# 从轮圈外缘定位轮心

[主仓第 14 项](https://github.com/AAAAyano206/epic-scene-replication/blob/main/docs/research-repositories.md) · [双街轮组原图、输入约定和完整复核](https://github.com/AAAAyano206/epic-scene-replication/tree/3c1130d234008da1c28426086ea8d1ca344fe5ec/research/2026-12-28-fusion91/parts)

在同一辆车 19 个保留观测上，轮心误差中位数由 22.52 降至 **4.76 像素**。这里用到目标图的轮圈外缘，保留的是中心标注和内圈纹理。它适用于已有照片的轮面配准，不能预测一台未知相机的照片。

![实测轮心重投影诊断](reprojection.png)

## 核心算法

输入单通道灰度图、相机内参、相机到车体的 4×4 位姿、初始三维中心、0 或 255 的可见性遮罩。车体的横向为 X，轮圈在 YZ 平面，半径按本次车辆配置为 0.239 米。用 160 个点投影得到透视外轮廓，沿法线检查铝合金到黑色轮胎的亮度跳变。先离散搜索，再局部优化平移和尺度。应结合可见率、缩短比、有效边缘与候选峰分离度决定是否采纳。详见 annulus.py 中的 fit_rim 和 demo.py 中的调用。

## 无需实拍的回归测试

Python 3.11 下安装 NumPy、SciPy、opencv-python-headless，运行以下命令。实测依赖版本在 [结果记录](demo-result.json) 中。测试使用确定性几何投影和噪声，未使用真实车辆照片。

```bash
python -m pip install numpy scipy opencv-python-headless
python demo.py --result /tmp/rim-test.json
```

人为注入 (23.5, −15.5) 像素的平移。完整轮圈中心误差 1.79 像素，遮挡半圈的样例被拒绝。另有一项刻意留下的失败，将亮度提高后误差达到 **3.26 像素**，超过 2 像素目标却通过置信检查。测试脚本通过只表示完整和遮挡两项断言成立。

## 研究记录和限制

- [实拍统计](capture-metrics.json) 中第 097 号机位轮心误差为 5.05 像素，内圈纹理相关系数为 −0.075。来源为 [3DRealCar](https://github.com/xiaobiaodu/3DRealCar_Toolkit) 同车训练采集，实拍原图、缓存与复标不随仓库分发。
- [街景统计](street-metrics.json) 中按主仓 R90 相同口径测量的同轮跨角轮辐相关系数由 0.271 降至 0.254。轮心的改进没有传递到轮辐，保留两项独立验收。
- 下一轮应检验复杂高光、镜面凹凸和轮圈内外缘竞争，先冻结未经取色的姿态，再做独立纹理评价。
