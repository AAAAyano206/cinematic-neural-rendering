# R110 · 两台相机能否推算第三台相机的轮心

[六角照片与失败组、运行顺序、来源许可和方法](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-parallax107/stage)

在同一全景的地面和圆柱远景上，使用同车六个相机的投影。只给头尾两个斜角的观测轮心，不给轴距，预测正侧面两轮。可在此目录独立执行 `python triangulate.py`，需 NumPy、OpenCV、plates/geometry.json 与 measurements.json。其余程序在主仓本轮 stage 目录运行，使用相邻实验的相机、前景和原图。观测点按原图像素读取，在 check.py 统一至 1152×768。空镜和生成图在主仓。

轮廓引导将四个可读视角的目标偏差中位数从 55.7 降到 30.4 像素。采用同一前后车参考后出现机坪背景串入另一角的问题。修复背景的版本仍有前后轮重投影误差 28.7 与 14.5 像素。这里检验的是车辆与目标机位能否共存，没有声称已从照片恢复真实轴距。
