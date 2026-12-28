# R98 · 按街景估计成像响应与轮下投影

在 R97 joint/lens 的同机位双街六角上，使用空街底片观测街车边缘，逐站拟合有限宽度的点扩散函数（Point Spread Function，PSF）。道路按固定标定与轮位反投影，通过矩形漫射天空遮挡和轮位接触分布推断局部衰减。车体轮廓保护使用宽松的车底遮罩和横向局部延拓，防止把暗色车体凹部写成道路。

[可复用实现](../../camera_response.py) · [合成离线测试](../../test_camera_response.py) · [两街逐角指标](metrics.json) · [R97 轮面与背景审计](vs-r97.json) · [R94 审计](vs-r94.json) · [主仓原图与四列对照](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-paired98/camera)

`camera_response.fuse` 接受同机位对齐的当前待处理图、空街底片、已知几何合成、投影车体遮罩、内参、世界转相机矩阵、四个米制轮心、车框、灯区和三个标量。图像为 `uint8` BGR。遮罩形状为 `(H,W)` 且取值 0 至 1。内参和相机矩阵分别为 `(3,3)` 和 `(4,4)`。世界 Y 轴向上，地面取 Y=0，接触深度与宽影幅值以正曝光档表示。第三个标量为目标边沿宽度，按函数签名先传宽度、再传宽影和轮下衰减。返回仅投影、仅成像、联合三个分支及可供审计的写区与区域指标。用 `witness_edge` 可从自行声明的真实街车边缘窗口估计 10%–90% 显示宽度。

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest test_camera_response
```

两条已知街段的轮间宽影衰减相对 R97 分别减少 **0.66、0.61 EV**，轮下仅减少 **0.07、0.03 EV**。强轮廓高频中位数由 **12.64 → 8.78** 和 **11.48 → 8.69** 码值。保护轮区核心 **117,481** 像素零改动。正前、正后和部分侧角仍存在碎边、旧投影和玻璃影调不一致，**两街各 0/6**。成像宽度受不同车漆、尺寸和压缩影响，实际镜头响应及同车投影待独立标定。两条街为开发用输入，**跨模板待验证**。

街景依 Málaga Urban Dataset Extract 04，Blanco-Claraco、Moreno-Dueñas、González-Jiménez，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本仓证据为计算结果与散列，原始素材须从授权来源取得。
