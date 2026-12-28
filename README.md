# 固定机位的车辆与街景融合

为已标定的街景合成修正车身外观和轮胎接地。**R93 两条街合计核对约 518 万个车框外像素，改动为零。窗内和漆面连续性有所改善，尾部碎边和玻璃问题仍导致两条街六角均未通过 P1 静帧验收。**

## 核心步骤

1. **R87 深度投影。** 将实测点投到六个固定相机中，构造最近深度缓冲。点距前层超过 8 厘米就拒绝采色，亚像素泼溅使用 12 厘米深度容差。依据框、点密度和空底片估算车身遮罩。局部模板平移与增强相关系数（Enhanced Correlation Coefficient，ECC）把摄影参考对准目标。
2. **R91 接地与摄影匹配。** 从邻近真实车辆和路面量取相对曝光、边沿宽度、局部高频和接触阴影。投影轮心至地面，以可见轮廓底缘和既有阴影约束写入范围。只补足已有阴影与目标间的差值。
3. **R92 车内纹理修正。** 用部件掩膜和边缘方向一致性保护轮面、灯具附近和可辨长线，限幅弱化局部漆面与车窗碎反光。
4. **R93 光度约束的同视角重投影。** 将两列三行参考图分成六格，各格给本视角供色。通过投影深度、配准和源前景交集筛选颜色。新颜色只混合进车身内侧，显式保护轮、灯和车外既有接地。

## 本地使用

Python 3.11 或以上，NumPy、OpenCV 和 C++17 编译器。离线检查会在本仓临时目录编译动态库并清理。

```bash
python -m pip install -r requirements.txt
PYTHONDONTWRITEBYTECODE=1 python test_offline.py
```

处理自备六视角输入时，先构建投影库。macOS 使用 `-dynamiclib`，Linux 使用 `-shared`。

```bash
mkdir -p build
c++ -std=c++17 -O3 -fPIC -dynamiclib projector.cpp -o build/projector.dylib
python run.py views.npz settings.json corrected --library build/projector.dylib --mode r92
python run.py views-with-edit.npz settings.json transferred --library build/projector.dylib --mode r93
```

输入由自己标定并且已经对齐。图像数组按 OpenCV BGR 通道顺序，全部采用 `uint8`。下表所有六视角数组都采用相同排序。每次运行输出六张无损图片和逐角指标 JSON。

| NPZ 键 | 形状与含义 |
| --- | --- |
| `xyz`、`hubs` | `(N,3)` 米制实测点与 `(M,3)` 米制轮心。车辆 Y 轴向上，轮下地面为 Y=0。 |
| `intrinsics`、`poses` | `(3,3)` 相机内参与 `(6,4,4)` 世界转相机矩阵。深度沿相机正 Z。 |
| `plates`、`frozen` | 六张空街底片与六张既有位姿合成图，均为 `(6,600,800,3)`。两组逐像素对齐，用于提取车身遮罩及既有阴影。 |
| `baseline` | 六张待处理的对齐合成图。R92 读同车真实观测选源的颜色，R93 读 R92 输出像素。 |
| `sheet`、`source_photo` | R93 输入。两列三行外观整图，以及六张 `800×600` 的对齐参考图。 |

设置 JSON 的 `shots` 包含六项，每项有 `box`（含端点的 `[x0,y0,x1,y1]`）、`angle`（度）、`window`（窗区多边形点序列）及 R93 的 `protected_lamps`（灯区多边形数组）。`target` 的五个量以街道采样的中位数为宜。亮度与接触使用相对曝光档（Exposure Value，EV），`body_sigma` 是显示码值，`edge_width` 是像素。下列目标为弯街实测值的四舍五入，框和多边形需要逐视角从自己的输入取得。[街景取样实现](measure.py)

```json
{
  "target": {
    "dark_ev": -3.37,
    "highlight_ev": -0.25,
    "body_sigma": 3.16,
    "edge_width": 2.63,
    "contact_ev": -2.38
  }
}
```

## 历史结果与边界

R87 使用了 **1,334,754 个实测点**，两条街合计 48 张对照。48 张原车框外扩两像素之后均零改动。未配准的暗街第六角车轮浮起，相邻视角共享颜色又把对齐误差带到门框与后轮。

| R91 可信轮下锚点指标 | 弯街 | 直街 |
| --- | ---: | ---: |
| R87 直接叠加阴影，接触 MAE，档 | 0.699 → 0.558 | 0.719 → 0.528 |
| R87 只补足阴影，接触 MAE，档 | 0.699 → 0.435 | 0.719 → 0.416 |
| 只补足阴影时道路改动像素 | 2,951 | 2,989 |

直接叠加使七个已过暗的锚点继续压暗，补足式修正降到零个。R92 去掉部分过锐纹理，正侧仍有宽条反光和断边。接地指标与脚本调参共用街道路边亮度目标，缺少同车同位置的实拍接地和载荷真值。

| R93 相对 R92，固定机位合成 | 弯街 | 直街 |
| --- | ---: | ---: |
| 六角平均配准相关系数，前 → 后 | 0.797 → 0.829 | 0.782 → 0.819 |
| 车辆内改动像素 | 114,741 | 94,520 |
| 已改动的高置信玻璃内区像素 | 29,605 | 28,092 |
| 车框外检查像素 / 改动 | 2,573,445 / 0 | 2,603,570 / 0 |

R93 未改变灯具及轮组保护区的任何像素。正后窗内外断层、排气与车尾边缘仍可见，部分车漆偏平滑。ECC 衡量同机位图样的对齐情况。两街均为已知机位的静态融合，仅使用单格供色。下一次验收需要同车同光、同位置的独立底片和可核对的轮胎触地点。**跨模板待验证。**

[evidence](evidence/) 含逐角对齐、前景改动、车外保护、接触和历史散列。离线检查使用合成小样验证前后层遮挡、同视角采样隔离、接地限幅、配准位移、车辆与灯轮保护，并检查 R92/R93 六视角入口和历史数值。通过 **6 项测试**。本仓携带代码和数值结果，完整历史图像在主仓发布。

实拍街景来源和署名见主仓。Málaga Urban Dataset Extract 04 街景的历史合成遵循 CC BY 4.0。原始点云、实拍底片和生成参考由各自来源管理。[R87 原始报告和失败对照](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-26-prism78#r87--把摄影颜色约束到实车点云背景能否保持原样) · [R91–R93 街景报告](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-fusion91/street) · [R92 六角与局部放大](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-fusion91/street/r92) · [街景来源和许可](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-26-capture37/sources.md)

## R95 · 接地、投影与同摄响应

在 R94 冻结双街六角上，车底过深阴影像素从 **24,109 → 15,786**（弯街）和 **20,334 → 4,656**（暗街）。两街轮区合计 **88,188 像素零改动**。正前、正后和若干侧角仍可见悬浮、错反光或灰窗，P1 两街各 **0/6**，P2 冻结。[主仓 R95 六角、失败对照与逐角证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-relight95/fusion)

```bash
python run.py views.npz settings-r95.json fused --library build/projector.dylib --mode r95
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -v
```

R95 接受上文基础数组，`baseline` 需为和 `frozen`、`plates` 同一相机及位置配准的上游成片。`hubs` 给四个米制轮心，`shots` 沿用 R93 的 `box`、`angle`、`window`、`protected_lamps`。R95 的 `target` 使用正数 `ambient_ev`、`contact_ev` 表示路面变暗量，后者必须更大，`dark_ev` 为实拍车暗部相对路面的有符号亮度差。例如弯街可用 `{"ambient_ev": 1.18, "contact_ev": 2.38, "dark_ev": -3.37}`。其他街道以自身底片测量重新取值。

[grounding.py](grounding.py) 的 `fuse_view` 可直接吃对齐 BGR 图、遮罩、内外参及部件坐标，一次返回三个单变量图和联合图及数值。道路仅在已存在的阴影内调整衰减，遮罩精度限制轮缘保护及道路接收区。遮挡复杂的车旁或相机发生改变时，需要重新估计输入遮罩和车道平面。实拍光源方向和真实接触斑形状待验证。

离线检查 **10/10** 通过，含四项 R95 新检查与六项既有检查。使用独立编译的投影库和六角命令复跑弯街、暗街，解码后 **12/12** 与主仓结果逐像素一致。NumPy 2.5.5 在旧有的批量内外参乘法处发出告警，结果核对仍通过。**跨模板待验证。**

## R97 · 轮圈与车门的锐度

[车体投影](field.py)在有可见点的地方按支持度归一化。[轮面锁定](lock.py)保留归一半径 0.89 以内的轮组，到 1.21 连续过渡。[一次采样](optical.py)用登记矩阵直接读取目标机位高分辨率外观，比较无额外滤波和统一 0.62 像素高斯响应。该响应为假设值，没有相机实测标定。

[四组逐图测量](evidence/r97/)中，未保护版 16 个固定轮面相关性中位数 0.398，硬保护 1.000，统一响应后 0.999。正侧清晰度较协调，后斜、底边与接地仍未过关。相对旧图的一致性无法证明和实车一致。各版均读取当前角度，仅用于已观测机位合成。运行 `python -m unittest test_optical` 检查保护区及覆盖边界。[完整图像与重放](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-relight95/joint)

## R98 · 真实街道成像与接地

[两街复测和使用说明](evidence/r98-camera/README.md)。真实街车边沿估计成像响应，在轮下和底盘区域分别控制道路受光。

## R99 · 道路接收面

[同车双街与失败样例](evidence/r99/README.md) · [实现](receiver99.py) · [主仓复跑脚本](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-paired98/road)。保留轮下接触和重算外围阴影，仍未通过静帧验收。

[R105 · 受约束神经外观、六折验证与暗街对照](learn105/README.md) · [48 张原图](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-anchor101/camera)

## R110 · 机坪固定车位复验

[相机与三角化实验](r110/README.md)。对照纯外观参考、轮心轮廓和统一头尾参考。用两个斜角预测正侧轮心，保留坐标扰动检查和失败记录。

[P1 R115 · 透视地面与颗粒校准](r115/)

[P2.3 · 湿地投影和车窗透射](p2-3/)
