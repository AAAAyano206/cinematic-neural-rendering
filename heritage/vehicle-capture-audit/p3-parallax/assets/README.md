# R115 实车扫描资产盘点

**能直接换入 R115 的实测轮胎、轮毂、轮拱或车身，本轮核实为 0 件。** 可用的开放几何能做部件结构参照。R115 是由项目合成静帧和局部几何复原形成的黑色四门硬顶轿车，早期参考来自 Málaga Urban Dataset。现有来源未给出一辆可追溯的同型实车或原厂尺寸。P3 仍按当前退回判定。 [R115 六角及来源](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-rig112/README.md) · [P3 原速复核](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-recheck/pace-review/README.md)

## 比对基准与停止条件

只回答一个问题：能否在公开或既有本地数据里取得保留 R115 身份、可直接用于前轮转向和轮拱遮挡验证的三维几何？替换件需要对应侧视的五组分叉辐条、前后轴位置和车身特征，有可核实的尺度及来源许可。胎面还需有可测的沟槽和胎肩表面，轮拱需覆盖内衬，能在转舵时进行遮挡与间隙检查。只通过局部轮廓的候选作结构参照，停止替换。 [共享轮面](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-rig112/wheels/README.md) · [动态引擎](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-vector/engine/README.md)

- R115 03 为 1536 × 1024，SHA-256 为 `37503009b3fe682429bde442981fb4f845c235339cda207edbc4b4b0c612979f`。近侧前后轮心为 (400, 750)、(1138, 748) px。前轮轮缘半径约 68.55 px。用 P3 侧视默认外胎半径 89 px 得轮缘与外胎半径比约 **0.77**，仅作同图比例筛选。 [轮面标定](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-rig112/wheels/calibration.json) · [P3 渲染输入](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-vector/engine/render.py)
- 动力学假设轴距 **2.80 m**、轮距 **1.72 m**、外胎直径 **0.660 m**。运动版通过投影贴图表示车身，并以程序化膨胀、轮面旋转和扫掠近似外胎。以上数值没有实车标定。 [动力学参数](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-vector/motion/generate.py) · [R115 联合标定](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-rig112/rig/bundle.json)

## 实际读取的文件与网页候选

| 对象 | 本轮证据和许可 | 判定 |
| --- | --- | --- |
| Poly Haven Old Tyre | 1K glTF 2.0、BIN 和 3 张纹理均已取回，几何索引在界内。**2,090 顶点 / 2,880 三角面**，包围盒 **600 × 600 × 165 mm**，实测外胎中间 90 mm 内，外冠顶点只有两圈且均在半径 300 mm。资产许可 CC0 1.0。 [资产](https://polyhaven.com/a/old_tyre) · [许可](https://polyhaven.com/license) | 可用于外胎侧壁剖面和材质参照。原网格直径比 P3 假设小约 9%，胎冠未建出沟槽深度，不能取代 R115 实际显露的胎面。未找到该资产的实胎型号、扫描方法或负载标定。 |
| Poly Haven Rusted Wheel Rim 01 | 1K glTF/BIN 与 3 张纹理均已取回，**9,918 顶点 / 16,440 三角面**，基形包围盒 **404.91 × 404.91 × 150.03 mm**，另带一个变形目标。资产许可 CC0 1.0。 [资产](https://polyhaven.com/a/rusted_wheel_rim_01) · [许可](https://polyhaven.com/license) | 钢圈孔盘与 R115 五组分叉辐条不同。与旧胎组合的轮缘/外胎直径比为 **0.675**，低于 R115 侧视约 **0.77**。可参考内筒比例，未验证与该旧胎的胎圈装配。 |
| Zenodo 接地胎面变形 | 已取回并读取 XLSX，得到 **38 行 × 8 列**完整数值行，含一组物理坐标及三组图像坐标。没有深度列或网格。数据页标注 CC BY 4.0。 [数据页](https://zenodo.org/records/15386115) | 可参考测量方法。数据覆盖中不能取得一套整胎三维表面或 R115 负载参数。 |
| Artec 3D Car Body | 已下载并验证 ZIP 的 CRC，解析 PLY 的全部几何和索引。**1,056,181 顶点 / 2,110,072 三角面**，原坐标包围盒 **4,880.51 × 1,996.89 × 1,284.81 mm**。产品页标注 CC BY 4.0，实包 `license.txt` 标注 CC BY 3.0 Unported，本次按实包记录。 [原扫描与署名](https://www.artec3d.com/3d-models/car-body) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | 三轴投影可见两处空轮拱开口、长车顶和陡尾门。与 R115 三厢轮廓明显不同。可作外拱三维参照。内衬范围、转向节和装轮后的间隙未验证。 |
| Artec 3D Car Rim | 厂商记录前后两面激光扫描并手工修孔，STL 下载项约 48.59 MB。商品页标注 CC BY 4.0。本轮根据造型筛除，未获取原件。 [扫描与许可](https://www.artec3d.com/3d-models/car-rim) | 五根连续单辐，R115 是五组分叉。若只参考轮筒，可另核实包内许可与轮缘尺寸，再读网格。 |
| 既有 3DRealCar 本地真车网格 | 读到三份 `export.obj`，分别为 **20,648 / 24,615 / 19,883 顶点**，约 **3.8–4.5 万面**。原轮对黑色封闭轿车的留档表明，扫描能捕捉外壳，三车对座舱和底部的完整性检查 **0/3**。公开项目声明 Apache-2.0，沿用项目已有的原文件隔离方式。 [本地先前审计](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-26-unify43/README.md) · [数据授权声明](https://github.com/xiaobiaodu/3DRealCar_Toolkit) | 可做实拍外壳参照。OBJ 原包围盒含地面和外围点，未当轴距使用。未找到独立且覆盖内侧的同型轮胎、轮拱或可绑定轮组。 |
| BMW M4 G82 外壳与内轮拱 | 商家列出 **5,946,612 三角面**、约 297 MB 的 STL，声明覆盖内轮拱，€420。未取得原件或公开再分发许可。 [扫描商品页](https://np3d.shop/products/bmw-g82-m4-body-wheel-wells) | 能佐证应寻找拆轮后的内拱数据，车型和许可门槛均未满足。 |
| Sketchfab Tire Photo Scan | 页面列为摄影扫描、Creative Commons Attribution。只核对页面，未下载。 [资产页](https://sketchfab.com/3d-models/tire-photo-scan-d42a1b5b819a4065a9d9d71125f6a81a) | 胎号、尺寸、胎肩覆盖、负载和真实沟槽深度待验证。 |

## 复跑与记录

项目根目录下，查询 `https://api.polyhaven.com/files/old_tyre` 与 `https://api.polyhaven.com/files/rusted_wheel_rim_01`。取 `.gltf["1k"].gltf.url` 和 `.gltf["1k"].gltf.include` 中的四个 BIN/纹理依赖，保留相对目录。按 glTF 的 POSITION 读取 little-endian float32 顶点。三角面数量为索引数量除以 3。包围盒为各轴极差。旧胎轴为 Z，胎冠统计取 `abs(z + 0.000263) < 0.045` 且 `hypot(x,y) > 0.27` 的顶点，单位为米。

从 Artec Car Body 页面下载 PLY。整包下载在 35 秒后超时，保留前 9,990,148 字节，从该字节起以四个连续 HTTP 范围补齐，按顺序拼接后 `unzip -t` 全过。PLY 二进制头之后以 little-endian float32 三元组读取全部顶点，按 1 字节计数与 3 个 int32 索引解析每面。轴向投影为 `artec-projections.png`。对 XLSX 用标准 ZIP/XML 解出 `sheet1.xml` 与 `sharedStrings.xml`，首行是表头，逐行保留完整八列数值。OBJ 顶点和面以 `v `、`f ` 行计数。实测用本机 Python 3.15.2、NumPy 2.5.5。

| 下载指纹 | SHA-256 |
| --- | --- |
| `old_tyre.bin` | `659e7982c2de92ca1d13194c97bf112b6dec22d91daecc88e3912d37ce1b7252` |
| `rusted_wheel_rim_01.bin` | `2dd5797a812d482f432b2a475c78dfddaa1a3e88f27d8d2d2cfebc3852737f5e` |
| `artec-car-body.ply` | `a68a1c99c4b95f65536e8cc76455405c863bf4c3561948601cb97aa0fe970919` |
| `tread-deformation.xlsx` | `127d055e6ee567868c017a8ecdb779627fb0a26d4a9e73b92ae5a5d84a29131e` |

已下载文件在 `.runtime/parallax/assets/`。按本地文件时间，从首次下载到报告校对应约五分钟。执行会话完成搜索、下载、文件检查与判定，无真人标点、生成调用、视频秒数或拟合试跑。重开条件是取得有许可的全周可标定胎面与内轮拱，或取得按项目轴系建立、可用新视角检验的定制件。届时以 R115 03 的轮面身份和两侧投影作为起点，另测转舵时轮胎、车身和内拱的遮挡。跨模板待验证。
