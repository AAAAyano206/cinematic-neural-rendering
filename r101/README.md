# P1 · R101 同车联合测量与偏振跨区留出

**完整同车联合包 0 套。跨档案同类区域迁移仅 1/9 达标，P2 冻结。** 三个 DensePol 原包的 540 张实拍帧均通过档案和逐帧散列核验。新增下载的 AutoVI 样段证明有真实底盘局部彩色照片，仍缺把底盘、座舱、已标定多灯位和偏振绑定到同一辆车的记录。

![R101 三档十区统计对照](polar-review.png)

[图表](polar-review.png) · [统计明细](results.json) · [试验协议](protocol.md) · [输入散列与区域](sweeps.json) · [AutoVI 下载证据](autovi-sample.json) · [CPU 计时](timing.json)

## 新增公开来源核查

| 来源 | 本轮查到的证据与缺项 |
| --- | --- |
| [AutoVI v1.0.0 发布与原始档案](https://zenodo.org/records/10459003) · [论文与采集说明](https://www.sciencedirect.com/science/article/pii/S0166361524000794) | 从发布端对 `underbody_pipes.zip` 请求 0–4,194,303 字节区间，返回 HTTP 206，总长 950,320,460 字节。两个完整测试照片成员通过 ZIP 循环冗余校验（Cyclic Redundancy Check，CRC32）及 PNG 像素解码，均为 **1000×750 RGB**。发布方说明是 Renault 真实产线的局部部件检测照。实取样段与已查文档未建立车辆个体、量尺、相机外参、偏振、灯位或舱内对应。数据授权为 CC BY-NC-SA 4.0，本报告只带样本标识、哈希和尺寸。 |
| [Treble Passat 座舱测量](https://docs.treble.tech/validation/car-cabin) | 一辆实车的激光雷达（Light Detection and Ranging，LiDAR）座舱扫描，经计算机辅助设计（Computer-Aided Design，CAD）简化。扫描时开门，门另测。发布页展示方法和结果，实测材料量为声学吸收。未找到原始几何下载、底盘或配套偏振标定。 |
| [RIT 实车标定高光谱车漆](https://arxiv.org/abs/2004.08228) · [采集与测光](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w6/Mulhollan_Calibrated_Vehicle_Paint_Signatures_for_Simulating_Hyperspectral_Imagery_CVPRW_2020_paper.pdf#page=3) | 停车场实车可见光至近红外成像、半球下行辐照度测量，并在十辆车的引擎盖取手持光谱参照。论文与项目说明可公开查看，未找到可下载的该批原始数据，也未查到逐光位角分辨数据、偏振、同车内舱及底盘扫描。 |
| [R98 已实取的 DensePol v1.0](https://github.com/SLU-AIRLab/DensePol/releases/tag/dataset-v1.0) · [采集说明](https://github.com/SLU-AIRLab/DensePol/blob/main/docs/ACQUISITION.md) | 三组户外扫角、十个既有画面区域，共 431,206,400 字节，授权 CC BY 4.0。相邻档案的画面特征支持同车候选，缺个体标识和相机外参，未实现跨档案同点配准。每组为独立档案，实拍期间转动分析器。 |

AutoVI 最初 2 MiB 请求取得一张完整图，扩大到 8 MiB 的一次请求在 30 秒超时。改取完整 4 MiB 区间后成功，供公开记录复跑。校验照片的两条完整 SHA-256 与前缀散列见下载证据。抽样未审查整包。Treble、RIT 记录为来源审核，未宣称已实取原始测量。

## 正交实测与跨档案验证

R98 固定点位并改变训练角数，使用交错角留出。R101 复用原始拍摄和同一批区域，改用整段正交角对留出，并用另外两个档案的拟合响应预测目标区域。验证只对本轮拟合隔离测试数据，三个档案在 R98 已使用，历史上已见数据。没有新增光场、独立重拍或盲测。

每组为 180 张 1250×1250 的 8 位红绿绿蓝（RGGB）拜耳图。按名义分析器角配对，取 D = (Iθ − Iθ₊₉₀)/2，M = (Iθ + Iθ₊₉₀)/2。对训练 D 拟合二次谐波 b cos(2θ) + c sin(2θ)，尺度 a 来自训练 M 的均值。按像素输出调制幅度 sqrt(b²+c²) 和理想分析器下的亮度下界 a − sqrt(b²+c²)。后者只是拟合分解，未加非负约束。实测留出对的 M 用来检查均值稳定性。全程在绿色感光位置计算数字计数（Digital Number，DN），未去马赛克。

三折分别扣除 0°–29°、30°–59°、60°–89° 及各自配对的 +90°，每折每档 60 张测试帧。档案 × 区域 × 角段共 30 个分项。各折以 120 张训练帧筛 8–250 DN 亮度范围，留出饱和或过暗值仍计入误差。目标档案的其他框一并隔离，跨档案预测只读目标训练帧的正交半和与亮度掩膜。供体系数用同角段训练并对框等权。每个测试像素的均方根误差（Root Mean Square Error，RMSE）除以其 a，做区域中位数后再取三折中位数，避免不同图幅或亮度支配比较。样点和各折存在相关性，样点数不充当独立采集数。

| 区域 | 零调制 | 局部拟合 | 跨档案全部区 | 跨档案同类 | 同类门槛 |
| --- | ---: | ---: | ---: | ---: | --- |
| 1468 后侧窗 | 9.20% | 5.10% | 14.45% | 17.43% | 未过 |
| 1468 门漆 | 10.15% | 5.86% | 15.00% | 13.37% | 未过 |
| 1468 轮面 | 7.87% | 4.61% | 13.55% | — | 缺其它档案轮面 |
| 1472 前侧窗 | 17.09% | 11.49% | 7.58% | **6.95%** | **通过** |
| 1472 门漆 | 8.18% | 7.49% | 13.72% | 16.84% | 未过 |
| 1472 顶部高光 | 22.01% | 14.08% | 27.92% | 39.11% | 未过 |
| 1473 后侧窗 | 28.05% | 18.89% | 30.92% | 22.00% | 一折退化 |
| 1473 前侧窗 | 21.99% | 17.97% | 24.25% | 20.08% | 改善不足且一折退化 |
| 1473 门漆 | 37.91% | 22.94% | 39.81% | 35.91% | 改善不足且两折退化 |
| 1473 门板高光 | 45.15% | 31.60% | 48.13% | 53.45% | 未过 |

只有 1472 前侧窗在全部三折均胜过零调制，汇总改善 **59.33%**，三折改善 **28.62%、72.32%、0.86%**。1473 后侧窗的汇总改善 **21.57%**，首折仍退化 **2.93%**。同区域拟合在 10/10 个区域的汇总值均优于零调制，有 **4/30** 个单折退化。1473 门板高光的拟合调制幅度占训练强度 **70.79%**，留出正交半和的归一化误差仍达 **32.24%**。1472 门漆各折只保留 **4,307–16,603 / 35,700** 个绿色位置。该区域结果仅对应每折所保留的亮度范围。门槛判定按 [试验协议](protocol.md) 固定执行。

可推断的量是这三份序列的像素级强度调制，以及某个响应能否预测别的区域在同一名义角段的实测调制。档案缺独立光场、户外采集时序、逐帧编码器读数、辐射及无偏独立参考。每对图像为先后曝光，半和变化可能含光照变化、位移、分析器及相机误差。玻璃透射、周围物反射、车漆表层与次表层反射都可贡献相同的调制。不能从这些量得到它们各自的绝对强度、玻璃透射率、绝对偏振角、双向反射分布函数（Bidirectional Reflectance Distribution Function，BRDF）、换光能力或座舱底盘形状。没有证据能将三档案并入街景目标车。**跨模板待验证。**

## CPU 复跑

使用 Python 3.12、NumPy 2.5.5、Pillow 13.0.0、Matplotlib 3.11.2。把 [DensePol 发布](https://github.com/SLU-AIRLab/DensePol/releases/tag/dataset-v1.0)的三个 TAR 文件放到自选数据目录，文件名和 SHA-256 在 [sweeps.json](sweeps.json)。脚本逐帧验库存散列再解码。下面命令从本报告目录执行。

```sh
python -m pip install -r requirements.txt
python test-polar-audit.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python polar-audit.py /path/to/densepol-arcs /path/to/r101-output
python plot-review.py /path/to/r101-output/results.json /path/to/r101-output/polar-review.png
```

AutoVI 样段及授权文本在用户自选的临时目录下载。下载上限控制在所请求范围，数据由程序读取，照片不会从归档写出。

```sh
curl --fail --location --max-time 60 --max-filesize 4194304 --range 0-4194303 \
  --dump-header autovi.headers --output autovi.partial.zip \
  'https://zenodo.org/records/10459003/files/underbody_pipes.zip?download=1&r101=4m'
curl --fail --location --output autovi-license.txt \
  'https://zenodo.org/records/10459003/files/license.txt?download=1'
curl --fail --location --output autovi-readme.md \
  'https://zenodo.org/records/10459003/files/readme.md?download=1'
python probe-autovi.py autovi.partial.zip autovi.headers autovi-license.txt autovi-readme.md autovi-sample.json
```

三个 DensePol 档案全部成功，CPU 校验、解码、统计与导出 **4.13 秒**，三个留出折计算约 **0.28 秒**。AutoVI 样段本地核验 **0.06 秒**。合成数据单测 **5/5**，包括改写留出像素后的拟合和来源系数一致性。专项仓从原包独立重跑，统计 JSON、AutoVI 核验 JSON 和图表 PNG 与主仓逐字节一致。代理确定来源审核和验证协议，脚本执行原包核验、拟合及评估，用户无额外参与。人工验收、生成模型、渲染器、生成任务、时码和影片在本项无适用输入或产出。重开条件是取得可核身份、共同坐标和独立灯位的同车原始观测，或取得有代表性的独立重拍批次。
