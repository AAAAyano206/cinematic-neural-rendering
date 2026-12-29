# P1｜整车光学与内外底盘联合测量增量核查

**已核到两项可直接获取的新证据。** Artec Smart 有实车外部及举升底部扫描的发布网格。汉诺威大学有真实 Audi A6 前灯配光及相机验证 RAW，样帧显示实验室测试靶位，尚无材料能将这些文件与同一整车外形、座舱及底盘关联。未找到可公开取得并跨这几个通道配准的同车原始数据包。

## 已验证下载

| 资产 | 直接取得的内容 | 覆盖与许可 |
| --- | --- | --- |
| **Artec Smart car** | 厂方中文版两条官方端点均返回 HTTP 206。STL ZIP 为 101,668,187 字节，内部 `Smart car.stl` 为 132,151,084 字节。WRL ZIP 为 61,507,713 字节，内部 `Smart car.wrl` 为 149,112,951 字节。两个归档分别只列一个模型与一份 `license.txt`。另外完成 STL ZIP 全文件 HTTP 200 获取、解压 CRC 校验和二进制体解析，确认 **2,643,020 个三角面**，顶点边界有限。抽样投影可分辨外壳与轮组，底盘小件和座舱遮挡未逐项验收。 | 厂方记载围车扫描、10 个参考球、两次举升底扫。玻璃与反光件扫描前喷滑石粉，几何可用于外壳／车底对照，无法据此检验原生车漆和玻璃的光学表现。包内未列原始单站数据、站位或参考球测量、相机、座舱或多光照文件。官网写 CC BY 4.0，两份包内文本均明确写 CC BY 3.0 Unported，记录双重出处并按包内文本署名 **Smart car by Artec 3D**。该整车和已知的 Smart car frame 属不同发表项目，缺车辆实例键，不宜合并。[原厂发布与下载](https://www.artec3d.cn/3d-models/smart-car) · [包内许可](https://creativecommons.org/licenses/by/3.0/) · [单独车架页](https://www.artec3d.com/3d-models/smart-car-frame) |
| **汉诺威大学 IPEg，Audi A6 前灯与验证相机** | 两个小 ZIP 已实取并完成 ZIP CRC 校验。A6 实测包含 IES、ELX CSV 和等值线 JPG。实际解析 IES 头为 LM-63-2002、光度类型 3、501 × 1,001 角样本，文件角度坐标覆盖 −6° 至 4° 和 −15° 至 15°。6,690,105 字节的配光验证包有 34 个文件，含实验布点 PDF、XLSX、CSV、IES 和处理脚本。201,619,861 字节的相机 ZIP 可局部读取，中央目录仅有 16 对 BMP/RAW。单独读回一张 3,840 × 1,920 BMP，目视为灯光实验室的人形目标与顶灯。 | 可用于灯具发射配光和相机成像实验。样帧无整车，三包也未列车体几何、同一车辆实例键或相机在整车坐标系下的完整标定。相机曝光与车灯配光均不能替代车身表面的多入射照明。仓储许可为 **CC BY-NC 3.0**。[仓储与许可](https://data.uni-hannover.de/dataset/files-for-the-simulation-of-camera-based-object-detection) · [数据 DOI](https://doi.org/10.25835/1vw3grou) |

## 整车测量确实存在，公开端缺原始文件

- **A2MAC1 Vehicle Occupant Packaging。** 公开服务说明 PDF 第 7 页明确列出完整内饰、外部、底部扫描，使用 GOM Compact Scan 5M 和摄影测量辅助生成 1:1 STL，并按系统交付、采用标准坐标，另有车门、机盖和后备箱姿态。产品入口为订阅，公开资料未给整车原始扫描、原始照片、参考点坐标或拆装姿态变换矩阵，也未说明多光场。 [服务说明第 7 页](https://www.taysad.org.tr/file/120420230909574-service-descriptions.pdf#page=7) · [产品入口](https://www.a2mac1.com/technology-benchmarking-data/) · [订阅范围](https://www.a2mac1.com/sme-subscription/)
- **Precise3DM 整车拆解案例。** 同一物理整车按组装态、拆后白车身外部／内部／底部和独立零件分别采集，案例明确说明零件被移出补扫以接近遮挡面，并记录焊接、厚度、质量等工程信息。案例页有过程图，但未找到供下载的原始位姿、点云、摄影或材质测量。喷涂和拆装态本身也需要单独的摄影通道才能保住原外观。 [整车拆解案例](https://precise3dm.com/blogs/full-vehicle-automotive-benchmarking-and-teardown-case-study/)
- **Ommatidia × Siemens Hyundai。** 厂方明确记录同一 Hyundai 实车七个视点，借参考球配准，共 7,739 个表面测点，几何与振动响应在一个 UFF 中关联。覆盖主要为四门、风挡、后窗及顶面。公开入口提供案例、可视化与需提交表单的技术说明，未提供 UFF、站位或原始光学图的数据端点。这是一项车身振动测量，光学设备用途为振动和测距。 [实测覆盖与 UFF 说明](https://ommatidia-lidar.com/vehicle-body-vibration-measurement-siemens/) · [技术说明入口](https://ommatidia-lidar.com/download-vehicle-body-vibration-measurement/)
- **LMT VeLAS / Volke。** VeLAS 的整车位置测定、虚拟转台和 25 m 摄影测角设备有公开实验图，与标准测角仪比较了实际前灯光强分布，公开稿明确当前方案测静态灯分布。Volke 的官方说明另列整车灯、内饰环境灯、光谱和多曝光亮度测量。两处公开端均未给同一物体的原始摄影、统一几何、实际照度标定文件和多灯位外表面测量包。 [VeLAS，第 36 页](https://www.drivingvisionnews.com/wp-content/uploads/2022/04/report_167_ISAL-Report_120422-min.pdf#page=36) · [Volke 设备与范围](https://www.volke.de/en/versuch/lichtsicht/)
- **CadGaragePro 底部与内饰覆盖。** 可明确定位 Ford Ranger T6 PX、Toyota Tundra、Jeep Gladiator JT 等车型的实例扫描产品，页面逐项列车种、内舱覆盖、网格三角面数与物理尺寸。Land Cruiser 200 标一侧移除车门。目录交付为商品网格，公开页未验证原始扫描站、摄影／光场文件和本项目复用许可；未下单。 [测量与车型目录](https://cadgaragepro.com/guides/how-to-buy-an-accurate-3d-scan-of-a-truck-or-4x4/)

## 入口有目录，文件仍不可验

- **MS3D** 列出 Smart Fortwo 2016 ZIP 和 BMW 430i WIRE，公开 Drive 预览有文件名，实际匿名下载端点返回 HTML，未取得二进制或许可。**SRDMotors** 公布分件级原始归档，例如 `Interior.tar.gz`、`Engine.tar.gz`、`FL-HDL-IND-WL.tar.gz`、`CNTCNSL-HS-RHD-WL.tar.gz`，目录写 GPL-3.0-or-later，后两条直链实测 HTTP 403，无法验证包内数据形式以及它们是否采自同一实例。**3D Dataworld** 的公开 STL 样包也实测 HTTP 403。 [MS3D 下载目录](https://www.ms3d.net/scan-data-store) · [SRDMotors 文件与许可](https://s3.srdmotors.com/cms/) · [3D Dataworld 官方样包页](https://www.3d-dataworld.com/sample-file/)

机器可读证据在本目录的 `luh-a6-file-index.json`、`luh-a6-content-check.json`、`vehicle-archive-probes.json` 和 `artec-smart-stl-content-check.json`。新发现以实际取得的文件层为准，不将真实灯具测量、另一辆车的底扫和第三辆车的舱内图合并为同车真值。
