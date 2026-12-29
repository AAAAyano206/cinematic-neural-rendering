# 同一车辆的证据能支持什么

同一品牌或同一车型不足以确认同一辆车。只在来源能对应同一辆实物时，把照片和几何归在一组。以下记录只给出本轮实际检查范围。未找到表示本次公开检索没有取得，并不等于数据不存在。

| 候选 | 本次拿到的证据 | 未满足项 |
| --- | --- | --- |
| [CCSA 2012 Camry v5a](https://www.ccsa.gmu.edu/models/2012-toyota-camry/) | 逐件拆解、扫描和网格化的[技术摘要](https://www.ccsa.gmu.edu/wp-content/uploads/2016/06/2012-toyota-camry-tech-summary-v5.pdf)和[原型车惯量台照片](https://lsdyna.ansys.com/wp-content/uploads/attachments/development-validation-of-a-finite-element-model-for-a-mid-sized-passenger-sedan.pdf#page=4)。工程资产 1,086 件，1,068 个有网格，筛选前 4,282,036 个三角面。 | 照片没有一套可校准六角的相机和光场信息。机械试样不能校准车漆。玻璃中面、轮盖、灯组需要重建。 |
| [3DRealCar](https://github.com/xiaobiaodu/3DRealCar_Toolkit) · [来源分卷](https://drive.google.com/file/d/1pRkrOaJTKEZgV_0B47_wDDxdo711kZzJ/view) | 从同一采集编号核到六张实拍、六份相机记录和一套外表网格，核验压缩包条目校验码。 | 没有同次采集的封闭驾驶舱内部和底部扫描证据。 |
| [Buggy](https://www.artec3d.com/3d-models/buggy) | 实测开放式驾驶舱和底面，下载归档含一个 OBJ 与许可文本。 | 未附独立原照，不能验证封闭车窗的遮挡。 |
| [Artec Car](https://www.artec3d.com/3d-models/car) | 外部和双座舱、轮组及五张贴图，发布方说明用过摄影测量。 | 贴图不等于可留出的原始实拍。缺材质库文件，舱底覆盖仍有空洞。 |
| [车壳](https://www.artec3d.com/3d-models/car-body) · [轮盖](https://www.artec3d.com/3d-models/car-wheel-cap-hd) | 两个独立下载包，只能作为零件参考。 | 没有同一辆实物的证据，未移植到主车。 |
| [馆藏 4710](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-rebody/museum) | 同藏品三维模型与六张实拍实际取回，单独渲染。 | 开放式三轮结构。馆方建模时是否使用同批照片未知。 |

指纹见 inputs.json。原始包和机构照片均未再分发。若能取得原型车未经着色的独立机位、相机标定及环境测光，先冻结拟合机位和留出机位，再检查轮心、窗柱和腰线的重投影误差与漆面高光的移动。若更换候选，重新开始同车核验。禁止把不同车辆的通过项拼到一起。

**重要的照片冲突**　技术摘要图 1 左图是银色车、五辐轮圈、前杠有雾灯。会议论文惯量台照片为金色车、密辐轮盖、三角形黑色饰板。即使技术报告指向同一工程项目，也不能把两张图组成同车正反面。只用后者做色度参照，前者明确排除在留出集外。
