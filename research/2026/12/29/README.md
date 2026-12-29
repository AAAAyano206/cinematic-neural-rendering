# 几何与外观 · 12 月 29 日

[实测](summary.md) · [决策](decisions.md) · [接力](next.md) · [输入与版本](manifest.json) · [跨仓记录](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026/12/29)

车身扫描与底部几何共用投影与深度排序。首次能分清底护板，轮拱与玻璃仍有烘焙反光。

![检视帧](eight.jpg)

[同源胎面镜头](../../../../gpu/tire_shot.py) · [运行环境、轨迹与对照](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-tire)。沿用原 GPU 工位依赖并将车辆动力学包置于脚本目录的上一级。依赖现有授权资产。

[四秒悬架实验](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-suspension) · 按变形后世界坐标投影接触阴影和方向性玻璃调光。同状态三组材质对照，仍见采集环境、悬浮感和底盘简化。未训练新权重，几何法线仅为估计。

[四秒全程双车实验](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-register) · 用 16 个 BA46 表面支点回写顶棚形变，补底盘筋板和几何遮蔽。同状态切换底盘组件，仍有轮胎缩入轮拱和双车交叠。没有实测内梁或新网络训练。 P1 退回，跨模板待验证。

[四秒摄影纠偏 · Cosmos](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe)　把三维可见实例、期望深度与四轮表面送进视频条件。轮位可辨性提高，倒扣失重仍在。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe/code/parts.py)。P1 退回，跨模板待验证。

[四秒摄影纠偏 · H3](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe)　同种子及首尾图下比较完整、稀疏、实拍立面三路参考。Full 与 Street 的轮组、底盘更易辨，Sparse 把短墩画成长带。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe/h3/normal.mp4)。P1 退回，跨模板待验证。

[四秒摄影纠偏 · Timing](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe)　参考片按时长配对，增加有因果约束的接触局部生成信号。局部可见擦火，顶盖轮廓仍藏在水雾中。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-reframe/review/roof-1.jpg)。P1 退回，跨模板待验证。

[四秒轮端与顶载 · Joint](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled)　双车同轨迹切换诊断机位，重测顶框截面。低机位暴露悬空观感，外壳不能证明承力结构。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled/low/normal.mp4)。P1 退回，跨模板待验证。

[四秒轮端与顶载 · Field](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled)　轮端与顶载的相机投影按同一时轴回查。右前轮位移不能解释其他轮位接触。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled/review/scan-1.jpg)。P1 退回，跨模板待验证。

[四秒轮端与顶载 · Load](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled)　原生低机位同轨迹重放，逐帧投影检查。末步传输后仍看不清顶框残余。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled/review/blind3.md)。P1 退回，跨模板待验证。

[四秒轮端与顶载 · Pressure](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled)　固定机位对齐 120 Hz 控制源与 24 fps 两个摄影版本。投影不能代替生成表面的受力观测。 [配套证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-coupled/review/frame-touch.jpg)。P1 退回，跨模板待验证。
