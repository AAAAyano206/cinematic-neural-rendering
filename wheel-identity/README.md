# R102 · 轮组跨视角身份审计

[同侧后轮](cross-rear.png) · [同侧前轮](cross-front.png) · [R100 对照](wheels-r100.png) · [返工对照](wheels-retake.png) · [实测结果](results.json) · [控制约束](constraints.json) · [复算记录](verification.json)

以同车标定的轮心、半径和车体相机，回读每个轮面的圆形局部坐标。主指标 D 比较轮辐在各同心环上的联合角向特征，并搜索所有环共享的一个旋转相位。**弯街 02、03、04 的六个同轮异角配对，R99 与 R100 中位数为 0.313 和 0.544**。02 后轮与 03 的偏差最明显。06 是对侧两个独立轮，只获得同机位诊断。01、05 无可评分的外侧轮面。**P2 冻结，跨模板待验证。** 主仓报告包含素材归属、视觉复核及每个对照的含义。[R102 主仓报告](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-anchor101/identity)

## 从独立仓运行

Python 3.11 以上。安装本目录 `requirements.txt` 后，从专项仓根运行。主仓已发布的合成图或自己的同机位图像由参数提供。脚本不导入主仓模块，也不联网。实验数据需要六张名为 `01.png` 至 `06.png` 的四比三弯街 R99 合成、对应 R100 初版，任选 R100 的 02、06 返工目录。[R99 原图](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-paired98/road/final/arc) · [R100 初版](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-paired98/photo/arc) · [R100 返工](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-paired98/photo/retake)

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B wheel-identity/audit-wheel.py \
  --calibration wheel-identity/calibration.json \
  --r99 "$R99_ARC_FRAMES" --r100 "$R100_ARC_FRAMES" \
  --retake "$R100_RETAKES" --output "$AUDIT_OUTPUT"
```

`--retake` 可省略。输出包含每张图的 SHA-256、各轮的透视局部映射、同角和异角距离、参数扰动区间、旋转与几何对照和轮面板。归档结果使用 Python 3.15.2、NumPy 2.5.5 与 OpenCV 5.1.0 的 CPU 单线程路径。轮面板使用项目合成图，不含原始受限采集照片或权重。

## 接入其他车辆或渲染器

沿用 `calibration.json` 的数据结构，写入本车半径、车体坐标轮心、无畸变相机内参与车体到相机的四维变换。相机图像与标定需有相同宽高比。每个视图 ID 与两组图像文件名对应。比较逻辑按轮子键找跨角观测。03 作为 02–04 对照板的锚点、03 与 06 的对侧诊断是本弯街实验的专用展示。轮平面函数 `wheel_plane` 可替换为按每只轮实际转向、外倾和悬架计算出的映射。给局部坐标的遮挡掩膜应来自可信的渲染深度或实拍可见性。

理想轮面每圈 D 对统一相位平移不敏感，仍受遮挡、轮辐深度、镜面高光与轮心注册影响。约束中未设跨车型通过阈值。部件的固定身份与运动变换分别由渲染侧管理。
