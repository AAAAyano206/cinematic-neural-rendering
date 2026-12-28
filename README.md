# 实车联合采集核验

几何、摄影和材质观测必须能追到同一辆实车和共同配准坐标。先核验采集记录，确认身份后才允许合并。代码中的标识需由使用者依原始采集证据填写，无法从相同车型名推断。

Python 3.11 以上执行 `python3 verify.py`。复核通过。实测扫描有 4,482,701 个有限顶点、8,968,826 个三角面，顶点只含坐标。三对双目审核后保留 71 个匹配，按标定投影 71 个正深度，反转基线后为零。座舱样例来自另一对象。三套样本无法组成同一台车的多光照与反射测量包。附合成误合并测试。

有权使用对应样本时，按[主仓采集报告的来源与目录约定](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-fusion91/capture)准备独立工作目录，安装 NumPy、OpenCV、Pillow 和 bsdtar，再执行 `python3 check-samples.py samples report.json`。三组轮廓与遮挡排除区只适用原三对照片。复核只读脱敏统计和散列，不分发原图及扫描。扫描为 Buggy by Artec 3D，包内标明 CC BY 3.0。

下一步需要同一实车的受控光场、偏振或材料观测及内外统一标定。先检查新采集批次能否独立留出。

## R95 同车深度回投与亮度分解

`capture_overlap.py` 提供拍摄坐标投影、低分辨率深度采样、参考区点提取、回投残差、JPEG 显示线性亮度采样和非负加法分解。输入内参应对应 RGB 尺寸，位姿为相机到世界的变换。像素用半像素中心坐标，深度按相机前向 Z 给出。调用者依据自己的采集误差和遮挡选择阈值。玻璃区域需要另核深度实际落在哪个表面。

安装 NumPy 和 OpenCV 后，执行 `python3 -m unittest -v test_capture_overlap`。8 个离线测试通过。既有 `python3 verify.py` 检查也通过，保留了 71/71 个正深度和反转后 0/71 的对照。

主仓实拍复验读取了 119 帧。两处车门有 38、81 个跨角度共同深度点，侧窗共 1 个。同一组亮度可由两个不同的固定项与方向相关项相加得到。7V-Scanario 的下载样段可核实顶点与纹理引用，同车几何和光场的完整覆盖仍待验证。真实样本核验、详细限制、源散列和自制对照图见 [R95 主仓报告](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-relight95/capture)。
