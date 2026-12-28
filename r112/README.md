# R112 · 同一静止轮组的角度条件神经外观

单份辐条轮廓建立浅凹冠面、辐条侧壁和轮毂。分层的内筒、刹车盘、卡钳与轮辐通过局部朝向相机的射线求最近命中。位置、深度和材料进入共享随机特征神经场。底图唯一标定轮提供共同纹理细节，局部视线方向控制颜色残差。轮组静止相位写入同一物体坐标，四个可判机位共用。留存照片中的车辆轮缘、轮胎、轮拱和环境。

[机坪六角原图、轮面候选、原尺寸对照和弃版](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-rig112/wheels)

## 复跑

Python 环境安装 NumPy 和 OpenCV。R112 使用 Python 3.15.2、NumPy 2.5.5、OpenCV 5.1.0。将两个仓库放在同级，在 epic-scene-replication 根运行，令 OUT 指向新目录。

~~~bash
SOURCE=research/2026-12-28-parallax107
CALIBRATION=research/2026-12-28-rig112/wheels/calibration.json
CODE=../dynamic-gaussian-parts/r112
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python3 -B "$CODE/render.py" "$SOURCE" "$CALIBRATION" "$OUT"
python3 -B "$CODE/audit.py" "$SOURCE" "$CALIBRATION" "$OUT"
~~~

输出逐角的 1536×1024 PNG、轮面支撑掩码、八处轮面对照、材料与深度图，以及解码后差分和相位审计。局部椭圆和深度使用轮缘半径为尺度。把轮组放入新相机时需提供该机位与轮面的局部投影关系。三维层的尺寸为建模估计，角度颜色在指定四处斜角训练，跨模板待验证。
