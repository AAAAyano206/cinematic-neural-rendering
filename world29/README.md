# 实车外观、空间重建与碰撞耦合

[完整复跑步骤及所有影片](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-world/scan) · [采集记录](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-world/scan/capture/notes.md)。3DRealCar 黑色轿车 2024_07_05_16_24_36。发布图片与视频是投影、重建、视角重绘和合成物，见 [许可](scan/LICENSE-2.0.txt)。在 scan 运行 fetch.py、mesh.py，按主仓说明创建 cap、out。需从本目录运行的步骤按主仓目录对应执行。

214 组同车数据为 186 组训练、14 组开发、14 组留出。背景远场和神经外观改善了整图误差，缺失底面、内饰与可辨识的材料反射分离。未通过。

- adaptive-factor [原速](scan/adaptive-factor/normal.mp4) · [慢放](scan/adaptive-factor/slow.mp4)

- adaptive-teacher [原速](scan/adaptive-teacher/normal.mp4) · [慢放](scan/adaptive-teacher/slow.mp4)

- ba45-rig [原速](scan/ba45-rig/normal.mp4) · [慢放](scan/ba45-rig/slow.mp4)
