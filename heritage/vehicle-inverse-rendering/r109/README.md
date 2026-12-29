# R109 · 暗街玻璃反射、座舱透射与车漆

**6/6 控制隔离，真实光学分解未通过。** 固定 R106f 原图与相机，六张 800×600 RGB 均可分别关闭三种计算项。检查六帧原 R95 轮组遮罩的 **32,812** 像素及前景外 **2,694,891** 像素，均逐通道相等。同车深度复核的有效玻璃射线为 **289/5,581**，四折均未达量。无需 GPU，留在 P1。

[六角和完整报告](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-parallax107/optics) · [渲染散列](renders.json) · [实拍见证](witness.json) · [冻结规程](protocol.md)

[渲染器](render.py) 将玻璃镜向取光、固定车辆坐标座舱透射和有界漆面修正分开计算。[光学几何](geometry.py) 使用解析玻璃代理、平行玻璃厚度和椭球座舱物件。街景探针实际采样只覆盖 **17.57%** 的方向格，外推补充其余方向。几何、曝光与材质参数为代理或艺术约束，真实分量仍需同车偏振、标定照明及驾驶舱采集。[留出评分器](witness.py) 复用 R98 四折私有角域缓存，发布统计。原始实拍 RGB 和深度仅在授权环境内处理。街景源和许可见主仓报告。

安装本目录 `requirements.txt`。取主仓 R106f 六张 `shared-XX.png`、`lane-camera.json` 与 R109 `foreground` 二值图，再在本目录给 `BASE`、`CAMERAS`、`R109`、`WORK` 指定对应路径。

```bash
python -B render.py "$BASE" "$CAMERAS" "$WORK/render" --foreground "$R109/foreground"
python -B verify.py "$BASE" "$R109" "$WORK/render"
python -B compare.py "$BASE" "$WORK/render" "$WORK"
```

按主仓报告准备有权使用的采集缓存才能复算 `witness.py`。不含生成视频或第三方原片。**跨模板待验证。**
