# R108 · 有深度排序的轮组颜色场

[主仓六角、首版失败与逐像素证据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-parallax107/wheel)

用已有同车三维高斯和推断的制动层，在固定相机下拟合基础颜色和视线响应。首版八处轮面有深度、遮挡和方向变化，但轮辐模糊，实车历史留出深度误差 **122.55 mm**，平面消融 **109.71 mm**。返工限制三维渲染对辐条高频的改写，八处轮面相对 R106f 的高频相关恢复到 **0.984**，掩码外变化 **0**。前后轮高光仍有重合。P1 静帧候选，跨模板待验证。

## 完整训练

需要 NVIDIA CUDA、Python 3.12、PyTorch 2.14.1+cu130、gsplat 1.5.3、NumPy 2.5.5 和 Pillow。以下变量由运行者指定为合法本地输入。

- `CHECK` 为主仓 `research/2026-12-28-anchor101/check`。
- `GEOMETRY` 为 R44 `out/dirlong/model.npz`，需 `x`、`r`、`quat`、`opacity`、`dc`、`sh`。参照 [R44 复跑](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-26-unify43) 自行准备。真实深度检查同时需要 `CAPTURE_SCAN` 为 R43 `car/scan.npz`，`CAPTURE_POINTS` 为同一采集的 `cache/pts.npz`。
- `WORK` 为新的私有工作目录。GPU 按运行环境实际空闲情况选择。

```bash
mkdir -p "$WORK/r108-wheel"
for fold in 0 2 3 4 6; do
  python -B train.py --cameras "$CHECK/lane-camera.json" \
    --baseline "$CHECK/field/photo1061" --observed "$CHECK/lane" \
    --geometry "$GEOMETRY" --scan "$CAPTURE_SCAN" --capture-points "$CAPTURE_POINTS" \
    --out "$WORK/r108-wheel/main-$fold" --hold "$fold"
done

python -B refine.py "$CHECK/lane-camera.json" "$CHECK/field/photo1061" \
  "$WORK/r108-wheel/main-0/full" "$WORK/refined" --observed "$CHECK/lane"
python -B verify.py "$CHECK/lane-camera.json" "$CHECK/field/photo1061" "$WORK/refined"
```

`--hold 0` 使用所有有轮面投影的机位训练。其余四折逐角留出。输出包含三种模式的 RGB 图、投影掩码、训练和逐轮评分、可见性图与散列。掩码在运行输出中命名为 `mask-XX.png`，主仓审计版保存为 `masks/XX.png`。对照板与汇总由 `report.py` 从作业记录、五组输出和已核对的主仓六图生成。原始实拍、原始深度、权重和中间场缓存留在许可目录。

CPU 返工需要 Python、NumPy、OpenCV 和 Pillow。已有首版公开图时可以直接从 `failures/first-pass` 生成返工六图。
