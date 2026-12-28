# 三维高斯时域超分辨率基准

在同一海港与高架夜景的 **360 帧**中比较三维高斯泼溅（3D Gaussian Splatting，3DGS）的时域重建与空间放大。修订低分辨率滤波后，Lanczos4 的八帧峰值信噪比（Peak Signal-to-Noise Ratio，PSNR）为 **39.79 dB**，NVIDIA 深度学习超级采样（Deep Learning Super Sampling，DLSS）Quality 为 **35.93 dB**。DLSS 在八帧超采样参考和 360 帧原生参考上的逐帧胜出数分别为 **0/8 和 0/360**。

[三路同步对照](https://media.githubusercontent.com/media/AAAAyano206/epic-scene-replication/main/research/2026-12-14-splat-dlss/outputs/comparison.mp4) · [DLSS Quality](https://media.githubusercontent.com/media/AAAAyano206/epic-scene-replication/main/research/2026-12-14-splat-dlss/outputs/dlss-quality.mp4) · [同滤波 Lanczos](https://media.githubusercontent.com/media/AAAAyano206/epic-scene-replication/main/research/2026-12-14-splat-dlss/outputs/lanczos.mp4)

## 实测指标

| 方法 | 八帧超采样参考 PSNR | 八帧亮度结构相似度 | 360 帧原生参考 PSNR | 350 对相邻帧的亮度变化误差 |
| --- | ---: | ---: | ---: | ---: |
| 原滤波 Lanczos | 33.32 dB | 0.952 | 36.77 dB | 2.67 |
| 原滤波 DLSS | 32.13 dB | 0.941 | 34.12 dB | 3.42 |
| **修订滤波 Lanczos** | **39.79 dB** | **0.987** | **45.09 dB** | **1.23** |
| 修订滤波 DLSS | 35.93 dB | 0.977 | 37.14 dB | 2.29 |
| 原生分辨率 DLAA | 36.81 dB | 0.980 | 39.02 dB | 1.78 |
| 直接原生 | 40.64 dB | 0.991 | 自身 | 自身 |

八帧超采样抗锯齿（Supersampling Anti-Aliasing，SSAA）参考由同场景按 3840×1920 渲染后以面积过滤缩至 1920×960。指标用调色和压缩前的 8 位画面。亮度结构相似度（Structural Similarity，SSIM）采用 11×11 高斯窗。时域误差是候选与原生的相邻帧亮度变化之差的平均绝对值，按 0–255 计，跳过十个镜头起点。该数同时受锐度、运动和噪声影响。

修订组将每轴屏幕方差从 **0.30** 调为 **0.13333 输入像素²**，即按 `(1280/1920)²` 缩放。Lanczos4 对照以相同方差渲染无抖动输入。这个变量在原实验中带来的提升大于更换重建方法。两场景上的方向一致，跨模板待验证。第 190 帧仍有轮辐变软和遮挡边缘拖影。 [未压缩裁切](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-14-splat-dlss/shots/detail.png)

原历史运行使用 GeForce RTX 5090、Vulkan 与 NVIDIA NGX 发布库 310.9.16，质量模式实际采用 Preset K。三条正式序列合计 **1,080/1,080** 帧成功。修订 DLSS 的评估至 GPU 栅栏中位数为 **1.733 ms**，整段 NGX 进程约 **19.067 秒**。修订输入的单帧 CPU 投影和缓冲处理中位数约 **535 ms**。三个计时窗口不同，无法由 GPU 栅栏时间推导整条流程的帧率。

## 离线运行

需要 Python 3.11、NumPy、OpenCV 和 C++17 编译器。依赖安装后，验证只读取随仓的逐帧指标、历史汇总和经过筛选的评估回执，并对小数组运行数值回归。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py
```

本次导出使用 Python 3.11.15、NumPy 2.3.5、OpenCV 5.1.0 和 Apple Clang 21，**13 项测试通过**。脚本复算全部画质汇总、逐帧胜出数、历史重置标记与三条序列的帧计时分位数。原始全分辨率缓冲和运行库在历史实验中单独管理。本次验证的实测数据来自其逐帧记录。

如已有同一镜头协议下的输出 PNG，可把预编码帧分别放在 `native/`、`original_lanczos/`、`original_dlss/`、`matched_lanczos/`、`matched_dlss/` 和 `dlaa/`。每个目录为 1920×960 的 `000.png` 到 `359.png`。`ssaa/` 仅需 035、067、084、116、190、230、282、346 八帧。

```sh
python benchmark.py --sequence frames --metrics-out per-frame.json
```

## 时域输入与局限

`splat.cpp` 保留原项目 CPU 光栅器。`temporal.py` 保留输入封装、32 相位 Halton 抖动、深度映射、镜头切点重置和写清单。运动向量按未抖动的输入像素计，从当前指向上一帧。每像素由贡献最大的高斯提供深度和速度。生产实验的刚体、车轮与压缩对应关系来自主仓场景，这份基准接受调用方已对齐的前后高斯中心。粒子与反射只有摄影机运动，结果可能受错配影响。

后续验证需要同算力下比较全流程耗时，并加入稳定的反射和粒子运动、更多高速遮挡、新的多视角街区，以及独立画面复核。

[原始实测、片源与限制](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-14-splat-dlss) · [历史时域程序与输入规格](https://github.com/AAAAyano206/epic-scene-replication/tree/main/skills/splat-dlss)
