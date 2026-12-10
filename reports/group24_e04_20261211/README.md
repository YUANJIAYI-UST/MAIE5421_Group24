# E04 · 独立机器复现 E03

全量推理已完成。分别在 GitHub 托管的 Ubuntu 24.04 CPU runner 中，从公开 Release 下载隔离 A 和 D 的最佳权重并重跑 FP32 推理。
每个模型评估完整 4,428 张原尺寸测试图，其中 seen 2,935 张，held-out 1,493 张。

[GitHub Actions 运行 #48588429097](https://github.com/YUANJIAYI-UST/MAIE5421_Group24/actions/runs/48588429097) · 执行提交 `2c22dbd9f77770a3d7436d3fa38e2279c1e12e43`。
[原始 E03 权重与记录](https://github.com/YUANJIAYI-UST/MAIE5421_Group24/releases/tag/group24-e03-20261118) · [冻结测试数据](https://github.com/YUANJIAYI-UST/MAIE5421_Group24/releases/tag/trans10k-course-data-20261114)。

## 执行环境

| 模型 | 独立 runner CPU | Python | 完整推理和评分耗时 |
|---|---|---|---:|
| A | Intel(R) Xeon(R) 6975P-C | 3.11.18 | 52:00.10 |
| D | AMD EPYC 7763 64-Core Processor | 3.11.18 | 1:20:27 |

原始 E03 使用本机 RTX 5070 Ti 与 PyTorch 2.7.1 CUDA。本次使用 GitHub runner 的 PyTorch 2.7.1 CPU，保持 FP32、0.5 阈值和 OpenCV 4.12 的边界计算。完整依赖和运行时间分别在 `environment.txt` 与 `runtime.txt`。
首次启动因 Ubuntu 26.04 runner 缺少指定的 Python 3.11.13 构建，在加载权重前停止。实际完成的运行固定到 Ubuntu 24.04，记录可用的 Python 3.11 补丁版本。

## 分数核对

在启动前写入的验收阈值是汇总分数绝对相差不超过 0.01 个百分点。两边均从逐图记录独立回算汇总，逐图核对 ID、seen/held-out 分组、V1 正负类像素分母及 V2 类别像素分母。空类别的召回保持为空。

| 模型 | 子集 | 指标 | 原 E03 GPU | 独立 CPU | 差值（百分点） |
|---|---|---|---:|---:|---:|
| A | all | foreground_iou | 73.769488% | 73.769530% | +0.00004269 |
| A | all | boundary_iou | 60.869091% | 60.869585% | +0.00049419 |
| A | seen | foreground_iou | 88.948373% | 88.948487% | +0.00011356 |
| A | seen | boundary_iou | 72.771421% | 72.772404% | +0.00098317 |
| A | heldout | foreground_iou | 65.627685% | 65.627753% | +0.00006709 |
| A | heldout | boundary_iou | 37.471008% | 37.470541% | -0.00046706 |
| A | heldout | Glass Door 召回 | 79.702875% | 79.703475% | +0.00060085 |
| A | heldout | Floor Glass 召回 | 71.704366% | 71.704881% | +0.00051502 |
| D | all | foreground_iou | 75.293070% | 75.293791% | +0.00072074 |
| D | all | boundary_iou | 61.441416% | 61.441690% | +0.00027417 |
| D | seen | foreground_iou | 89.047433% | 89.047277% | -0.00015576 |
| D | seen | boundary_iou | 72.965822% | 72.965996% | +0.00017378 |
| D | heldout | foreground_iou | 67.959400% | 67.960591% | +0.00119089 |
| D | heldout | boundary_iou | 38.786270% | 38.786742% | +0.00047150 |
| D | heldout | Glass Door 召回 | 82.246242% | 82.248084% | +0.00184177 |
| D | heldout | Floor Glass 召回 | 75.106790% | 75.108431% | +0.00164140 |

90 个对照条目中，89 个符合原阈值，1 个超差。核心指标（4 项分割指标与两个目标未见类的召回）的最大差值为 0.00184177 个百分点。

### 超出阈值的条目

| 模型 | 子集 | 指标 | 原 E03 GPU | 独立 CPU | 差值（百分点） | 支持像素 |
|---|---|---|---:|---:|---:|---|
| A | heldout | Eyeglass 召回 | 69.724348% | 69.779663% | +0.05531483 | 命中 7,563 → 7,569，分母 10,847 |

严格检查将上述超差标记为失败，因此 GitHub 工作流显示失败。两组推理步骤均成功，数据成员与分母一致。保留原验收阈值和全部超差项。

| 模型 | 最大汇总差（百分点） | 逐图 V1 混淆计数有变化 | 逐图 V2 命中有变化 | 最大逐图 Boundary IoU 差（百分点） |
|---|---:|---:|---:|---:|
| A | 0.05531483 | 4238 | 3871 | 1.87557273 |
| D | 0.00416231 | 4259 | 3893 | 1.19853211 |

## 复现证据与入口

- `github_run.json` 记录两个作业及归档 ZIP 的 SHA256。`inputs.json` 记录发布资源下载地址、字节数和哈希。
- `A/evaluation/`、`D/evaluation/` 保存逐图 CSV 与汇总 JSON。`comparison_all.csv` 汇集原始 GPU 与独立 CPU 的完整差值。
- [工作流](../../.github/workflows/group24-e04.yml) 给出依赖安装、测试资产准备、推理和比较的完整命令。输入只需 D03 清单、V1 测试原图/二值标签、V2 测试类别标签与已发布权重。

逐图计数发生变化的样本已列入汇总。跨平台数值差异的具体来源没有通过单独的控制实验归因。
