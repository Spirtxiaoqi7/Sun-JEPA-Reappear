# InSpatio 报告复算与三摄像头独立原型

**分开看两种证据。** [论文表 3](https://arxiv.org/html/2612.21930v1#S4.T3) 的真机成绩属于原作者。这里用它的汇总数做算术复核。另一部分来自独立建立的双臂交接模型，使用不同任务的公开仿真示范，只完成 4/15 个拟合。没有完成正式留出评估和闭环测试，因此没有本原型的抓取成功率。

## 公开报告如何读

| 原作者方法 | 标准条件 ID | 彩色光照 env | 陌生商品 object |
|---|---:|---:|---:|
| π₀.₅ | 81/88 | 39/44 | 32/40 |
| INTACT | 71/88 | 19/44 | 20/40 |
| CaP | 72/88 | 26/44 | 21/40 |

[分母与范围](paper/real_counts.csv) 的 ID 为 22 件各 4 次，env 为 22 件各 2 次，object 为 20 件各 2 次。INTACT 的 80.7% 来自 71/88，不能推断在其他条件或每一件上都成立。若有 n 件、每件 k 次、总成功 s 次，则全过的件数在 max(0, s−n×(k−1)) 到 floor(s/k) 之间。彩色光照下 π₀.₅ 至少 17 件两次全过，INTACT 至多 9 件。陌生商品分别至少 12 件、至多 10 件。

由总数推出来的件数范围见[单方法](paper/object_bounds.csv)与[两方法差异](paper/pair_bounds.csv)。分项上下界分别取极值，可以来自不同的可能排列。没有逐件结果或同一起点配对记录。Wilson 区间按独立伯努利试次近似，重复试同一件会影响解释。[分数差](paper/real_gaps.csv)也不能代替逐试次配对推断。

## 独立原型实际做到了哪一步

[训练清单](prototype/runs.csv)包含全部预定的 15 项。种子 3072、3073 的 direct 与 full 共 4 项各跑到 1,800 步，逐对初始化和采样散列相同。种子 3074 的 direct 最后一条可见记录在第 700 步，未写出完成权重，另 10 项没有启动。每 50 步记一条，另含第一步。计划总步数不能当实际完成步数。保留 [5 份逐步日志](prototype/logs) 和已完成文件的摘要，未包含权重。

[原型实现](prototype/architecture.py)是按[附录 C.1](https://arxiv.org/html/2612.21930v1#A3.SS1)和[附录 D](https://arxiv.org/html/2612.21930v1#A4)编写的 PyTorch 参考。每次输入三路 RGB、上一条 14 维命令与一条恒定英文，无法测量语言泛化。视觉主干为共享 ResNet-18，每路单独 BN，8 个 token，经两层跨视图注意力投影到 192 维。两组都将残差预测的目标表征送入动作头，预测 32 行关节命令。宽度、注意力头数、具体门控、文本处理、增强强度、基函数宽度和损失权重由本实验选择。

direct 用动作损失。full 另用当前特征正则、真实未来表征条件下的辅助动作损失，以及第 32 步状态和命令嵌入预测。总损失按日志的 direct + 0.1 × sigreg + 0.5 × aux_action + 0.5 × state + 0.25 × command 求和。训练期未来图与当前帧分开做批归一化。全模型 18,182,414 参数，批量 32。直接组每次完成约 240 秒，完整组约 453 秒，包含同步的训练更新，同一主机有其他负载。训练损失和耗时不衡量闭环能力。current、teacher、direct2 是未启动的预定消融。

[样本切分](prototype/split.csv)中前 20 段训练，共 4,230 帧，4,210 个窗口。其余 30 段共 6,300 帧，只做了数据完整性与标定诊断。[成像核查](prototype/alignment_summary.csv)仅用训练开局，对比原光栅、腕相机近裁剪面调整和颜色校正。它只测像素误差。[基函数误差](prototype/basis_train.csv)是训练命令投影诊断，也不代表策略测试。

## 复核与资料入口

在本目录执行 `python -B -S verify.py`。仅需 Python 3.10 以上标准库，核查真机分母范围、训练状态、切分、同批次与总损失，不启动模型。

- 论文对应[项目版本](https://github.com/inspatio/InSpatio-R2S2R/tree/4a076bbc238db27791240d719d78ae33aec5048a)与[资源版本](https://huggingface.co/datasets/inspatio/R2S2R/tree/e414456f9b8093061ccc71eb9566d352448c4d61)。核查时未找到 4,400 条成套演示与 INTACT 训练权重，无法按原商品入篮任务重放。
- 替代数据为 [RoboTwin 2.0 的 PiPER handover_block](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/blob/3dc3b798668feb99ac61cc9086d84cbcc3d79186/dataset/handover_block/piper_clean_50.zip)。这是同一长块的双臂交接后落到蓝垫。仅发布自行计算的统计、切分索引和训练日志。原数据、图像、第三方实现、模型和仿真资产须从出处另取。

