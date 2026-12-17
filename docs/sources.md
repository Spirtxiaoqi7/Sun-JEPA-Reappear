# 来源与结论边界

记录截至 2026 年 12 月 17 日。这里的“原作者”指第一作者孙俊涵（Junhan Sun）及相应论文的合作者。工程目录名只标识研究对象，所有复测均由本项目独立整理。

## 三个时间点

| 来源 | 能核实的内容 | 不能据此推出的内容 |
|---|---|---|
| [INTACT 论文第二版](https://arxiv.org/abs/2607.26056v2) · [公开仓库](https://github.com/zju3dv/INTACT-JEPA/tree/f0907464299f29a19844fdcae835f8a47749e5d9) | 共享模块学习局部动作和目标条件下的动作，可从当前图和目标图直接给出控制量 | 给定目标图的成功率不能换算成听懂自然语言的成功率 |
| [SADL 论文](https://arxiv.org/abs/2611.21596v1) · [代码快照](https://github.com/zju3dv/SADL/tree/45dc31a0c7019231932fe28dce28d49037a8cdda) · [模型文件](https://huggingface.co/DavidSunok/SADL/tree/d44b6a05eeebe8e6c3440f038cb549b058c8c156) | 检查投影之前的视觉表征，向编码器添加随训练状态变化的约束。[作者本人在 12 月 2 日](https://x.com/DavidSunok47/status/2127819430587748831)把它与缓解表征退化、坍塌联系起来 | 仅凭编码器差异增大，不能推断下游动作一定更好 |
| [12 月 13 日作者原帖](https://x.com/DavidSunok47/status/2132123317746499813) · [同日回复](https://x.com/DavidSunok47/status/2132133109256913271) | 作者声称已经解决 JEPA，预告多模态和开源 | 原帖没有定义“解决”的验收条件，也没有指定模型文件。不能把“已经解决具身智能”归成原帖原话 |

[12 月 14 日 Hao Zhang 的转述](https://x.com/HaoZhang623/status/2132369233614967188)提到表征可解释、与智能体或语言模型结合、能按口头要求调整速度和稳定性。[另一次发布的短片和图片](https://x.com/HaoZhang623/status/2132403353590100136)描述了双臂交接。[第四张图](https://x.com/HaoZhang623/status/2132403353590100136/photo/4)还提到了无语言输入。两组材料的条件不同，公开记录没有证明它们来自同一套权重。[后续说明](https://x.com/HaoZhang623/status/2132583208495751168)也将社区语言方案归为推测实现。

## 为什么同一份旧权重会得到两组成绩

- [CLEAR 的评测记录](https://github.com/DavidSunok/CLEAR-LeWM/tree/18275b66b26899ea451ecdfacf4710a7c3062e5c/results/v1.0.0)提供评测口径和作者已算好的结果。按相同分母读这些文件与自行运行策略是两件事。
- [原始 Direct 接口](https://github.com/zju3dv/SADL/blob/45dc31a0c7019231932fe28dce28d49037a8cdda/src/model/prior_only_solver.py#L17-L30)对应的存档每 25 步读新图。本项目核对[首块实现](https://github.com/zju3dv/SADL/blob/45dc31a0c7019231932fe28dce28d49037a8cdda/src/model/shared_model.py#L119-L124)，执行直接输出的 5 步后就看实际画面。分数差额不代表性能改进。
- [SADL 附录 C.2](https://arxiv.org/html/2611.21596v1#A3.SS2)说明测试题的来源。[公开切分实现](https://github.com/zju3dv/SADL/blob/45dc31a0c7019231932fe28dce28d49037a8cdda/src/sampling.py#L118-L129)以片段为单位。本项目另按整段示范排除相关回合。重建候选片段只能确定可能的交集，不能证明原权重曾见过某一帧。
- 本次固定版本之后还有[上游修订](https://github.com/zju3dv/SADL/tree/dc19e23622091251d84ce31cf69b6f8c9e5c493c)。不同版本、归一化方案和训练时间点要分开报告。

## 社区与独立对照

| 可追溯的材料 | 本项目如何使用 |
|---|---|
| [vanwayplus 的早期版](https://github.com/vanwayplus/open_solved_jepa/tree/fe5a80305fbfded21a6a9d4c81e4aad59253b38d) · [后续版](https://github.com/vanwayplus/open_solved_jepa/tree/83d3af6bd679f65f5573591074dbd1e550533523) | 早期版手工给出部分词义方向，后续版改用中心化文本特征。结果按版本区分 |
| [leehomyc 的独立审计](https://github.com/leehomyc/jepa-audit/tree/98c4d2e05c4bc7fdc588e9a061d3380fb891be39) · [Roll-JEPA](https://github.com/teee000/Roll-JEPA/tree/a5cb4fabc3de92a4c3bbd7d830b608bc0ee4e971) | 对照训练目标、任务输入和实验预算，不能用社区项目数量代替独立复验次数 |
| [LIBERO 数据制作代码](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/scripts/create_dataset.py#L175-L227) | 核对记录画面与动作生效的顺序，解释为什么补做时序对齐训练 |
| [RoboTwin 交接任务](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/envs/handover_block.py) · [公开数据入口](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186/dataset/handover_block) | 确定物体、目标位置与开爪规则，在仿真里另查接触和释放 |
| [JEPA-Flow v1.0](https://github.com/sudomarcma/jepa-flow-robotwin/releases/tag/v1.0) | 复测另一团队公开权重。模型规模、视觉语言预训练和控制接口与早期传闻不同 |
| [影溯报告表 3](https://arxiv.org/html/2612.21930v1#S4.T3) · [附录 C.1](https://arxiv.org/html/2612.21930v1#A3.SS1) · [代码与试验计数](https://github.com/inspatio/InSpatio-R2S2R/blob/4a076bbc238db27791240d719d78ae33aec5048a/README.md#L44-L61) | 核对真机入篮次数和三相机模型结构。真机成绩归影溯团队。三摄重建改用交接任务，未得正式闭环成绩 |
| [JEPA-WAM 表 15](https://arxiv.org/html/2608.09381v1#A5.T15) · [表 3](https://arxiv.org/html/2608.09381v1#S4.T3) | 阅读另一团队在现有 VLA 上增加预测监督的正面结果。真机完成度含部分得分，不能和整项成功率混用 |

## 进一步阅读

[图像上的联合嵌入预测](https://arxiv.org/abs/2301.08243)解释了怎样在特征空间预测。[CKA 原文](https://arxiv.org/abs/1905.00414)说明如何对照不同网络的内部表示。[OpenVLA](https://arxiv.org/abs/2406.09246)和 [π₀](https://arxiv.org/abs/2410.24164)是视觉语言动作路线的例子。上述链接保留作者和原始发布渠道，外部资料的使用条件以各项目为准。
