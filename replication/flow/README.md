# JEPA-Flow 公开策略的独立仿真复测

**归属与停止点**　[JEPA-Flow](https://github.com/sudomarcma/jepa-flow-robotwin/tree/cf2973dfb1e3b075429ddf81bb0eb7fa8df7777d) 是 sudomarcma 的第三方实现，使用预训练视觉和语言网络。此处复测其公开权重，成绩不能归给孙俊涵本人。完成 12 条压力条件、8 个双臂交接初态、1 次原指令重复和 2 次仅清空命令队列的对照。交接原定十个初态，停在八个，余下两个及放杯严格复位复测没有结果，均未纳入分母。

## 实测结果

|组别|原环境判分|限定|
|---|---:|---|
|stress|4/12|中性放杯、中性按铃、擀面杖正令与反令通过。反令仍完成原目标不能算服从新指令|
|handover|0/8|场景种子 100002–100009，每条 800 次控制|
|repeat|0/1|双块 A 原指令复跑，160 条控制摘要相同|
|clear_only|1/2|只弃掉未执行命令，保留原指令。擀面杖过，放杯未过|

双块 A 要求先移红块再叠绿块，B 要求左臂只把绿块左移。两组首帧匹配，双手六维位置的平均差 1.14 厘米，最大差 5.26 厘米。红块横坐标分别从 21.84 厘米移到 0.13 和 0.60 厘米。绿块均留在 −15.73 厘米。两个任务都没按要求完成。换令能改变动作数值，本例没有把操作对象从红块换到绿块。另对[原发布 GIF](https://github.com/sudomarcma/jepa-flow-robotwin/blob/cf2973dfb1e3b075429ddf81bb0eb7fa8df7777d/assets/stress3_identical_scene_branching.gif)独立测量。按每格 240×180 像素排除顶部 27 行，通道领先另两通道最大值超过 65 时计入。两格绿色横向质心都约为 70.7 像素，遮挡和颜色阈值限制了这一判断。

抓擀面杖三组前 35 次控制吻合。放杯换令与仅清空队列的对照在切换前已有差异，不能把后续差异归于语言。多次干预共享场景，表中没有跨条件合并的成功率。

## 动作到底读取了什么

固定五场景第 0 和 40 步的输入。每个条件十块，每块 8×14 个数。推理时清零最终视觉预测读数或动作辅助输出，与原控制相比均为 0/1,120 个数变化。清零上游未来查询向量则有 1,106/1,120 个数变化，清零视觉特征有 978/1,120 个数变化。恢复后逐值一致。查询可通过注意力影响动作。该干预不能回答训练时删除视觉监督是否会损害策略。

## 复测边界与材料

- 训练出的动作网络约 9,311 万参数。[EMA 发布版](https://github.com/sudomarcma/jepa-flow-robotwin/releases/tag/v1.0) 中 ema_step_40000.pt 的 SHA-256 为 `732129c9acd5e6242778687612870c6e67955a3d27b2b67ea70f51d5b3d8ed2f`。视觉为 [V-JEPA 2](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256/tree/b3c1679b7c34d3255ef3547f27c7b226aefab26f)，文本为 [Flan-T5-base](https://huggingface.co/google/flan-t5-base/tree/7bcac572ce56db69c1ea7c8af255c5d7c9672fc2)。
- 依据 [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/11702113eb0ef07d57222e2de88770d020b925c5) 的 Aloha-AgileX 和物体资源，用 SAPIEN 3.0.0b1 移植头部和双腕相机、光栅渲染、初态与判分。控制频率约 15 Hz，物理步频 250 Hz。直接保持模型给出的绝对关节目标，省去原控制接口的插值。这个差异和渲染差异限制了与原结果的直接比较。
- [cases.csv](cases.csv) 一回合一行，n 是已执行的命令数，physics_steps 为物理步数。observations.csv 记录 8,584 次读图时刻的相对位移和命令摘要，位置单位毫米。contacts.csv 压缩保存接触状态变化的物理步，低两位是左指，高两位是右指。空白代表未测或无此字段。video_color_measurements.csv 只含视频颜色区域的计数和坐标和。
- [interventions.csv](interventions.csv)、output_differences.csv、intervention_summary.csv 提供 60 次前向干预的逐块、逐坐标及汇总结果。命令差值以原网络输出计，含关节弧度和归一化夹爪量，不能把混合平均值解释成手指位移。
- 本目录运行 `python -B -S verify.py`。仅需 Python 3.10+ 标准库，离线核对文件摘要、各分母、重复一致性、手部位移、颜色质心和 6,720 个输出差量。未附第三方图像、网格、权重、代码、原命令或完整模拟器。摘要按 LF 换行计算。
