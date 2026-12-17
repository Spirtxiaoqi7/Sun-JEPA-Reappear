# 对照实验与分母说明

[返回首页](../README.md) · [实验方法](methods.md) · [主要结果](summary.csv) · [复算办法](verification.md)

## 让模型自己过门，改一项有多大用？

在 TwoRoom 仿真中，模型要穿过门，在 50 步内到达另一间房里指定的位置。先拿掉测试题所在的整段录像，再用相同的初始参数、样本顺序和测试题训练成对模型。每行只改 SADL 加在视觉编码器上的一项约束。

| 训练条件 | 关掉约束 | 打开约束 | 成功次数变化 |
|---|---:|---:|---:|
| 512 段示范，五轮日程的第一轮末 | 0/300 | 0/300 | 0 |
| 同一批示范，练到第五轮 | 3/300 | **227/300** | +224 |
| 另一套较大规模配置，477,786 个训练片段，完整一轮 | **296/300** | 292/300 | −4 |

最值得注意的是中间一行。原本做对的 3 题全保住了，另外做对 224 题。最后一行也很重要，模型原本就做得好，加约束后没有继续提高。**两边都学动作、都预测未来。** 这是对一个训练部件的检验，不能把 224 次的差写成 JEPA 战胜 VLA。

三份考卷来自 278 个原始回合。上表各行只用了一个训练初值 3072，两种规模的批量、训练日程和计算条件不同。无法仅凭这组数据找出“多少条示范开始有效”的界线。[逐次记录](../replication/official/trials.csv) · [配对统计](../replication/official/paired_effects.csv)

## 复现到的表征，和他说的一样吗？

- **直接用公开旧权重，核对过的内部数值相同。** 取四任务联合模型，在 100 个起点各配两张目标图。我们的调用与原代码在 11 处合计 539,600 个分量逐位相同，其中图像编码和投影占 153,600 个。保留目标图 A，在模型中途把目标编码换成 B 的，头五步动作就和真正给它看 B 时相同。反向也成立。
- **同结构重新训练，保留的信息相似，精度有别。** 大样本加约束版与公开四任务模型在目标图上的编码相似度为 0.947，投影相似度为 0.928。这个指标叫 CKA，反映画面之间的相似关系。用同一方法从投影里读出位置，原模型平均差 2.43 像素，重训版差 5.42 像素。
- **12 月预告的新版，身份尚无法核对。** [原帖](https://x.com/DavidSunok47/status/2132123317746499813)谈到 JEPA、多模态和开源。整个空间可解释、口头调节快慢等具体说法来自[谈话转述](https://x.com/HaoZhang623/status/2132369233614967188)。换掉整份目标能改变动作，仍不足以说明每个含义都能单独控制。

**一个容易混淆的例子。** 在我们自己搭的红蓝抓取仿真里，把“抓红”改成“抓蓝”或反过来，带预测练习的模型在 640 次中有 623 次拿对了新颜色。保留原指令，只把别的 400 个布局里算出的平均红蓝差加到模型内部，换成功的次数却是 0。词一样，东西摆在左右两边时，手要走的方向会反过来。这个对照说明了固定方向的局限，不能替未公开模型下结论。[颜色干预的逐次记录](../replication/multimodal/color_edit/4500/trials.csv) · [怎样控制变量](methods.md)

## 同样的指令和数据，换一种练法呢？

| 对照 | 增加预测等训练目标 | 动作监督对照 | 应当怎样读 |
|---|---:|---:|---|
| [社区旧版，40 个 LIBERO 任务](../replication/community/) | 68/120 | 69/120 | 首批单对初值。两组训练时都用到了未来帧的统计信息 |
| [自建单夹爪，红蓝抓取](../replication/multimodal/grasp/primary/conditions.csv) | 1,161/1,280 | 639/1,280 | 同为 1,500 步，混合组多看了两倍画面 |
| [同一抓取任务，读图总量相同](../replication/multimodal/grasp/budget/final.csv) | 1,161/1,280 | 1,254/1,280 | 动作组练了 4,500 步。相同读图量依然不等于相同耗时 |
| [自建抓放，换几何、画面和摩擦](../replication/multimodal/place/headline.csv) | 1,529/2,640 | 1,590/2,640 | 同为 4,000 步，要求整件物体落稳。三组训练初值的胜负方向不一致 |

看绝对分数容易误判。红蓝抓取在相同训练步数下差得很大，给动作组同样多的看图机会，结果反过来了。不同的训练预算回答不同的问题。JEPA 是学习特征的一种办法，VLA 描述视觉和语言怎样变成动作，两者可以一起用。

## 那组真机八成的数字来自哪里？

[影溯 InSpatio 技术报告表 3](https://arxiv.org/html/2612.21930v1#S4.T3) 用同一批 4,400 段仿真示范做了真机入篮试验。以下为**该团队报告的实物结果**。本仓库只复核了来源、分母和公开材料。

| 模型 | 训练见过的 22 款商品 | 改变灯光 | 换 20 款新商品 | 单次推理 |
|---|---:|---:|---:|---:|
| 约 1,800 万参数的 INTACT，从零训练 | 71/88 | 19/44 | 20/40 | 9.5 ms |
| 预训练 VLA π₀.₅，微调 | 81/88 | 39/44 | 32/40 | 68.6 ms |

小模型一次推理很快，换物体和灯光时的成功率还有差距。两者的预训练条件和算力不同，单次推理时间也不等于整次抓取用时。报告引用了 INTACT 和 SADL，作者名单中没有孙俊涵。不能只凭数字相近，把它和 12 月的预告认作同一模型。

## 从哪里开始复核

| 目录 | 内容 |
|---|---|
| [official](../replication/official/) | 原团队发布权重的数值对照、两室独立训练、目标替换和位置读出 |
| [community](../replication/community/) | 社区推测版、动作监督与删项对照、换词及同桌换目标 |
| [multimodal](../replication/multimodal/) | 自建的红蓝抓取、表征干预、速度指令、4,400 段示范抓放 |
| [handover](../replication/handover/) | 双臂递交积木的接触仿真、成功与失败 |
| [flow](../replication/flow/) | 第三方 JEPA-Flow 权重测试和复测条件的区别 |
| [inspatio](../replication/inspatio/) | 影溯公开资料复核、三摄重建与停止位置 |

在仓库根目录运行 `python -S tools/verify.py` 可以离线检查数据文件是否完整。各项目的复算方式和中止项见[复核说明](verification.md)。仓库不包含原始训练录像、第三方模型权重和完整训练环境。

**English summary.** This is an independent audit of published INTACT and SADL models, community implementations and separate simulation controls. One training configuration improved from 3/300 to 227/300 successful trials. Another went from 296/300 to 292/300. The December announcement could not be tied to a specific released checkpoint. All robot control experiments run here used simulation. The physical robot results above are attributed to InSpatio.
