---
layout: post
title: '目标检测(object Detection) IV：标签分配策略'
date: 2024-01-11
author: 郑之杰
cover: 'https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-4-assignment-cover.png'
tags: 深度学习
---

> Object Detection part IV: Label Assignment Strategies.

**目标检测(Object Detection)**任务是指在图像中检测出可能存在的目标；包括定位和分类两个子任务：其中定位是指确定目标在图像中的具体位置，分类是确定目标的具体类别。给定图像$x$，检测器输出无序集合$$\left\{(p_i,b_i,s_i)\right\}_{i=1}^{N}$$，其中$p_i$是类别分布，$b_i=(x_i,y_i,w_i,h_i)$是边界框，$s_i$表示目标性或检测置信度。

本文是**目标检测**系列的第四篇。全系列分为以下四篇：
- [I. 目标检测器](https://0809zheng.github.io/2024/01/08/object-detection-1-detectors.html)：介绍传统目标检测流程与深度学习目标检测器。
- [II. 评估指标与损失函数](https://0809zheng.github.io/2024/01/09/object-detection-2-metrics-loss.html)：介绍目标检测的评估指标与分类/边界框回归损失。
- [III. 非极大值抑制](https://0809zheng.github.io/2024/01/10/object-detection-3-nms.html)：介绍过滤重复检测框的非极大值抑制算法。
- **IV. 标签分配策略**：介绍训练时匹配预测框与真实目标的标签分配策略。

**标签分配(label assignment, LA)**策略是指在训练目标检测器时，为特征图不同位置的预测样本分配合适的标签，用于计算损失。本文从基本匹配形式出发，介绍静态分配、动态一对多分配、软标签分配以及一对一与混合分配。

- **[1. 标签分配的基本形式](#label-assignment)**
- **[2. 静态分配策略](#section-2)**
  - [Anchor-based的静态分配策略](#method-anchor-based)
  - [Anchor-free的静态分配策略](#method-anchor-free)
- **[3. 动态一对多分配策略](#section-3)**
  - [Dynamic Label Assignment（DLA）：随训练状态更新正样本阈值](#method-dynamic-label-assignment-dla)
  - [HAMBox：在线补充高质量正锚框](#method-hambox)
  - [ATSS：以候选统计量自适应确定正样本](#method-atss)
  - [SimOTA：以联合代价动态确定正样本数量](#method-simota)
  - [Dynamic Soft Label Assigner（DSLA）：联合中心先验与预测质量](#method-dynamic-soft-label-assigner-dsla)
- **[4. 软标签分配策略](#section-4)**
  - [Noisy Anchor：用定位与分类质量生成软监督](#method-noisy-anchor)
  - [AutoAssign：可微分地学习正负样本权重](#method-autoassign)
  - [SAPD：按锚点位置与金字塔层级软加权](#method-sapd)
  - [TOOD：对齐分类置信度与定位质量](#method-tood)
- **[5. 一对一与混合分配策略](#section-5)**
  - [Hungarian Matching：全局二分图一对一匹配](#method-hungarian-matching)
  - [Minimum Cost Assignment (MCA)：稠密检测器的一对一分配](#method-minimum-cost-assignment-mca)
  - [Consistent Dual Assignments：训练一对多、推理一对一](#method-consistent-dual-assignments)

<a id="label-assignment"></a>

# 1. 标签分配的基本形式

**标签分配（label assignment）**决定每个真实目标（**GT**）监督哪些预测单元（**anchor**、**key point** 或 **query token**）。分配策略同时决定正负样本数量、分类与定位的一致性，以及模型是否需要**NMS**。

按监督关系可区分：
- **一对多分配**：一个真实目标监督多个预测，提供密集梯度，但推理时通常需要去重；
- **一对一分配**：每个真实目标只匹配一个预测，支持集合式无**NMS**输出，但训练初期监督更稀疏；
- **混合分配**：训练期同时使用一对多与一对一分支，推理只保留一对一结果。

在一对多框架内，还可按分配依据区分静态、动态和软标签方法：
- **硬标签分配(hard LA)**策略是指根据阈值把样本划分为正样本或者负样本。依据在训练阶段是否动态调整阈值，硬标签分配策略又可以细分为静态和动态两种：
  - **静态分配**策略主要依据于模型的先验知识（例如距离阈值和**iou**阈值等）来选取不同的正负样本；
  - **动态分配**策略依据在训练阶段采用不同的统计量来动态地设置阈值，并划分正负样本；如**DLA**, **MCA**, **HAMBox**, **ATSS**, **SimOTA**, **DSLA**。
- **软标签分配(soft LA)**策略则会根据预测结果与**GT**计算正负权重，在候选正样本(中心点落在**GT**框内)的基础上依据正负样本权重分配正负样本，且在训练的过程中动态调整分配权重。常见的软标签分配策略包括**Noisy Anchor**, **AutoAssign**, **SAPD**, **TOOD**。

<a id="section-2"></a>
# 2. 静态分配策略

<a id="method-anchor-based"></a>
### ⚪ Anchor-based的静态分配策略

**Anchor-based**的静态分配策略是基于**IoU**阈值来实现的，通过计算预测框和**GT**之间的交并比来划分正负样本；常应用在**Faster RCNN**、**YOLO**等网络中。流程如下：
1. 初始化时假设每个**anchor**的**mask**都是$-1$，表示都是忽略**anchor**
2. 计算每个**anchor**和所有**GT**的**IoU**，把最大**IoU**小于**neg_iou_thr**的**anchor**的**mask**设置为$0$，表示负样本(背景样本)
3. 把最大**IoU**大于**pos_iou_thr**的**anchor**的**mask**设置为$1$，表示该**anchor**负责预测该**gt bbox**，是正样本
4. 可能会出现某些**GT**没有分配到对应的**anchor**，因此对于每个**GT**还需要找出最大**IoU**的**anchor**位置，如果其**IoU**大于**min_pos_iou**，将该**anchor**的**mask**设置为$1$，表示该**anchor**负责预测该**GT**

在该分配策略中，每个**anchor**最多只能预测一个**GT**，而每个**GT**可能由多个**anchor**负责预测；**IoU**介于**neg_iou_thr**和**pos_iou_thr**之间的**anchor**可能被忽略。

<details markdown="1">
<summary>代码实现</summary>

```python
# overlaps 表示anchor与gt的交并比矩阵
# 1. 所有index全部设置为-1，表示忽略anchor
assigned_gt_inds = overlaps.new_full((num_bboxes),
                                     -1,
                                     dtype = torch.long)

# 计算每个anchor和哪个gt的iou最大
max_overlaps, argmax_overlaps = overlaps.max(dim=0)
# 计算每个gt和哪个anchor的iou最大
gt_max_overlaps, gt_argmax_overlaps = overlaps.max(dim=1)

# 2. 对于每个anchor，如果其和gt的最大iou小于阈值neg_iou_thr，则分配负样本
assigned_gt_inds[(max_overlaps >= 0)
                 & (max_overlaps < neg_iou_thr)] = 0

# 3. 对于每个anchor，如果其和gt的最大iou大于阈值pos_iou_thr，则分配正样本
pos_inds = max_overlaps >= pos_iou_thr
assigned_gt_inds[pos_inds] = argmax_overlaps[pos_inds] + 1

# 4. 对于每个gt，如果其和anchor的最大iou大于阈值min_pos_iou，则分配正样本
for i in range(num_gts):
    if gt_max_overlaps[i] >= min_pos_iou:
       assigned_gt_inds[gt_argmax_overlaps[i]] = i + 1 
```

</details>

<a id="method-anchor-free"></a>
### ⚪ Anchor-free的静态分配策略

**Anchor-free**的静态分配策略是基于距离阈值来实现的。以**FCOS**模型为例，将输入图像上的位置作为**anchor point**的中心点，并且对这些**anchor point**进行回归。
1. 由于**Anchor-free**方法通常是多尺度预测输出，因此需要首先考虑**GT**由哪一个输出层具体负责。首先设计**min_size**和**max_size**来确定某个**GT**到底由哪一层负责，比如设置$0, 64, 128, 256, 512$和无穷大，则第**1**层负责预测尺度在**0~64**范围内的**GT**，第**2**层负责预测尺度在**64~128**范围内的**GT**，其余类推。通过该分配策略就可以将不同大小的**GT**分配到最合适的预测层进行学习。
2. 然后需要确定在每个输出层上面，哪些空间位置是正样本区域，哪些是负样本区域。采用**center sampling**来确定正负样本，具体是：引入了**center_sample_radius**(基于当前**stride**参数)的参数用于确定在半径范围内的样本都属于正样本区域，其余区域作为负样本。默认配置**center_sample_radius=1.5**，以第**1**层为例，其**stride=8**，在该输出层上基于**gt bbox**中心点为起点，在半径为**1.5*8=12**个像素范围内都属于正样本区域。

<a id="section-3"></a>
# 3. 动态一对多分配策略

<a id="method-dynamic-label-assignment-dla"></a>
### ⚪ **Dynamic Label Assignment（DLA）**：随训练状态更新正样本阈值
- **paper**：[**Dynamic R-CNN: Towards High Quality Object Detection via Dynamic Training**](https://arxiv.org/abs/2004.06002)

两阶段检测器训练中**proposal**的质量分布是不断变化的：随着回归器的迭代，**proposal**与**GT**的**IoU**整体越来越高，而固定的正样本**IoU**阈值是针对训练初期的分布设计的，训练后期大量低质量样本仍被划分为正样本并主导分类器的监督。

**Dynamic R-CNN**让标签分配随训练过程动态演化：正样本**IoU**阈值$T_{now}$每隔$C$个迭代更新一次，其计算方式为：首先计算每个**ROI**和所有**GT**的最大**IoU**值，在每张图片上选取第$K_{I-th}$个最大值，记该值为$T_{K}^{(i)}$，遍历所有图片求均值作为$T_{now}$：

$$
T_{now} = \frac{1}{N_{img}} \sum_{i=1}^{N_{img}} T_{K}^{(i)}
$$

随着**proposal**质量提升，$T_{now}$逐渐增大，正样本的定义越来越严格，分类器的训练焦点持续向高质量**proposal**转移。

<a id="method-hambox"></a>
### ⚪ **HAMBox**：在线补充高质量正锚框
- **paper**：[**HAMBox: Delving into Online High-quality Anchors Mining for Detecting Outer Faces**](https://arxiv.org/abs/1912.09231)

**HAMBox**的出发点是一个关键观察：随着训练进行，回归网络会把大量初始**IoU**很低、未被划分为正样本的**anchor**逐步拉向**GT**，最终成功的预测中有相当一部分来自这些初始未匹配的**anchor**；而静态的**IoU**阈值分配无法利用它们，导致许多**GT**（尤其是位于图像边界的截断目标）匹配到的正样本远少于预期。

**HAMBox**据此提出在线高质量**anchor**挖掘，在保证**IoU**质量的前提下，尽可能保证每个**GT**都有指定数目的$K$个**anchor**进行匹配(并没有保证一定要$K$个)。
- 将每个**GT**匹配到**IoU**大于阈值的**anchor**，如果匹配到$K$个正样本，则不需要补充；否则假设只匹配到$M$个正样本；
- 在每次前向传播之后，每个**anchor**通过回归得到回归框$B_{reg}$；对每个未匹配完成的**GT**计算它与$B_{reg}$的**IoU**值，然后补偿$K-M$个**unmatched anchor**：
  - **IoU**要大于阈值$T$
  - 对上一步得到的**anchor**进行排序，选择**IoU**最大的**top-(K-M)**个**anchor**做补偿。

通过在线补充正样本，**HAMBox**为每个**GT**提供了更充分的监督信号，在**2019**年的**WIDER FACE**与**WIDER Pedestrian**挑战赛上均取得第一名的成绩。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-084-hambox.png)


<a id="method-atss"></a>
### ⚪ **ATSS**：以候选统计量自适应确定正样本
- **paper**：[**Bridging the Gap Between Anchor-based and Anchor-free Detection via Adaptive Training Sample Selection**](https://arxiv.org/abs/1912.02424)

**ATSS**指出**anchor-based**与**anchor-free**检测器的性能差异本质上来自正样本的定义方式。它根据**anchor**中心与**GT**中心的**L2**距离和自适应**IoU**阈值选择正负样本：
1. 针对每个**GT**，在每个尺度的特征图上计算**anchor**中心点到**GT**中心的$l_{2}$距离，选取其中最小的前$k$(默认为$9$)个作为候选正样本；
2. 计算每个**GT**与候选样本的**IoU**，并统计这些**IoU**的均值$\mu_g$和标准差$\sigma_g$；
3. 以候选样本**IoU**统计量的均值与标准差之和作为该**GT**的阈值：

    $$
    t_g = \mu_g + \sigma_g
    $$

    大于等于$t_g$且中心位于**GT**内部的候选样本为正样本，其余为负样本。

阈值$t_g$随每个**GT**的尺度与候选分布自动变化：大目标候选的**IoU**整体更高，阈值相应更高；小目标则自动放宽。整个分配只依赖简单统计量，唯一的超参数$k$在不同数据集上无需调整。使用该方法后，**anchor-based**与**anchor-free**检测器性能对齐，在**COCO**上使用**ResNet-50**达到$39.3$**AP**、**ResNet-101**达到$41.5$**AP**。

<a id="method-simota"></a>
### ⚪ **SimOTA**：以联合代价动态确定正样本数量
- **paper**：[**YOLOX: Exceeding YOLO Series in 2021**](https://arxiv.org/abs/2107.08430)

**SimOTA**是对**OTA**（最优传输分配）的简化：**OTA**把标签分配建模为最优传输问题，每个**GT**是提供$k$个正标签的供应方，每个预测位置是需求方，通过最小化全局传输代价求解分配；**SimOTA**不再求解全局传输，而是基于代价矩阵为每个**GT**独立地选择动态数量的正样本，在训练的过程中动态选择正负样本：
1. 将落在**GT**框内的特征点作为候选正样本；
2. 计算候选正样本与**GT**的分类交叉熵$l_{cls}$和回归损失$l_{reg}=-\log(\text{IoU})$，加权求和得到代价矩阵（实现中权重为$1:3$）：

  $$
  \text{cost} = l_{cls} + 3\cdot l_{reg}
  $$

3. 计算**GT**与候选预测框的**IoU**，取最大的$k$个值（默认$k=10$）求和并向下取整，且至少取$1$，得到该**GT**的动态正样本数量$k_{dynamic}$；预测质量越高的**GT**获得越多的正样本；
4. 针对每个**GT**，选择代价最小的$k_{dynamic}$个候选样本作为正样本；若一个样本被分配给多个**GT**，只保留代价最小的匹配。

正样本的数量与位置都由当前的预测质量决定，**SimOTA**因此能够随训练状态自动调整监督密度，是**YOLOX**取得高性能的关键组件之一。


<a id="method-dynamic-soft-label-assigner-dsla"></a>
### ⚪ **Dynamic Soft Label Assigner（DSLA）**：联合中心先验与预测质量
- **paper**：[**RTMDet: An Empirical Study of Designing Real-Time Object Detectors**](https://arxiv.org/abs/2212.07784)

**Dynamic Soft Label Assigner**综合中心先验、框回归质量和分类质量构造匹配代价。对于候选点$(x_i,y_i)$、对应步长$s_i$和真实框中心$(x_{gt},y_{gt})$，先定义归一化距离与软中心先验：

$$
d_i=\left\|\frac{(x_i-x_{gt},y_i-y_{gt})}{s_i}\right\|_2,
\quad C_{center}=\alpha^{d_i-\beta}
$$

其中$\alpha>1$，$\beta$控制低代价中心区域的半径。回归代价与分类代价可写为：

$$
C_{reg}=-\log(\operatorname{IoU}),
\quad C_{cls}=\operatorname{CE}(P,Y_{soft})(Y_{soft}-P)^2
$$

通过计算上述三个损失的和得到最终的 **cost_matrix** 后, 再使用 **SimOTA** 决定每一个 **GT** 匹配的样本的个数并决定最终的样本。具体操作如下所示：
1. 首先通过自适应计算每一个 **GT** 要选取的样本数量： 取每一个 **GT** 与所有 **bboxes** 前 **13** 大的 **IoU**, 得到它们的和取整后作为这个 **GT** 的 样本数目 , 最少为 **1** 个, 记为 **dynamic_ks**。
2. 对于每一个 **GT** , 将其 **cost_matrix** 矩阵前 **dynamic_ks** 小的位置作为该 **GT** 的正样本。
3. 对于某一个 **bbox**，如果被匹配到多个 **GT**，则将这些匹配中 **cost_matrix** 最小的 **GT** 作为其 **label**。

<a id="section-4"></a>
# 4. 软标签分配策略

<a id="method-noisy-anchor"></a>
### ⚪ **Noisy Anchor**：用定位与分类质量生成软监督
- **paper**：[**Learning from Noisy Anchors for One-stage Object Detection**](https://arxiv.org/abs/1912.05086)

单阶段检测器按**anchor**与**GT**的**IoU**硬性划分正负样本，处于阈值附近的**anchor**标签存在歧义性，这种不完美的标签分配会给训练引入噪声。**Noisy Anchor**为每个**anchor**设计与**GT**相关联的清洁度分数（**cleanliness score**），同时作为软标签与样本重加权因子，缓解噪声标签的影响。对每个**GT**根据**IoU**分别选出**TOP-N**样本作为候选正样本$A_{pos}$和候选负样本$A_{neg}$，并为其设置软标签：

$$
c = \begin{cases}
\alpha\cdot \text{loc_a} + (1-\alpha)\cdot \text{cls_c}, & b \in A_{pos} \\
0, & b \in A_{neg}
\end{cases}
$$

**loc_a**表示定位置信度，采用预测**box**和对应的**GT**之间的**IOU**衡量；**cls_c**表示分类置信度，通过网络**head**直接预测。二者都能在前向传播中直接得到，不增加额外的计算开销。对于候选正样本$A_{pos}$，进一步引入了损失函数的软权重：

$$
r = \left( \alpha\cdot f(\text{loc_a}) + (1-\alpha)\cdot f(\text{cls_c}) \right)^\gamma
$$

其中$f(x)=1/(1-x)$对输入进行单调放大，指数$\gamma$进一步拉大权重之间的方差，使高质量样本获得明显更大的权重。清洁度分数$c$作为软标签监督分类分支的训练，软权重$r$同时作用于定位与分类损失，从标签与损失两个层面提高定位与分类的准确性。

<a id="method-autoassign"></a>
### ⚪ **AutoAssign**：可微分地学习正负样本权重
- **paper**：[**AutoAssign: Differentiable Label Assignment for Dense Object Detection**](https://arxiv.org/abs/2007.03496)

**AutoAssign**把正负样本的划分转化为完全可微的连续权重，实现对**GT**框内物体的形状自适应，以及不同**FPN**层物体正负样本的自动划分。所有**FPN**特征点落在**GT**框内的位置构成候选正样本集$S_n$，其余位置为负样本。

对候选正样本$i\in S_n$，先定义联合置信度，并通过温度系数放大置信度之间的差异：

$$
\mathcal{P}_i^+ = \mathcal{P}_i^{cls}\cdot \mathcal{P}_i^{loc}, \quad C(\mathcal{P}_i^+) = e^{\mathcal{P}_i^+/\tau}
$$

其中$\mathcal{P}_i^{cls}$是分类置信度，$\mathcal{P}_i^{loc}$是预测框与**GT**的**IoU**，$\tau$是控制高、低置信度位置对正损失贡献的超参数（实现中取$\tau=1/3$）。中心先验采用按特征层步长归一化的高斯分布：

$$
G(\vec{d}\mid \vec{\mu},\vec{\sigma}) = e^{-\frac{(\vec{d}-\vec{\mu})^2}{2\vec{\sigma}^2}}
$$

其中$\vec{d}$是位置到**GT**中心的偏移，$\vec{\sigma}$是逐类别可学习的参数。正样本权重由置信度与中心先验的乘积归一化得到：

$$
w_i^+ = \frac{C(\mathcal{P}_i^+)G(\vec{d}_i)}{\sum_{j\in S_n} C(\mathcal{P}_j^+)G(\vec{d}_j)}
$$

负样本权重由该位置的定位质量决定：

$$
w_i^- = 1-f(iou_i), \quad f(iou_i)=\frac{1}{1-iou_i}
$$

其中$iou_i$是该位置预测框与所有**GT**的最大**IoU**，背景位置的负权重为$1$。候选的预测质量越高，其负权重越小；当$iou_i>0$时$w_i^-$取负值，负损失项转变为对该位置前景置信度的奖励。总损失综合候选正样本的正权重与所有位置的负权重：

$$
\mathcal{L} = -\sum_{n=1}^{N}\log \left(\sum_{i\in S_n} w_i^+\mathcal{P}_i^+\right) -\sum_{k\in S}\log \left(1-w_k^-\mathcal{P}_k^-\right)
$$

其中$\mathcal{P}_k^-$是位置$k$的前景概率。整个加权过程随预测质量与空间位置连续变化，无需任何预设阈值。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-052-65349bd6.png)

<a id="method-sapd"></a>
### ⚪ **SAPD**：按锚点位置与金字塔层级软加权
- **paper**：[**Soft Anchor-Point Object Detection**](https://arxiv.org/abs/1911.12448)

**SAPD**针对锚点检测中的两类“注意力偏差”提出软加权：一是把每个目标硬性分配到单一金字塔层级，丢失了其他层级对该目标的判别信息；二是同一层级内所有正锚点对损失的贡献相同，忽略了锚点位置相对目标的适配程度。为此它设计了层级与位置两个层面的软权重。

**软加权锚点（Soft-Weighted Anchor Points）**：每个目标$B$的有效区域$B_v$是其中心收缩框$B_v=(c,x,y,\epsilon w,\epsilon h)$（$\epsilon=0.2$为收缩因子），只有落在$B_v$内的锚点才参与该目标的监督。对其中锚点$p_{lij}$，权重由它到$B$四条边界的距离决定：

$$
f(p_{lij},B)=\left[\frac{\min(d_{lij}^l,d_{lij}^r)\min(d_{lij}^t,d_{lij}^b)}{\max(d_{lij}^l,d_{lij}^r)\max(d_{lij}^t,d_{lij}^b)}\right]^\eta
$$

其中$d^l,d^r,d^t,d^b$分别是锚点到$B$左、右、上、下边界的距离，$\eta=1.0$控制衰减速度。该权重在目标中心处取$1$，越靠近边界越小；负锚点的权重为$1$。



**软选择金字塔层级（Soft-Selected Pyramid Levels）**：设计一个与检测器联合训练的元选择（**meta-selection**）网络，由三层$3\times 3$卷积（无填充）加**ReLU**与一个全连接层加**softmax**组成。它以目标的各层级特征响应为输入，输出各特征金字塔层级的概率分布$w_l^B$，作为该目标在层级$l$上的损失加权因子；以“使该目标损失最小的金字塔层级”为**one-hot**目标，用交叉熵损失监督。最终的锚点权重为：

$$
w_{lij}= \begin{cases}
w_{l}^{B}f(p_{lij},B), & \exists B, p_{lij}\in B_{v} \\
1, & \text{otherwise}
\end{cases}
$$

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-053-6530d84a.jpg)

总损失为锚点损失的加权平均加上元选择网络的损失：

$$
\mathcal{L}=\frac{1}{\sum_{p_{lij}\in p^{+}}w_{lij}}\sum_{lij}w_{lij}\mathcal{L}_{lj}+\lambda \mathcal{L}_{\text{select-net}}
$$

其中$$\mathcal{L}_{lj}$$是锚点$p_{lij}$的**Focal**分类损失与**IoU**回归损失之和，$\lambda$平衡元选择网络的交叉熵损失。**SAPD**在**COCO**上取得了单模型单尺度$47.4\%$的**AP**。


<a id="method-tood"></a>
### ⚪ **TOOD**：对齐分类置信度与定位质量
- **paper**：[**TOOD: Task-aligned One-stage Object Detection**](https://arxiv.org/abs/2108.07755)

针对分类回归任务解耦所带来的空间不一致问题（即要求正样本高置信度高定位，负样本低置信度低定位），**TOOD**设计出一种预测框的度量方式，对预测框进行正负样本的划分：
1. 所有候选点落在**GT**框内即为候选正样本；
2. 针对每个**GT**，计算其与候选正样本的**IoU**值$u$，并与其置信度得分$s$相乘后作为度量值$t=s^\alpha\times u^\beta$；
3. 根据$t$排序选择前$k$个候选正样本作为最终的正样本；
4. 如果一个预测框和多个**GT**进行匹配，则选择**IoU**最大的**GT**。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-085-tood.png)


<a id="section-5"></a>
# 5. 一对一与混合分配策略

<a id="method-hungarian-matching"></a>
### ⚪ **Hungarian Matching**：全局二分图一对一匹配
- **paper**：[**DETR: End-to-End Object Detection with Transformers**](https://arxiv.org/abs/2005.12872)

**DETR**把真实目标补齐为包含“无对象”的集合，并在$N$个预测与$N$个目标之间寻找总代价最小的排列。若$\mathfrak{S}_N$表示所有排列，则最优匹配为：

$$
\hat{\sigma}=\mathop{\arg\min}_{\sigma\in\mathfrak{S}_N}
\sum_{i=1}^{N}\mathcal{L}_{match}\left(y_i,\hat{y}_{\sigma(i)}\right)
$$

匹配代价通常结合类别概率、边界框$L_1$距离与**GIoU**；匈牙利算法求解全局最优的一对一指派。匹配完成后，已配对查询计算分类和框回归损失，未配对查询学习“无对象”类别。每个真实目标只监督一个查询，从训练目标上抑制了重复预测。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-031-5eedb8e2.jpg)

<a id="method-minimum-cost-assignment-mca"></a>
### ⚪ **Minimum Cost Assignment (MCA)**：稠密检测器的一对一分配
- **paper**：[**OneNet: Towards End-to-End One-Stage Object Detection**](https://arxiv.org/abs/2012.05780)

**OneNet**指出：让单阶段检测器实现端到端、无需**NMS**的关键因素是一对一正样本分配，而分配代价中的分类代价是主要成分。它为每个**GT**在所有稠密候选位置中联合考虑分类代价和定位代价：

$$
C = \lambda_{cls}\cdot C_{cls} + C_{loc}
$$

其中$C_{cls}$是预测分类与真实类别的分类损失（如**Focal**损失），$C_{loc}$是预测框与**GT**的回归损失（如**L1**损失），$\lambda_{cls}$是平衡系数。每个**GT**只选择总代价最小的单个位置作为正样本：

$$
\text{positive} = \mathop{\arg\min}_{i} C_i
$$

训练损失在正样本位置上计算分类损失与回归损失（回归损失包含**L1**损失与**IoU**损失），其余位置作为负样本只计算分类损失。最小代价一对一分配使被选中的位置获得显著高于其他位置的置信度：分类代价不断拉大正负样本的得分差距，模型因此能够直接输出唯一的预测。将该方法用于**RetinaNet**与**FCOS**后，在**COCO**上分别取得$37.5$与$38.9$**AP**；在拥挤场景数据集**CrowdHuman**上取得$90.8$**AP50**，且整个过程无需**NMS**。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-086-onenet.png)

<a id="method-consistent-dual-assignments"></a>
### ⚪ **Consistent Dual Assignments**：训练一对多、推理一对一
- **paper**：[**YOLOv10: Real-Time End-to-End Object Detection**](https://arxiv.org/abs/2405.14458)

**YOLOv10**在训练时同时设置一对多头和一对一头。
- 一对多头沿用**TOOD**的对齐度量$t=s^\alpha \times u^\beta$（分类得分$s$与**IoU**质量$u$的加权），为每个**GT**选取度量值最高的前$k$个位置作为正样本，提供密集监督；
- 一对一头采用完全相同的匹配度量，但每个**GT**只保留度量值最高的单个预测，直接学习非冗余输出。

两个头的损失结构相同，正样本只是数量不同，因此一对多分支提供的优化信号可以平滑地迁移到一对一分支。推理时丢弃一对多头，仅保留一对一头的输出，从而在不执行**NMS**的情况下保留稠密检测器的训练效率，同时获得低延迟的端到端检测。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-087-cda.png)

