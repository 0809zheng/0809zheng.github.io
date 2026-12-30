---
layout: post
title: '目标检测(object Detection) II：评估指标与损失函数'
date: 2024-01-09
author: 郑之杰
cover: 'https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-2-metrics-loss-cover.png'
tags: 深度学习
---

> Object Detection part II: Evaluation Metrics and Loss Functions.

**目标检测(Object Detection)**任务是指在图像中检测出可能存在的目标；包括定位和分类两个子任务：其中定位是指确定目标在图像中的具体位置，分类是确定目标的具体类别。给定图像$x$，检测器输出无序集合$\left\{(p_i,b_i,s_i)\right\}_{i=1}^{N}$，其中$p_i$是类别分布，$b_i=(x_i,y_i,w_i,h_i)$是边界框，$s_i$表示目标性或检测置信度。

本文是**目标检测**系列的第二篇。全系列分为以下四篇：
- [I. 目标检测器](https://0809zheng.github.io/2024/01/08/object-detection-1-detectors.html)：介绍传统目标检测流程与深度学习目标检测器。
- **II. 评估指标与损失函数**：介绍目标检测的评估指标与分类/边界框回归损失。
- [III. 非极大值抑制](https://0809zheng.github.io/2024/01/10/object-detection-3-nms.html)：介绍过滤重复检测框的非极大值抑制算法。
- [IV. 标签分配策略](https://0809zheng.github.io/2024/01/11/object-detection-4-assignment.html)：介绍训练时匹配预测框与真实目标的标签分配策略。

目标检测的评估同时要求类别判别正确与边界框定位准确。本文先介绍匹配规则、**Precision／Recall、AP／mAP**及不同基准的评测协议，再介绍常用的分类损失、定位质量学习与边界框回归损失。

- **[1. 目标检测的评估指标](#evaluation-metrics)**
  - [准确率 Precision](#method-precision)
  - [召回率 Recall](#method-recall)
  - [F-Score](#method-f-score)
  - [准确率—召回率曲线 P-R plot](#method-p-r)
  - [平均准确率 Average Precision (AP)](#method-average-precision-ap)
  - [类别平均准确率 mean Average Precision (mAP)](#method-mean-average-precision-map)
- **[2. 目标检测中的损失函数](#loss-functions)**
  - **[2.1 常用的分类损失](#section-2-1)**
    - [交叉熵损失 Cross-Entropy loss](#method-cross-entropy-loss)
    - [Focal Loss：密集目标检测的焦点损失](#method-focal-loss)
    - [Generalized Focal Loss（GFL）：联合质量估计与分布回归](#method-generalized-focal-loss-gfl)
    - [Varifocal Loss：非对称学习IoU感知分类分数](#method-varifocal-loss)
    - [Gradient Harmonized Mechanism（GHM）：梯度协调机制](#method-gradient-harmonized-mechanism-ghm)
    - [Poly Loss：分类损失函数的多项式展开视角](#method-poly-loss)
  - **[2.2 常用的回归损失](#section-2-2)**
    - [L1 / L2 Loss](#method-l1-l2-loss)
    - [smooth L1 loss](#method-smooth-l1-loss)
    - [Dynamic SmoothL1 Loss：高质量目标检测的动态训练](#method-dynamic-smoothl1-loss)
    - [Balances L1 Loss：目标检测的平衡训练](#method-balances-l1-loss)
    - [IoU Loss：交并比损失](#method-iou-loss)
    - [GIoU Loss：通用交并比损失](#method-giou-loss)
    - [DIoU Loss：距离交并比损失](#method-diou-loss)
    - [CIoU Loss：完整交并比损失](#method-ciou-loss)
    - [EIoU Loss：高效交并比损失](#method-eiou-loss)
    - [SIoU Loss：角度交并比损失](#method-siou-loss)
    - [MPDIoU Loss：最小点距离交并比损失](#method-mpdiou-loss)

<a id="evaluation-metrics"></a>

# 1. 目标检测的评估指标

目标检测评估按类别将预测框依置信度从高到低排序，再依据指定的**IoU**阈值与真实框做一对一匹配。一个真实框至多匹配一个预测框，因此同一目标上的重复框除最高优先级匹配外均为假阳性。结果包括：
- 真阳性（**true positive, TP**）：类别正确、与尚未匹配真实框的**IoU**达到阈值的预测；
- 假阳性（**false positive, FP**）：类别错误、定位未达阈值、重复检测或落在背景上的预测；
- 假阴性（**false negative, FN**）：没有被任何有效预测匹配的真实目标；
- 真阴性（**true negative, TN**）：不关心的背景框，因此通常不定义和统计。

在划分检测框的类别时需要计算两者的**交并比 (Intersection over Union, IoU)**，即计算检测区域与**Ground Truth**区域的交集与并集之比：

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-033-6482dd00.jpg)

```python
def IoU(pred, tar, epsilon=1e-12): # [n, 4]  (x1,y1,x2,y2)
    pred_area = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
    tar_area  = (tar[:, 2]  - tar[:, 0])  * (tar[:, 3]  - tar[:, 1])
    inter_lt = np.maximum(pred[:, :2], tar[:, :2])
    inter_rb = np.minimum(pred[:, 2:], tar[:, 2:])
    inter_wh = np.maximum(inter_rb - inter_lt, 0)
    inter_area = inter_wh[:, 0] * inter_wh[:, 1]
    return inter_area / (pred_area + tar_area - inter_area + epsilon)
```

</details>

目标检测的常用评估指标包括准确率、召回率、**F-score**、准确率—召回率曲线**PR**、平均准确率**AP**、类别平均准确率**mAP**。

<a id="method-precision"></a>
### ⚪ 准确率 Precision

**准确率**也叫查准率，是指在所有识别出的物体中**TP**样本所占的比例：

$$
\operatorname{Precision} = \frac{TP}{TP+FP} = \frac{TP}{n_{pred}}
$$

<a id="method-recall"></a>
### ⚪ 召回率 Recall

**召回率**是指在所有**Ground Truth**物体中**TP**样本所占的比例：

$$
\operatorname{Recall} = \frac{TP}{TP+FN} = \frac{TP}{n_{gt}}
$$

<a id="method-f-score"></a>
### ⚪ F-Score

在固定类别和**IoU**匹配阈值下，查准率与召回率随**置信度阈值**变化。降低置信度阈值会纳入更多预测，通常提高召回率并降低查准率。

**F-Score**是准确率和召回率的的调和平均数 (**harmonic mean**)：

$$
F_{score} = \frac{(B^2+1)PR}{B^2P+R}
$$

其中权重$B$调整准确率和召回率的比重关系。$B$越大则越重视召回率，$B$越小则越重视准确率。特别地，当$B=1$时称为**F1-Score**。

<a id="method-p-r"></a>
### ⚪ 准确率—召回率曲线 P-R plot

对于某个指定的预测类别，可以根据给定的交并比阈值$a$把该类别下的所有预测区域划分到**TP**样本和**FP**样本。按照置信度对这些样本倒序排列后，依次计算前$i$个样本的准确率和召回率。例如：

$$
\begin{array}{l|llll}
    \text{编号} & \text{置信度} & \text{类别}& \text{准确率}& \text{召回率} \\
    \hline
    1 & 88.9 & \text{TP} & 1 & 0.2 \\
    2 & 88.0 & \text{TP} & 1 & 0.4 \\
    3 & 86.5 & \text{TP} & 1 & 0.6 \\
    4 & 82.3 & \text{FP} & 0.75 & 0.6 \\
    5 & 77.2 & \text{FP} & 0.6 & 0.6 \\
    6 & 75.3 & \text{TP} & 0.667 & 0.8 \\
    7 & 67.3 & \text{FP} & 0.571 & 0.8 \\
    8 & 64.4 & \text{TP} & 0.625 & 1 \\
\end{array}
$$

随着纳入的预测框增多，累计召回率单调不减，而准确率整体倾向下降但可能局部上升。由此可以绘制**准确率—召回率曲线（P-R plot）**，召回率为横轴，准确率为纵轴：

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-034-6482e86f.jpg)

<a id="method-average-precision-ap"></a>
### ⚪ 平均准确率 Average Precision (AP)

某个类别的**平均准确率 (AP)**定义为该类别对应的**P-R**曲线之下的面积：

$$
AP = \int_0^1P(r)dr
$$

**Precision**与**Recall**的值域在 $0$ 到 $1$ 之间，所以 **AP** 的值域也是在 $[0, 1]$ 范围。由于**P-R**曲线是由离散点构成的曲线，直接计算积分是不可行的。因此对**P-R**曲线进行平滑处理：给定任意一个 **Recall** 值，它对应的 **Precision** 值就等于它右侧的 **Precision** 中最大的值。

$$
p_{interp}(r) = \mathop{\max}_{\overline{r}\geq r}P(\overline{r})
$$

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-035-6482ea61.jpg)

在**Pascal VOC 2009**之前计算**AP**值时采用差值方法：在平滑处理的**P-R**曲线上，取横轴 $0.2-1$ 的 $9$ 等分点的 **Precision** 的值，计算其平均值为最终 **AP** 的值。如上图中的**AP**值为：

$$
AP = \frac{1}{9}(1\times 5 + 0.667\times 2 + 0.625\times 2) = 0.843
$$

上述计算方法使用的采样点较少，会有精度损失；并且在比较较小的**AP**值时显著性较差。在**Pascal VOC 2010**之后采用精度更高的方式：绘制出平滑后的**P-R**曲线后，用积分的方式计算平滑曲线下方的面积作为最终的 **AP** 值。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-036-6482f669.jpg)

如上图中的**AP**值为：

$$
AP = 1\times(0.6-0.2) + 0.667\times(0.8-0.6) + 0.625\times(1-0.8) = 0.658
$$

**COCO**的主指标记作$\operatorname{AP}@[.50:.05:.95]$：分别在$0.50,0.55,\ldots,0.95$这$10$个**IoU**阈值上计算各类别**AP**，再对阈值与类别平均。评测实现使用$101$个召回率采样点，并在默认主指标中限制每张图像最多$100$个检测结果。

同时报告的$\operatorname{AP}_{50}$与$\operatorname{AP}_{75}$分别强调较宽松与较严格的定位，$\operatorname{AP}_S、\operatorname{AP}_M、\operatorname{AP}_L$按目标面积分析小、中、大对象，**AR**则衡量给定最大检测数下的平均召回率。

<a id="method-mean-average-precision-map"></a>
### ⚪ 类别平均准确率 mean Average Precision (mAP)

**类别平均准确率**是指计算所有类别的**AP**值的平均值。


<a id="loss-functions"></a>

# 2. 目标检测中的损失函数

目标检测中的损失函数包括边界框的**分类**损失和**回归**损失。其中分类损失用于区分边界框的类别，即边界框内目标的类别，对于两阶段的检测方法还包含边界框的正负类别；常用的分类损失函数包括**Cross-Entropy loss**, **Focal loss**, **Generalized Focal Loss**, **Varifocal Loss**, **GHM**, **Poly loss**。

而回归损失衡量预测边界框坐标$x_{pred}$和**GT**边界框坐标$x_{gt}$之间的差异，常用的回归损失函数包括**L1 / L2 loss**, **Smooth L1 loss**, **Dynamic SmoothL1 Loss**, **Balanced L1 loss**, **IoU loss**, **GIoU loss**, **DIoU loss**, **CIoU loss**, **EIoU loss**, **SIoU loss**, **MPDIoU loss**。

<a id="section-2-1"></a>
## 2.1 常用的分类损失

<a id="method-cross-entropy-loss"></a>
### ⚪ 交叉熵损失 Cross-Entropy loss

通用的分类损失采用交叉熵损失(**Cross-Entropy loss**)。给定网络输出边界框的预测类别概率分布$p=(p_0,...,p_K)$和标签类别$c$ ($0$表示背景类)，则可以构造多元交叉熵损失：

$$
\begin{aligned}
\mathcal{L}_{cls}(p,c) &= -\log p_c \\
\end{aligned}
$$

对于一些两阶段的目标检测算法（如**Faster RCNN**），需要对**RPN**提取的**proposal**边界框进行二分类（区分是否为包含目标的边界框），此时需要构造二元交叉熵损失：

$$
\begin{aligned}
\mathcal{L}_{cls}(\hat{p},p) &= -p \log \hat{p} - (1-p) \log (1-\hat{p}) \\
\end{aligned}
$$

<a id="method-focal-loss"></a>
### ⚪ **Focal Loss**：密集目标检测的焦点损失
- **paper**：[**Focal Loss for Dense Object Detection**](https://arxiv.org/abs/1708.02002)

目标检测中的边界框分类问题是一种类别不平衡分类，即大部分边界框都是无目标的背景框。

**Focal loss**显式地引入了权重因子$(1-p_t)^{\gamma},\gamma \geq 0$，使得$p_t$（目标类别的预测置信度）越大时权重越小，即对容易分类的样本减少权重。此外为了更好地控制损失函数的形状，额外引入一个权重系数$\alpha$。

$$
\mathcal{L}_{\text{focal}}(p,t) = -\alpha(1-p_t)^\gamma \log p_t
$$

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-044-648d08ef.jpg)

<a id="method-generalized-focal-loss-gfl"></a>
### ⚪ **Generalized Focal Loss（GFL）**：联合质量估计与分布回归
- **paper**：[**Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection**](https://arxiv.org/abs/2006.04388)

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-045-6529fd6e.jpg)

**Quality Focal Loss (QFL)** 将离散标签的 **Focal Loss** 泛化到连续标签上，将预测框与 **GT** 的 **IoU** 软化作为分类分数的标签，使得分类分数关联回归质量。

$$
QFL(p) = -|y-p|^\beta \left( y\log p + (1-y) \log(1-p) \right)
$$

**Distribution Focal Loss (DFL)** 把边界框位置建模为离散分布$S$，以类似交叉熵的形式去优化浮点值标签$y$的左右整数值$y_i$和$y_{i+1}$两个位置的概率。

$$
DFL(S_i, S_{i+1}) = -\left( (y_{i+1}-y)\log S_i + (y-y_i) \log S_{i+1} \right)
$$

**QFL**和**DFL**可以统一地表示为**GFL**:

$$
GFL\left(p_{y_l}, p_{y_r}\right)=-\left|y-\left(y_l p_{y_l}+y_r p_{y_r}\right)\right|^\beta\left(\left(y_r-y\right) \log \left(p_{y_l}\right)+\left(y-y_l\right) \log \left(p_{y_r}\right)\right)
$$

[**GFLV2**](https://arxiv.org/abs/2011.12885) 则进一步用**DFL**分布形状的统计量去指导最终定位质量的估计。直接取学习到分布的**Topk**数值**concat**在一起形成一个维度非常低的输入特征向量，用这个向量再接一个非常小的全连接层，最后再变成一个**Sigmoid**之后的**scalar**乘到原来的分类表征中。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-046-6533834d.jpg)

<a id="method-varifocal-loss"></a>
### ⚪ **Varifocal Loss**：非对称学习**IoU**感知分类分数
- **paper**：[**VarifocalNet: An IoU-aware Dense Object Detector**](https://arxiv.org/abs/2008.13367)

**Varifocal Loss**针对正负样本提出了非对称的加权操作:

$$
VFL(p) = 
\begin{cases}
-y \left( y\log p + (1-y) \log(1-p) \right) & y > 0 \\
-\alpha p^\gamma \log(1-p) & y = 0
\end{cases}
$$

其中 $y$ 是预测 **bboxes** 与 **GT** 的 **IoU**，使用软标签的形式作为分类的标签。 $p\in[0,1]$ 表示分类分数。
- 对于负样本，即当 $y = 0$ 时，使用 $\alpha p^\gamma$ 作为 **focal weight** 使样本聚焦于困难样本上，这与 **Focal Loss** 基本一致。
- 对于正样本，即当 $y > 0$ 时，首先计算标准二值交叉熵部分，正样本的权重设置使用分类的标签 $y$， 即 **IoU** 作为 **focal weight**, 使得聚焦到具有高质量的样本上。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-077-vfl.png)

<a id="method-gradient-harmonized-mechanism-ghm"></a>
### ⚪ **Gradient Harmonized Mechanism（GHM）**：梯度协调机制
- **paper**：[**Gradient Harmonized Single-stage Detector**](https://arxiv.org/abs/1811.05181)

对于一个已经收敛的目标检测模型，依然有部分样本梯度范数接近$1$，这些样本极可能是外点数据即标注有错误的数据，如果训练时候强行拟合，对最终性能反而有影响。

**GHM**对**loss**两端的梯度进行降低权重，具备了易学习样本降低损失权重并且外点数据梯度不会过大的效果。在实现时计算梯度密度函数，并把密度分布的倒数设置为样本的权值。

$$
\begin{gathered}
\hat{L}_{G H M-C}=\frac{1}{N} \sum_{i=1}^N \hat{\beta}_i L_{C E}\left(p_i, p_i^*\right) =\sum_{i=1}^N \frac{L_{C E}\left(p_i, p_i^*\right)}{G D\left(g_i\right)} \\
\end{gathered}
$$

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-078-ghm.png)

<a id="method-poly-loss"></a>
### ⚪ **Poly Loss**：分类损失函数的多项式展开视角
- **paper**：[**PolyLoss: A Polynomial Expansion Perspective of Classification Loss Functions**](https://arxiv.org/abs/2204.12511)

交叉熵损失可以被泰勒展开为一系列多项式函数的线性组合：

$$
\begin{aligned}
\mathcal{L}_{CE}(p,t) &= -\log p_t = \sum_{j=1}^\infty \frac{1}{j} (1-p_t)^j \\
&= (1-p_t)+ \frac{1}{2} (1-p_t)^2 +\frac{1}{3} (1-p_t)^3 + \cdots \\
\end{aligned}
$$

其中低阶部分倾向于得到正确的预测结果，高阶部分倾向于防止预测结果出错（如缓解类别不平衡问题）。**Poly Loss**为前$N$个多项式项引入扰动$\epsilon_1,...,\epsilon_N$，用于对更精确的任务目标进行更精确的调整。

$$
\begin{aligned}
\mathcal{L}_{\text{Poly-N}}(p,t) &= (\epsilon_1+1)(1-p_t)+ \cdots +\left(\epsilon_N+\frac{1}{N}\right) (1-p_t)^N + \sum_{j=N+1}^\infty \frac{1}{j} (1-p_t)^j \\
&= -\log p_t + \sum_{j=1}^N \epsilon_j (1-p_t)^j
\end{aligned}
$$

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-079-polyloss.png)

<a id="section-2-2"></a>
## 2.2 常用的回归损失

<a id="method-l1-l2-loss"></a>
### ⚪ L1 / L2 Loss
通用的回归损失采用**L1 / L2 loss**，计算如下：

$$ L1 = |x| \quad L2 = x^2 $$

这两种损失函数的梯度特性：
- **L1 Loss**的导数为常数，在训练后期，真实值与预测值的差值$x=x_{gt}-x_{pred}$很小时，如果学习率不变，损失函数会在稳定值附近波动，难以收敛到更高精度；
- **L2 Loss**在差值很大时，其导数非常大，故在训练初期不稳定。

<a id="method-smooth-l1-loss"></a>
### ⚪ smooth L1 loss
- **paper**：[**Fast R-CNN**](https://arxiv.org/abs/1504.08083)

针对**L1 / L2 loss**存在的问题，修正后得到**smooth L1 loss**：

$$ \text{smooth-L1}(x) = \begin{cases} |x|-0.5, & |x| ≥ 1 \\ 0.5x^2, &|x| < 1 \end{cases} $$

该损失函数在差值$x$较大时是**L1 Loss**，在其较小时是**L2 Loss**。也可以引入一个方差系数：

$$ \text{smooth-L1}(x, \sigma) = \begin{cases} |x|-0.5/\sigma^2, & |x| ≥ 1/\sigma^2 \\ 0.5\sigma^2x^2, &|x| < 1/\sigma^2 \end{cases} $$


<details markdown="1">
<summary>代码实现</summary>

```python
def smoothL1Loss(pred_loc, gt_loc, sigma):
    sigma_squared = sigma ** 2
    regression_diff = (gt_loc - pred_loc)
    regression_diff = regression_diff.abs().float()
    regression_loss = torch.where(
            regression_diff < (1. / sigma_squared),
            0.5 * sigma_squared * regression_diff ** 2,
            regression_diff - 0.5 / sigma_squared
        )
    return regression_loss.mean()
```

</details>


<a id="method-dynamic-smoothl1-loss"></a>
### ⚪ Dynamic SmoothL1 Loss：高质量目标检测的动态训练
- **paper**：[**Dynamic R-CNN: Towards High Quality Object Detection via Dynamic Training**](https://arxiv.org/abs/2004.06002)

$$ \text{DSL}(x, \beta_{now}) = \begin{cases} |x|-0.5\beta_{now}, & |x| ≥ \beta_{now} \\ 0.5x^2/\beta_{now}, &|x| < \beta_{now} \end{cases} $$

$\beta_{now}$是需要动态确定的。其确定规则是先计算预测值和**GT**的回归误差，然后选择第$K_{\beta-th}$个最小值，然后在达到迭代次数后，采用中位数作为设置值。

随着训练进行，高质量样本越来越多，回归误差会越来越小，并且高质量的预测框其误差会更小。引入动态$\beta_{now}$减少来修正，来增加高质量部分样本的梯度，可以不断突出高质量预测框的回归误差。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-080-dsl.png)

<a id="method-balances-l1-loss"></a>
### ⚪ Balances L1 Loss：目标检测的平衡训练
- **paper**：[**Libra R-CNN: Towards Balanced Learning for Object Detection**](https://arxiv.org/abs/1904.02701)

**Balanced L1 Loss**首先设计梯度的函数，增加梯度绝对值小于$1$的样本（**inlier**）的梯度值，以帮助网络更好地定位，也使得分类和回归过程更加均衡。梯度形式为：

$$
\frac{\partial L_b}{\partial x} = \begin{cases}
\alpha \ln (b|x|+1), & |x| < 1 \\
\gamma, & |x| ≥ 1
\end{cases}
$$

在梯度表达式的基础上，积分得到**Balanced L1 Loss**的表达式：

$$
L_b(x)= \begin{cases}\frac{\alpha}{b}(b|x|+1) \ln (b|x|+1)-\alpha|x| & \text { if }|x|<1 \\ \gamma|x|+C & \text { otherwise }\end{cases}
$$

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-081-balancedl1.png)

上述介绍的损失函数存在共通的缺点：
- 这些损失函数独立地计算每一个坐标分量(如$x$,$y$,$h$,$w$)的差异，然后相加得到最终的损失。这样做忽略了不同坐标分量之间的联系(如$x$,$y$靠近图像边缘时，$h$,$w$会受到限制)；
- 目标检测中，评估边界框定位质量的指标是**交并比 IoU**，与上述损失函数的计算是不匹配的(具有相同损失值的不同坐标组合可能具有不同的**IoU**)。

<a id="method-iou-loss"></a>
### ⚪ IoU Loss：交并比损失
- **paper**：[**UnitBox: An Advanced Object Detection Network**](https://arxiv.org/abs/1608.01471)

为使得边界框的定位与其评估指标**IoU**相匹配，不妨直接把**IoU**设置为损失函数（**IoU loss**）：

$$ \text{IoU loss} = -\log\frac{\text{intersection}(x_{gt},x_{pred})}{\text{union}(x_{gt},x_{pred})} $$

实际计算中也简化为：

$$ \text{IoU loss} = 1-\frac{\text{intersection}(x_{gt},x_{pred})}{\text{union}(x_{gt},x_{pred})} $$

该损失将边界框的不同坐标分量(如$x$,$y$,$h$,$w$)联系起来，具有尺度不变性。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-082-iouloss.png)

<details markdown="1">
<summary>代码实现</summary>

```python
def IoULoss(b1, b2): # [n, 4]  format: xywh
    #   求出预测框左上角右下角
    b1_xy       = b1[..., :2]
    b1_wh       = b1[..., 2:4]
    b1_wh_half  = b1_wh/2.
    b1_mins     = b1_xy - b1_wh_half
    b1_maxes    = b1_xy + b1_wh_half
    
    #   求出真实框左上角右下角
    b2_xy       = b2[..., :2]
    b2_wh       = b2[..., 2:4]
    b2_wh_half  = b2_wh/2.
    b2_mins     = b2_xy - b2_wh_half
    b2_maxes    = b2_xy + b2_wh_half

    #   求真实框和预测框所有的iou
    intersect_mins  = torch.max(b1_mins, b2_mins)
    intersect_maxes = torch.min(b1_maxes, b2_maxes)
    intersect_wh    = torch.max(intersect_maxes - intersect_mins, torch.zeros_like(intersect_maxes))
    intersect_area  = intersect_wh[..., 0] * intersect_wh[..., 1]
    b1_area         = b1_wh[..., 0] * b1_wh[..., 1]
    b2_area         = b2_wh[..., 0] * b2_wh[..., 1]
    union_area      = b1_area + b2_area - intersect_area
    iou             = intersect_area / union_area
    return 1-iou
```

</details>

对**IoU**的两点观察：
- 当预测边界框和实际边界框不相交时，**IoU**为$0$。此时**IoU loss**是不可导的，不能反映两个边界框的远近程度，无法优化；
- 假设预测框和目标框的大小都确定，只要两个框的相交值是确定的，其**IoU**值是相同时，不能反映两个框是如何相交的。如下图所示，通常认为右边的边界框更好，但两者**IoU**值相同：

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-047-60177c84.jpg)

<a id="method-giou-loss"></a>
### ⚪ GIoU Loss：通用交并比损失
- **paper**：[**Generalized Intersection over Union: A Metric and A Loss for Bounding Box Regression**](https://arxiv.org/abs/1902.09630)

**IoU**不能区分一些边界框的相交情况。作者提出了评估指标**GIoU (Generalized IoU)**，不仅关注重叠区域，还关注非重叠区域，能更好的反映两者的重合度。计算如下：

$$ \text{GIoU} = \text{IoU} - \frac{|C-(A∪B)|}{|C|} $$

其中$A$、$B$表示两个边界框区域，$C$表示$A$和$B$的外接矩形。**GIoU**的取值范围是$-1 \sim 1$，当两框重合时取$1$，当两框未相交时取$-1$。

通过**GIoU**可以定义**GIoU loss**：

$$ \text{GIoU loss} = 1-\text{GIoU} $$

<details markdown="1">
<summary>代码实现</summary>

```python
def GIoULoss(b1, b2): # [n, 4]  format: xywh
    #   求出预测框左上角右下角
    b1_xy       = b1[..., :2]
    b1_wh       = b1[..., 2:4]
    b1_wh_half  = b1_wh/2.
    b1_mins     = b1_xy - b1_wh_half
    b1_maxes    = b1_xy + b1_wh_half
    
    #   求出真实框左上角右下角
    b2_xy       = b2[..., :2]
    b2_wh       = b2[..., 2:4]
    b2_wh_half  = b2_wh/2.
    b2_mins     = b2_xy - b2_wh_half
    b2_maxes    = b2_xy + b2_wh_half

    #   求真实框和预测框所有的iou
    intersect_mins  = torch.max(b1_mins, b2_mins)
    intersect_maxes = torch.min(b1_maxes, b2_maxes)
    intersect_wh    = torch.max(intersect_maxes - intersect_mins, torch.zeros_like(intersect_maxes))
    intersect_area  = intersect_wh[..., 0] * intersect_wh[..., 1]
    b1_area         = b1_wh[..., 0] * b1_wh[..., 1]
    b2_area         = b2_wh[..., 0] * b2_wh[..., 1]
    union_area      = b1_area + b2_area - intersect_area
    iou             = intersect_area / union_area

    #   找到真实框和预测框的外接矩形
    enclose_mins    = torch.min(b1_mins, b2_mins)
    enclose_maxes   = torch.max(b1_maxes, b2_maxes)
    enclose_wh      = torch.max(enclose_maxes - enclose_mins, torch.zeros_like(intersect_maxes))
    
    #   计算GIoU
    enclose_area    = enclose_wh[..., 0] * enclose_wh[..., 1]
    giou            = iou - (enclose_area - union_area) / enclose_area
    return 1-giou
```

</details>

对**GIoU**的观察：
- 当一个边界框完全包含另一个边界框时，**GIoU**退化为**IoU**，无法区分两者的相对位置关系。如下图三者的**GIoU**相同，但我们认为右边的结果更好：

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-048-60177d61.jpg)

<a id="method-diou-loss"></a>
### ⚪ DIoU Loss：距离交并比损失
- **paper**：[**Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression**](https://arxiv.org/abs/1911.08287)

作者分析边界框回归的三个重要因素：**中心点距离**、**重叠面积**和**长宽比**。对于给定的**GT**边界框，中心点距离能够对预测框进行粗定位，重叠面积能够进一步筛选预测框，长宽比能够最终确定预测框。

**IoU**只衡量重叠面积，需要进一步考虑预测框和**GT**框的惩罚项，损失函数的通用范式如下：

$$ L = 1-IoU+R(B_{pred},B_{gt}) $$

作者提出了评估指标**DIoU (Distance IoU)**，将惩罚项设置为：

$$ R_{DIoU} = \frac{ρ^2(b_{pred},b_{gt})}{c^2} $$

其中$b_{pred}$,$b_{gt}$表示边界框的中心点，$ρ$是欧式距离，$c$表示最小外接矩形的对角线距离，如下图所示：

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-049-6017d99c.jpg)

**DIoU**是在**IoU**的基础上加上中心点的归一化距离惩罚，能够更好的表达两框之间的距离，计算如下：

$$ \text{DIoU} = \text{IoU} - R_{DIoU} $$

通过**DIoU**可以定义**DIoU loss**：

$$ \text{DIoU loss} = 1-\text{DIoU} $$

<details markdown="1">
<summary>代码实现</summary>

```python
def DIoULoss(b1, b2): # [n, 4]  format: xywh
    #   求出预测框左上角右下角
    b1_xy       = b1[..., :2]
    b1_wh       = b1[..., 2:4]
    b1_wh_half  = b1_wh/2.
    b1_mins     = b1_xy - b1_wh_half
    b1_maxes    = b1_xy + b1_wh_half
    
    #   求出真实框左上角右下角
    b2_xy       = b2[..., :2]
    b2_wh       = b2[..., 2:4]
    b2_wh_half  = b2_wh/2.
    b2_mins     = b2_xy - b2_wh_half
    b2_maxes    = b2_xy + b2_wh_half

    #   求真实框和预测框所有的iou
    intersect_mins  = torch.max(b1_mins, b2_mins)
    intersect_maxes = torch.min(b1_maxes, b2_maxes)
    intersect_wh    = torch.max(intersect_maxes - intersect_mins, torch.zeros_like(intersect_maxes))
    intersect_area  = intersect_wh[..., 0] * intersect_wh[..., 1]
    b1_area         = b1_wh[..., 0] * b1_wh[..., 1]
    b2_area         = b2_wh[..., 0] * b2_wh[..., 1]
    union_area      = b1_area + b2_area - intersect_area
    iou             = intersect_area / union_area

    #   找到真实框和预测框的外接矩形
    enclose_mins    = torch.min(b1_mins, b2_mins)
    enclose_maxes   = torch.max(b1_maxes, b2_maxes)
    enclose_wh      = torch.max(enclose_maxes - enclose_mins, torch.zeros_like(intersect_maxes))
    
    #   计算中心的距离
    center_wh       = b1_xy - b2_xy
    center_distance     = torch.sum(torch.pow(center_wh, 2), axis=-1)
    #   计算对角线距离
    enclose_diagonal    = torch.sum(torch.pow(enclose_wh, 2), axis=-1)
    #   计算DIoU
    diou                = iou - 1.0 * (center_distance) / torch.clamp(enclose_diagonal, min = 1e-6)
    return 1-diou
```

</details>

<a id="method-ciou-loss"></a>
### ⚪ CIoU Loss：完整交并比损失
- **paper**：[**Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression**](https://arxiv.org/abs/1911.08287)

**DIoU**的作者又进一步提出了**CIoU (Complete IoU)**，在惩罚项上增加长宽比影响因子$\alpha v$：

$$ R_{CIoU} = \frac{ρ^2(b_{pred},b_{gt})}{c^2} + \alpha v $$

其中$v$衡量边界框长宽比的一致性，$\alpha$用于平衡$v$的值，计算如下：

$$
\begin{aligned}
v &= \frac{4}{\pi^2} (\arctan\frac{w^{gt}}{h^{gt}}-\arctan\frac{w}{h})^2 \\
\alpha &= \frac{v}{(1-\text{IoU})+v}
\end{aligned}
$$

通过**CIoU**可以定义**CIoU loss**：

$$ \text{CIoU loss} = 1-\text{CIoU} $$

<details markdown="1">
<summary>代码实现</summary>

```python
def CIoULoss(b1, b2): # [n, 4]  format: xywh
    #   求出预测框左上角右下角
    b1_xy       = b1[..., :2]
    b1_wh       = b1[..., 2:4]
    b1_wh_half  = b1_wh/2.
    b1_mins     = b1_xy - b1_wh_half
    b1_maxes    = b1_xy + b1_wh_half
    
    #   求出真实框左上角右下角
    b2_xy       = b2[..., :2]
    b2_wh       = b2[..., 2:4]
    b2_wh_half  = b2_wh/2.
    b2_mins     = b2_xy - b2_wh_half
    b2_maxes    = b2_xy + b2_wh_half

    #   求真实框和预测框所有的iou
    intersect_mins  = torch.max(b1_mins, b2_mins)
    intersect_maxes = torch.min(b1_maxes, b2_maxes)
    intersect_wh    = torch.max(intersect_maxes - intersect_mins, torch.zeros_like(intersect_maxes))
    intersect_area  = intersect_wh[..., 0] * intersect_wh[..., 1]
    b1_area         = b1_wh[..., 0] * b1_wh[..., 1]
    b2_area         = b2_wh[..., 0] * b2_wh[..., 1]
    union_area      = b1_area + b2_area - intersect_area
    iou             = intersect_area / union_area

    #   找到真实框和预测框的外接矩形
    enclose_mins    = torch.min(b1_mins, b2_mins)
    enclose_maxes   = torch.max(b1_maxes, b2_maxes)
    enclose_wh      = torch.max(enclose_maxes - enclose_mins, torch.zeros_like(intersect_maxes))
    
    #   计算中心的距离
    center_wh       = b1_xy - b2_xy
    center_distance     = torch.sum(torch.pow(center_wh, 2), axis=-1)
    #   计算对角线距离
    enclose_diagonal    = torch.sum(torch.pow(enclose_wh, 2), axis=-1)
    diou                = iou - 1.0 * (center_distance) / torch.clamp(enclose_diagonal, min = 1e-6)

    v       = (4 / (math.pi ** 2)) * torch.pow((torch.atan(b1_wh[..., 0] / torch.clamp(b1_wh[..., 1],min = 1e-6)) - torch.atan(b2_wh[..., 0] / torch.clamp(b2_wh[..., 1], min = 1e-6))), 2)
    alpha   = v / torch.clamp((1.0 - iou + v), min = 1e-6)
    ciou     = diou - alpha * v
    return 1-ciou
```

</details>

**CIoU**中长宽比影响因子的性质：
- 衡量长宽比的$v$由$\arctan$组合而成，$w$和$h$在同一项中耦合；
- 推导可得$\frac{\partial v}{\partial w}=-\frac{h}{w}\frac{\partial v}{\partial h}$，即$w$与$h$的优化方向相反。

<a id="method-eiou-loss"></a>
### ⚪ EIoU Loss：高效交并比损失
- **paper**：[**Focal and Efficient IOU Loss for Accurate Bounding Box Regression**](https://arxiv.org/abs/2101.08158)

为简化**CIoU**中长宽比影响因子$\alpha v$的计算，作者提出**EIoU (Efficient IoU)**，用下式代替长宽比的影响因子$\alpha v$：

$$ \frac{ρ^2(w_{pred},w_{gt})}{c_w^2} + \frac{ρ^2(h_{pred},h_{gt})}{c_h^2} $$

**EIoU**的定义如下：

$$ \text{EIoU} = \text{IoU} - \frac{ρ^2(b_{pred},b_{gt})}{c^2}-\frac{ρ^2(w_{pred},w_{gt})}{c_w^2} - \frac{ρ^2(h_{pred},h_{gt})}{c_h^2} $$

通过**EIoU**可以定义**EIoU loss**：

$$ \text{EIoU loss} = 1-\text{EIoU} $$

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-083-eiou.png)

<details markdown="1">
<summary>代码实现</summary>

```python
def EIoULoss(b1, b2): # [n, 4]  format: xywh
    #   求出预测框左上角右下角
    b1_xy       = b1[..., :2]
    b1_wh       = b1[..., 2:4]
    b1_wh_half  = b1_wh/2.
    b1_mins     = b1_xy - b1_wh_half
    b1_maxes    = b1_xy + b1_wh_half
    
    #   求出真实框左上角右下角
    b2_xy       = b2[..., :2]
    b2_wh       = b2[..., 2:4]
    b2_wh_half  = b2_wh/2.
    b2_mins     = b2_xy - b2_wh_half
    b2_maxes    = b2_xy + b2_wh_half

    #   求真实框和预测框所有的iou
    intersect_mins  = torch.max(b1_mins, b2_mins)
    intersect_maxes = torch.min(b1_maxes, b2_maxes)
    intersect_wh    = torch.max(intersect_maxes - intersect_mins, torch.zeros_like(intersect_maxes))
    intersect_area  = intersect_wh[..., 0] * intersect_wh[..., 1]
    b1_area         = b1_wh[..., 0] * b1_wh[..., 1]
    b2_area         = b2_wh[..., 0] * b2_wh[..., 1]
    union_area      = b1_area + b2_area - intersect_area
    iou             = intersect_area / union_area

    #   找到真实框和预测框的外接矩形
    enclose_mins    = torch.min(b1_mins, b2_mins)
    enclose_maxes   = torch.max(b1_maxes, b2_maxes)
    enclose_wh      = torch.max(enclose_maxes - enclose_mins, torch.zeros_like(intersect_maxes))
    
    #   计算EIoU
    eps                   = 1e-6
    enclose_squared_w     = enclose_wh[..., 0] ** 2
    enclose_squared_h     = enclose_wh[..., 1] ** 2
    enclose_squared_diag  = enclose_squared_w + enclose_squared_h
    center_squared_diag   = torch.sum((b1_xy - b2_xy) ** 2, dim=-1)
    width_squared_error   = (b1_wh[..., 0] - b2_wh[..., 0]) ** 2
    height_squared_error  = (b1_wh[..., 1] - b2_wh[..., 1]) ** 2
    eiou = (
        iou
        - center_squared_diag / enclose_squared_diag.clamp(min=eps)
        - width_squared_error / enclose_squared_w.clamp(min=eps)
        - height_squared_error / enclose_squared_h.clamp(min=eps)
    )
    return 1-eiou
```

</details>

<a id="method-siou-loss"></a>
### ⚪ SIoU Loss：角度交并比损失
- **paper**：[**SIoU Loss: More Powerful Learning for Bounding Box Regression**](https://arxiv.org/abs/2205.12740)

传统的边界框回归损失（如**GIoU**、**CIoU**）只聚合预测框与真实框之间的距离、重叠区域和纵横比等标量指标，没有考虑两者不匹配的方向，预测框在训练过程中容易“四处游荡”，收敛速度较慢。**SIoU**在损失中引入回归所需的角度，使预测框先快速漂移到最近的坐标轴附近，随后只需要回归单个坐标（**X**或**Y**），从而减少边界框回归的总自由度。**SIoU**由角度损失$\Lambda$、距离损失$\Delta$、形状损失$\Omega$与**IoU**四部分组成。

**角度损失**定义回归框$B$与目标框$B_{GT}$的夹角小于$\alpha$时向最小$\alpha$收敛、反之向最小$\beta$收敛：

$$
\Lambda = 1-2 \cdot \sin^2 \left( \arcsin(x) - \frac{\pi}{4} \right), \quad x = \frac{c_h}{\sigma} = \sin(\alpha)
$$

其中$\sigma$是两个边界框中心点之间的欧氏距离，$c_h$是两个中心点的纵向偏移：

$$
\sigma = \sqrt{(b_{c_x}^{gt}-b_{c_x})^2 + (b_{c_y}^{gt}-b_{c_y})^2}, \quad c_h = \max(b_{c_y}^{gt},b_{c_y})- \min(b_{c_y}^{gt},b_{c_y})
$$

利用$\arcsin(\sin(\alpha))=\alpha$化简可得$\Lambda=\sin(2\alpha)$：角度损失在$\alpha=0$（两框沿坐标轴对齐）时取最小值$0$，在$\alpha=\frac{\pi}{4}$（对角方向）时取最大值$1$，因此最小化角度损失会使预测框尽量沿着**X**或**Y**轴方向回归。

**距离损失**在角度的基础上进一步衡量中心距离，并把角度损失耦合进来保证距离与角度的平衡：

$$
\begin{aligned}
&\Delta = \sum_{t=x,y} (1-e^{-\gamma \rho_t}), \quad
\gamma = 2-\Lambda \\
&\rho_x = \left( \frac{b_{c_x}^{gt}-b_{c_x}}{c_w} \right)^2, \quad
\rho_y = \left( \frac{b_{c_y}^{gt}-b_{c_y}}{c_h} \right)^2
\end{aligned}
$$

其中$c_w,c_h$是最小外接框的宽与高。距离损失采用指数形式，中心距离按外接框尺度归一化并取平方，使距离的影响大于角度的影响。

**形状损失**分别从宽与高衡量回归框与目标框的形状差异：

$$
\Omega = \sum_{t=w,h} (1-e^{-\omega_t})^{\theta}, \quad
\omega_w = \frac{|w^{gt}-w|}{\max(w^{gt},w)}, \quad
\omega_h = \frac{|h^{gt}-h|}{\max(h^{gt},h)}
$$

其中$\theta$控制损失的衰减速度（实现中取$\theta=4$）。

**总损失**把三部分与**IoU**结合：

$$
L = 1 - \text{SIoU} = 1 - IoU + \frac{\Delta + \Omega}{2}
$$


![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-050-6524ac55.png)

<a id="method-mpdiou-loss"></a>
### ⚪ MPDIoU Loss：最小点距离交并比损失
- **paper**：[**MPDIoU: A Loss for Efficient and Accurate Bounding Box Regression**](https://arxiv.org/abs/2307.07662)

**IoU**系列损失在**IoU**的基础上不断引入中心点距离、纵横比等几何修正项，涉及的超参数与计算步骤越来越多。**MPDIoU (Minimum Point Distance IoU)**回归到最直接的形式：只通过预测框与真实框的左上角点距离$d_1$与右下角点距离$d_2$两个变量刻画两者的偏差。

$$ \text{MPDIoU} = \text{IoU} - \frac{d_1^2}{w^2+h^2}- \frac{d_2^2}{w^2+h^2} $$

其中$d_1$是预测框与真实框左上角点之间的欧氏距离，$d_2$是两者右下角点之间的欧氏距离，$w,h$是输入图像的宽与高，作为归一化因子使损失保持尺度不变。最小化$d_1,d_2$会同时驱动重叠区域增大、中心点对齐与角点形状匹配，因此无需引入纵横比等额外几何项与超参数，计算更简单，收敛也更快。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-051-64c07dab.jpg)

通过**MPDIoU**可以定义**MPDIoU loss**：

$$ \text{MPDIoU loss} = 1-\text{MPDIoU} $$
