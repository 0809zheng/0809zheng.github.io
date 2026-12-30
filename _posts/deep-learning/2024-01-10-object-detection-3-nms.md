---
layout: post
title: '目标检测(object Detection) III：非极大值抑制'
date: 2024-01-10
author: 郑之杰
cover: 'https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-3-nms-cover.png'
tags: 深度学习
---

> Object Detection part III: Non-Maximum Suppression.

**目标检测(Object Detection)**任务是指在图像中检测出可能存在的目标；包括定位和分类两个子任务：其中定位是指确定目标在图像中的具体位置，分类是确定目标的具体类别。给定图像$x$，检测器输出无序集合$$\left\{(p_i,b_i,s_i)\right\}_{i=1}^{N}$$，其中$p_i$是类别分布，$b_i=(x_i,y_i,w_i,h_i)$是边界框，$s_i$表示目标性或检测置信度。

本文是**目标检测**系列的第三篇。全系列分为以下四篇：
- [I. 目标检测器](https://0809zheng.github.io/2024/01/08/object-detection-1-detectors.html)：介绍传统目标检测流程与深度学习目标检测器。
- [II. 评估指标与损失函数](https://0809zheng.github.io/2024/01/09/object-detection-2-metrics-loss.html)：介绍目标检测的评估指标与分类/边界框回归损失。
- **III. 非极大值抑制**：介绍过滤重复检测框的非极大值抑制算法。
- [IV. 标签分配策略](https://0809zheng.github.io/2024/01/11/object-detection-4-assignment.html)：介绍训练时匹配预测框与真实目标的标签分配策略。

稠密检测器通常会为同一目标生成多个重叠的预测框。**非极大值抑制（Non-Maximum Suppression, NMS）**根据置信度与重叠关系对预测框进行过滤，是连接检测头输出与最终检测结果的推理步骤。本文介绍非极大值抑制的基本流程、精度改进与高效实现。

- **[1. 非极大值抑制的基本流程](#nms)**
- **[2. 提高NMS算法的精度](#section-2)**
  - [Soft-NMS：软非极大值抑制](#method-soft-nms)
  - [IoU-Guided NMS：交并比引导的非极大值抑制](#method-iou-guided-nms)
  - [Weighted NMS：加权非极大值抑制](#method-weighted-nms)
  - [Softer-NMS：更软的非极大值抑制](#method-softer-nms)
  - [Adaptive NMS：自适应非极大值抑制](#method-adaptive-nms)
  - [DIoU-NMS：距离交并比非极大值抑制](#method-diou-nms)
- **[3. 提高NMS算法的效率](#section-3)**
  - [CUDA NMS](#method-cuda-nms)
  - [Fast NMS：快速非极大值抑制](#method-fast-nms)
  - [Cluster NMS：簇非极大值抑制](#method-cluster-nms)
    - [Cluster NMS + Soft-NMS：引入得分惩罚机制](#discussion-cluster-nms-soft-nms)
    - [Cluster NMS + DIoU-NMS：引入中心点距离修正](#discussion-cluster-nms-diou-nms)
    - [Cluster NMS + Weighted NMS：引入加权平均法](#discussion-cluster-nms-weighted-nms)
  - [Matrix NMS：矩阵非极大值抑制](#method-matrix-nms)

<a id="nms"></a>

# 1. 非极大值抑制的基本流程

**非极大值抑制 (non-maximum suppression,NMS)**算法是目标检测等任务中常用的后处理方法，能够过滤掉多余的检测边界框。

**NMS**算法的流程如下：
- 输入边界框集合$$\mathcal{B}=\{(B_n,c_n)\}_{n=1,...,N}$$，其中$c_n$是边界框$B_n$的置信度；
- 选中集合$$\mathcal{B}$$中置信度最大的边界框$B_i$，将其从集合$$\mathcal{B}$$移动至输出边界框集合$$\mathcal{O}$$中；
- 遍历集合$$\mathcal{B}$$中的其余所有边界框$B_j$，计算边界框$B_i$和边界框$B_j$的交并比$\text{IoU}(B_i,B_j)$。若$\text{IoU}(B_i,B_j)≥\text{threshold}$，则删除边界框$B_j$；
- 重复上述步骤，直至集合$$\mathcal{B}$$为空集。


```python
# NMS from scratch
def NMS(dets, thresh):
    x1, y1, x2, y2 = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3]
    scores = dets[:, 4]

    areas = (x2-x1+1) * (y2-y1+1)  # +1是把像素数量转换为长宽
    order = scores.argsort()[::-1] # 置信度降序排列

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0., xx2 - xx1 + 1)
        h = np.maximum(0., yy2 - yy1 + 1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter)

        idxs = np.where(iou <= thresh)[0]
        order = order[idxs + 1] # +1是修正order[1:]的偏移
    return keep


# NMS via torchvision
from torchvision.ops import nms
keep = nms(
    boxes,         # Tensor[N, 4], (x1, y1, x2, y2) format
    scores,        # Tensor[N]
    iou_threshold  # float
)                  # 返回按置信度降序排列的候选框索引
boxes = boxes[keep]
```

**NMS**算法的处理精度有限、计算效率较低，主要原因包括：
1. 算法采用顺序处理的模式，运算效率低；
2. 根据阈值删除边界框的机制缺乏灵活性；
3. 阈值通常是人工根据经验选定的；
4. 评价标准是交并比**IoU**，只考虑两框的重叠面积。

<a id="section-2"></a>
# 2. 提高NMS算法的精度

提高**NMS**算法精度的方法包括**Soft-NMS**, **IoU-Guided NMS**, **Weighted NMS**, **Softer-NMS**, **Adaptive NMS**, **DIoU-NMS**。

<a id="method-soft-nms"></a>
### ⚪ Soft-NMS：软非极大值抑制

- **paper**：[**Soft-NMS -- Improving Object Detection With One Line of Code**](https://arxiv.org/abs/1704.04503)

对于**IoU**超过阈值的检测框，标准**NMS**直接将其剔除，这种硬抑制对相互遮挡的独立目标并不友好。**Soft-NMS**改为使用随**IoU**增大而减小的衰减因子降低置信度。线性版本只在超过阈值时衰减：

$$
s_i = \begin{cases}
s_i, & \text{IoU}(M,B_i)<\text{thresh} \\
s_i\left(1-\text{IoU}(M,B_i)\right), & \text{IoU}(M,B_i)\geq\text{thresh}
\end{cases}
$$

高斯版本则通常对所有候选框连续衰减，不再使用分段阈值：

$$
s_i=s_i\exp\left(-\frac{\text{IoU}(M,B_i)^2}{\sigma}\right)
$$

在对所有边界框的迭代终止之后，**Soft-NMS**依据预先设定的得分阈值（如$0.0001$）来保留最终的检测框。

<a id="method-iou-guided-nms"></a>
### ⚪ IoU-Guided NMS：交并比引导的非极大值抑制

- **paper**：[**Acquisition of Localization Confidence for Accurate Object Detection**](https://arxiv.org/abs/1807.11590)

考虑到边界框的定位与得分可能出现不一致的情况，**IoU-Guided NMS**在网络中额外引入了**IoU**预测分支来学习定位的置信度，进而使用定位置信度来引导**NMS**。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-059-iounet.png)

在实现时，**IoU-Guided NMS**使用定位置信度作为**NMS**的筛选依据，每次迭代挑选出具有最大定位置信度的候选框，然后将 **IoU≥NMS** 阈值的冗余框剔除，并把候选框的分类得分更新为所有冗余框及其自身的得分最大值。最终输出的框必定是同时具有最大分类得分与最大定位置信度的框。

**IoU-Guided NMS**有助于提高严格指标下的精度，如**AP75**, **AP90**；但需要额外添加**IoU**预测分支，造成计算开销。

<a id="method-weighted-nms"></a>
### ⚪ Weighted NMS：加权非极大值抑制

- **paper**：[**Inception Single Shot MultiBox Detector for object detection**](https://ieeexplore.ieee.org/document/8026312)

**NMS**每次迭代所选出得分最大的框未必是精确定位的，而冗余框有可能是定位良好的。**Weighted NMS**是对边界框的坐标进行加权平均，加权平均的对象包括每次选出的候选框$M$以及**IoU≥NMS**阈值的冗余框。

$$
M \leftarrow \frac{\sum_i w_i B_i}{\sum_i w_i}, \quad B_i \in \{B\mid \text{IoU}(M,B)\geq \text{thresh}\} ∪ \{M\}
$$

其中加权权重通过对应框的得分与**IoU**乘积计算：$$w_i=s_i\text{IoU}(M,B_i)$$。

**Weighted NMS**通常能够获得更高的**Precision**和**Recall**；但其加权权重通过得分与**IoU**计算，前者存在得分与定位不一致问题，后者只考虑两框重叠部分，位置关系描述不够全面。

<a id="method-softer-nms"></a>
### ⚪ Softer-NMS：更软的非极大值抑制

- **paper**：[**Bounding Box Regression with Uncertainty for Accurate Object Detection**](https://arxiv.org/abs/1809.08545)

**Softer-NMS**也是对边界框的坐标进行加权平均，其加权平均形式为：

$$
M \leftarrow \frac{\sum_i w_i B_i/\sigma_i^2}{\sum_i w_i/\sigma_i^2}, \quad B_i \in \{B\mid \text{IoU}(M,B)\geq \text{thresh}\} ∪ \{M\}
$$

其中权重$w_i$计算只与**IoU**相关：

$$
w_i = e^{-\frac{(1-\text{IoU}(M,B_i) )^2}{\sigma_t}}
$$

而$\sigma_i$是为每个边界框引入的定位不确定度，通过网络学习得到：

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-038-648fc28b.jpg)

**Softer-NMS**可以与标准的**NMS**或**Soft-NMS**结合使用，以稳定提升检测性能。

<a id="method-adaptive-nms"></a>
### ⚪ Adaptive NMS：自适应非极大值抑制

- **paper**：[**Adaptive NMS: Refining Pedestrian Detection in a Crowd**](https://arxiv.org/abs/1904.03629)

**NMS**算法认为与当前候选框**IoU**越大的框越可能是冗余框，然而当目标之间存在严重遮挡时可能存在**IoU**大的独立框。通常期望当目标分布稀疏时，**NMS**可选用小阈值以剔除更多冗余框；而当目标分布密集时，**NMS**选用大阈值以获得更高的召回。**Adaptive NMS**为网络引入了一个密度预测模块，用于学习每一个检测框的密度。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-039-648ff767.jpg)

对于一个**Ground Truth**边界框$B_i$，其密度标签定义为：

$$
d_i = \max_{j\ne i} \text{IoU}(B_i,B_j)
$$

此时预测边界框的标签修改为$(x,y,w,h,s,d)$。密度$d$越大，代表该框所处位置的目标分布越密集，越有可能是遮挡严重的地方；反之密度越小，代表该框所处位置的目标分布越稀疏，不太可能有遮挡。

**Adaptive NMS**将每次迭代的**NMS**阈值更改为：

$$
thresh = \max(min\_thresh, d_M)
$$

**Adaptive NMS**可以灵活地结合到各种**NMS**算法中，对存在目标遮挡的检测任务更加友好；但是需要额外添加密度预测模块，造成计算开销。


<a id="method-diou-nms"></a>
### ⚪ DIoU-NMS：距离交并比非极大值抑制

- **paper**：[**Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression**](https://arxiv.org/abs/1911.08287)

考虑到在**IoU**相同的情况下，一个框的中心点越靠近当前候选框$M$的中心点，则前者更有可能是冗余框。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-048-60177d61.jpg)

因此使用**DIoU**替代**IoU**作为**NMS**的评判准则：

$$
\text{DIoU} = \text{IoU} - \frac{d^2}{c^2}
$$

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-049-6017d99c.jpg)

进一步引入参数$\beta$控制中心点偏移的惩罚幅度：

$$
\text{DIoU} = \text{IoU} - \left(\frac{d^2}{c^2}\right)^\beta
$$

当$\beta \to +\infty$时，**DIoU**退化为**IoU**；当$\beta \to 0$时，几乎所有中心点不重合的框都会被保留。

在保持**NMS**阈值不变的情况下，**DIoU**计算得到的结果会小一些，因此会保留更多的框，从而实现更大的召回率，有助于缓解遮挡案例；然而每次迭代剩余更多的框会增加迭代轮数，进一步降低运算效率。

<a id="section-3"></a>
# 3. 提高NMS算法的效率

**NMS**中的**IoU**计算是顺序处理的。假设图像中一共有$N$个检测框，每一个框都需要和其余所有框计算一次**IoU**，则计算复杂度是$O(\frac{N(N-1)}{2})=O(N^2)$。

提高**NMS**算法效率的方法包括**CUDA NMS**, **Fast NMS**, **Cluster NMS**, **Matrix NMS**。

<a id="method-cuda-nms"></a>
### ⚪ CUDA NMS
**CUDA NMS**是**NMS**的**GPU**版本，旨在将**IoU**的计算并行化，并通过矩阵运算加速。

若将边界框集合$$\mathcal{B}$$按照置信度得分从高到低排序，即$B_1$是得分最高的框，$B_N$是得分最低的框；则可以计算**IoU**矩阵：

$$ X=\text{IoU}(B,B)= \begin{pmatrix} x_{11} & x_{12} & ... & x_{1N} \\ x_{21} & x_{22} & ... & x_{2N} \\ ... & ... & ... & ... \\ x_{N1} & x_{N2} & ... & x_{NN} \\ \end{pmatrix} , \quad x_{ij}=\text{IoU}(B_i,B_j) $$

通过**GPU**的并行加速能力，可以一次性得到**IoU**矩阵的全部计算结果。

许多深度学习框架已将**CUDA NMS**作为基本函数使用，如**Pytorch**在**torchvision 0.3**版本中正式集成了**CUDA NMS**。下面是**CUDA NMS**计算**IoU**矩阵的一种简单实现。

<details markdown="1">
<summary>代码实现</summary>

```python
def box_iou(boxes1, boxes2): # input: [M, 4], [N, 4]

    def box_area(box): # (x1, y1, x2, y2)
        return (box[2] - box[0]) * (box[3] - box[1])

    area1 = box_area(boxes1.t()) # [M,]
    area2 = box_area(boxes2.t()) # [N,]

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # [M,N,2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # [M,N,2]

    inter = (rb - lt).clamp(min=0).prod(2)  # [M, N]
    return inter / (area1[:, None] + area2 - inter) # [M, N]
```

</details>

计算得到**IoU**矩阵后，需要利用它抑制冗余框。可以采用矩阵查询的方法（仍然需要顺序处理，但计算**IoU**本身已经被并行加速）；也可以使用下面提出的一些算法。

<a id="method-fast-nms"></a>
### ⚪ Fast NMS：快速非极大值抑制
- **paper**：[**YOLACT: Real-time Instance Segmentation**](https://arxiv.org/abs/1904.02689)

根据**IoU**矩阵的计算规则可以得出$\text{IoU}(B_i,B_j)=\text{IoU}(B_j,B_i)$，且计算$\text{IoU}(B_i,B_i)$是没有意义的。因此**IoU**矩阵$X$是对称矩阵。

**Fast NMS**算法首先对矩阵$X$使用**pytorch**提供的`triu`函数进行上三角化，得到上三角矩阵：

$$ X=\text{IoU}(B,B)= \begin{pmatrix} 0 & x_{12} & ... & x_{1N} \\ 0 & 0 & ... & x_{2N} \\ ... & ... & ... & ... \\ 0 & 0 & ... & 0 \\ \end{pmatrix} $$

若按照**NMS**的规则，应该按行依次遍历矩阵$X$，如果某行$i$中元素$x_{ij}=\text{IoU}(B_i,B_j),j＞i$超过阈值，则应剔除边界框$B_j$，且不再考虑$j$所对应的行与列。

**Fast NMS**则对上述规则进行了化简，其思路是只要边界框$B_j$与任意边界框$B_i$重合度较大(超过阈值)，则认为其是冗余框，将其剔除。对矩阵$X$执行按列取最大值的操作，得到一维向量$b=[b_1,b_2,...,b_N]$，$b_n$代表矩阵$X$的第$n$列中元素的最大值（即边界框$B_j$与其余边界框的最大**IoU**）。然后进行阈值二值化：$b$中元素小于阈值对应保留的边界框，$b$中元素大于阈值对应冗余框。

**Fast NMS**容易删除更多边界框，因为假如边界框$B_j$与边界框$B_i$重合度较大，但边界框$B_i$已经被剔除，则边界框$B_j$还是有可能会被保留的。一个简单的例子如下，注意到边界框$B_4$被错误地剔除了。

$$
\begin{aligned}
X&= \begin{pmatrix} 0 & 0.6 & 0.1 & 0.3 & 0.8 \\   & 0 & 0.2 & 0.72 & 0.1 \\   &   & 0 & 0.45 & 0.12 \\   &   &   & 0 & 0.28 \\   &   &   &   & 0 \\ \end{pmatrix} \\
& \downarrow (\text{按列取最大值}) \\
b &= [0, 0.6,0.2,0.72,0.8] \\
& \downarrow (\text{选定阈值为0.5}) \\
b &= [1,0,1,0,0] \\
&(\text{保留边界框1和边界框3})
\end{aligned}
$$

使用**pytorch**实现**Fast NMS**算法如下：

<details markdown="1">
<summary>代码实现</summary>

```python
def fast_nms(boxes, scores, NMS_threshold:float=0.5):
    scores, idx = scores.sort(0, descending=True)
    boxes = boxes[idx]   # 对框按得分降序排列
    iou = box_iou(boxes, boxes)  # IoU矩阵
    iou.triu_(diagonal=1)  # 上三角化
    keep = iou.max(dim=0)[0] < NMS_threshold  # 列最大值向量，二值化
    return boxes[keep], scores[keep]
```

</details>

**Fast NMS**算法比**NMS**算法运算速度更快，整个抑制过程只涉及矩阵运算，可以完全并行地完成。但由于其会抑制更多边界框，会导致性能略微下降。

<a id="method-cluster-nms"></a>
### ⚪ Cluster NMS：簇非极大值抑制
- **paper**：[**Enhancing Geometric Factors in Model Learning and Inference for Object Detection and Instance Segmentation**](https://arxiv.org/abs/2005.03572)

**Cluster NMS**算法旨在弥补**Fast NMS**算法性能下降的问题，同时保持较快的运算速度。

定义边界框的**cluster**，若边界框$B_i$属于该**cluster**，则边界框$B_i$与集合内任意边界框$B_j$的交并比$\text{IoU}(B_i,B_j)$均超过阈值，且边界框$B_i$与不属于该集合的任意边界框$B_k$的交并比$\text{IoU}(B_i,B_k)$均低于阈值。通过定义**cluster**将边界框分成不同的簇，如下图可以把边界框分成三组**cluster**：

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-042-609b797b.jpg)

**Cluster NMS**算法本质上是**Fast NMS**算法的迭代式。算法前半部分与**Fast NMS**算法相同，都是按降序排列边界框、计算**IoU**矩阵、矩阵上三角化、按列取最大值、阈值二值化得到一维向量$b$。

不同于**Fast NMS**算法直接根据向量$b$输出结果，**Cluster NMS**算法将向量$b$按列复制后将其右乘到**IoU**矩阵中。然后再对新的矩阵按列取最大值、阈值二值化，得到新的向量$b$，再将其扩展后右乘**IoU**矩阵，直至相邻迭代中向量$b$不再变化。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-043-609b7a55.jpg)

矩阵右乘相当于进行**行变换**。向量$b$扩展后右乘到**IoU**矩阵，若$b$的第$n$项为$0$，代表对应的边界框$B_n$是冗余框，则不应考虑该框对其他框产生的影响，因此将**IoU**矩阵的第$n$行置零；反之若$b$的第$n$项为$1$，代表对应的边界框$B_n$不是冗余框，因此保留**IoU**矩阵的第$n$行。由数学归纳法可证，**Cluster NMS**算法的收敛结果与**NMS**算法相同。

使用**pytorch**实现**Cluster NMS**算法如下：

<details markdown="1">
<summary>代码实现</summary>

```python
def cluster_nms(boxes, scores, NMS_threshold:float=0.5, epochs:int=200):
    scores, idx = scores.sort(0, descending=True)
    boxes = boxes[idx].view_as(boxes)   # 对框按得分降序排列
    iou = box_iou(boxes, boxes).triu_(diagonal=1)  # IoU矩阵，上三角化
    C = iou
    for i in range(epochs):    
        A = C
        maxA = A.max(dim=0)[0]   # 列最大值向量
        E = (maxA < NMS_threshold).float() # 二值化
        E = E.unsqueeze(1).expand_as(A)   # 对角矩阵E的替代
        C = iou.mul(E)     # 按元素相乘
        if A.equal(C)==True:     # 终止条件
            break
    keep = maxA < NMS_threshold
    return boxes[keep], scores[keep]
```

</details>

**NMS**算法顺序处理每一个边界框，会在所有**cluster**上迭代，在计算时重复计算了不同**cluster**之间的边界框。**Cluster NMS**算法通过行变换使得迭代进行在拥有框数量最多的**cluster**上，其迭代次数不超过图像中最大**cluster**所拥有的**边界框个数**。因此**Cluster NMS**算法适合图像中有很多**cluster**的场合。

实践中又提出了一些**Cluster NMS**的变体：

<a id="discussion-cluster-nms-soft-nms"></a>
### ⭐ Cluster NMS + Soft-NMS：引入得分惩罚机制
**得分惩罚机制(score penalty mechanism, SPM)**是指每次迭代后根据计算得到的**IoU**矩阵对边界框的置信度得分进行惩罚，即与该边界框重合度高的框越多，该边界框的置信度越低：

$$ s_j = s_j \cdot \prod_{i}^{} e^{-\frac{c_{ij}^2}{\sigma}} $$

<details markdown="1">
<summary>代码实现</summary>

```python
def SPM_cluster_nms(boxes, scores, NMS_threshold:float=0.5, epochs:int=200):
    scores, idx = scores.sort(0, descending=True)
    boxes = boxes[idx].view_as(boxes)   # 对框按得分降序排列
    iou = box_iou(boxes, boxes).triu_(diagonal=1)  # IoU矩阵，上三角化
    C = iou
    for i in range(epochs):    
        A = C
        maxA = A.max(dim=0)[0]   # 列最大值向量
        E = (maxA < NMS_threshold).float() # 二值化
        E = E.unsqueeze(1).expand_as(A)   # 对角矩阵E的替代
        C = iou.mul(E)     # 按元素相乘
        if A.equal(C)==True:     # 终止条件
            break
    scores = torch.prod(torch.exp(-C**2/0.2),0)*scores  #惩罚得分
    keep = scores > 0.1    #得分阈值筛选
    return boxes[keep], scores[keep]
```

</details>

<a id="discussion-cluster-nms-diou-nms"></a>
### ⭐ Cluster NMS + DIoU-NMS：引入中心点距离修正
将**IoU**替换成**DIoU**，即在**IoU**的基础上加上中心点的归一化距离，能够更好的表达两框的距离；并对得分惩罚机制进行修改：

$$ s_j = s_j \cdot \prod_{i}^{} \mathop{\min} \{ e^{-\frac{c_{ij}^2}{\sigma}} + (1-\text{DIoU})^{\beta}, 1 \} $$

上式中$\beta$用于控制中心点距离惩罚的程度，$\min$避免惩罚因子超过$1$。

<a id="discussion-cluster-nms-weighted-nms"></a>
### ⭐ Cluster NMS + Weighted NMS：引入加权平均法
在计算**IoU**矩阵时考虑边界框置信度得分的影响，即每次迭代时将**IoU**矩阵与边界框的置信度得分向量按列相乘。

<details markdown="1">
<summary>代码实现</summary>

```python
def Weighted_cluster_nms(boxes, scores, NMS_threshold:float=0.5, epochs:int=200):
    scores, idx = scores.sort(0, descending=True)
    boxes = boxes[idx].view_as(boxes)   # 对框按得分降序排列
    iou = box_iou(boxes, boxes).triu_(diagonal=1)  # IoU矩阵，上三角化
    C = iou
    for i in range(epochs):    
        A = C
        maxA = A.max(dim=0)[0]   # 列最大值向量
        E = (maxA < NMS_threshold).float() # 二值化
        E = E.unsqueeze(1).expand_as(A)   # 对角矩阵E的替代
        C = iou.mul(E)     # 按元素相乘
        if A.equal(C)==True:     # 终止条件
            break
    keep = maxA < NMS_threshold  # 列最大值向量，二值化
    weights = C*(C>NMS_threshold).float() + torch.eye(C.shape[0])
    weights = weights * scores.reshape((1,-1))
    xx1 = boxes[:,0].unsqueeze(0)
    yy1 = boxes[:,1].unsqueeze(0)
    xx2 = boxes[:,2].unsqueeze(0)
    yy2 = boxes[:,3].unsqueeze(0)

    weightsum = weights.sum(dim=1)         # 坐标加权平均
    xx1 = (xx1*weights).sum(dim=1)/(weightsum)
    yy1 = (yy1*weights).sum(dim=1)/(weightsum)
    xx2 = (xx2*weights).sum(dim=1)/(weightsum)
    yy2 = (yy2*weights).sum(dim=1)/(weightsum)
    boxes = torch.stack([xx1, yy1, xx2, yy2], 1)
    return boxes[keep], scores[keep]
```

</details>

<a id="method-matrix-nms"></a>
### ⚪ Matrix NMS：矩阵非极大值抑制
- **paper**：[**SOLOv2: Dynamic and Fast Instance Segmentation**](https://arxiv.org/abs/2003.10152)

**Matrix NMS**算法是对**Soft-NMS**算法的并行实现。在**Soft-NMS**算法中，对于每个边界框$B_j$，如果存在与其**IoU**超过阈值的边界框$B_i$，则说明$B_j$可能是潜在的冗余框，对其置信度得分$s_j$施加一定的惩罚：

$$
s_j \leftarrow s_j f\left(\text{IoU}(B_i,B_j)\right)
$$

**Soft-NMS**算法在计算惩罚系数时是串行实现的。为了并行地计算惩罚系数，**Matrix NMS**考虑以下两点：
- 计算每个满足$s_i>s_j$的边界框$B_i$对边界框$B_j$的惩罚；
- 计算边界框$B_i$被其余边界框抑制的概率。

**Matrix NMS**对边界框$B_j$的惩罚系数计算为：

$$
w_j = \mathop{\min}_{\forall s_i > s_j} \frac{f\left(\text{IoU}(B_i,B_j)\right)}{\mathop{\min}_{\forall s_k > s_i}f\left(\text{IoU}(B_i,B_k)\right)}
$$

其中惩罚函数的设置与**Soft-NMS**相同，可以设置为线性惩罚或高斯惩罚：

$$
f\left( \text{IoU}(M,B_i) \right) = 1-\text{IoU}(M,B_i)  \quad \text{or} \quad e^{-\frac{\text{IoU}(M,B_i) ^2}{\sigma}}
$$

<details markdown="1">
<summary>代码实现</summary>

```python
def matrix_nms(boxes, scores, method='gauss', sigma=0.5):
    iou = box_iou(boxes, boxes).triu_(diagonal=1)  # IoU矩阵，上三角化
    iou_cmax = iou.max(dim=0)[0] # 计算Bj的最大IoU
    iou_cmax = iou_cmax.expand(iou.shape[0], iou.shape[0]).T
    if method == 'gauss':
        decay = torch.exp(-(iou**2-iou_cmax**2)/sigma)
    else:
        decay = (1 - iou) / (1 - iou_cmax)
    decay = decay.min(dim=0)[0]
    return scores * decay
```

</details>

