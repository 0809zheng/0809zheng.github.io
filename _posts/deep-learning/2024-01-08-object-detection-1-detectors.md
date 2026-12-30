---
layout: post
title: '目标检测(object Detection) I：目标检测器'
date: 2024-01-08
author: 郑之杰
cover: 'https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-000-cover.png'
tags: 深度学习
---

> Object Detection part I: Object Detectors.

**目标检测(Object Detection)**任务是指在图像中检测出可能存在的目标；包括定位和分类两个子任务：其中定位是指确定目标在图像中的具体位置，分类是确定目标的具体类别。给定图像$x$，检测器输出无序集合$\left\{(p_i,b_i,s_i)\right\}_{i=1}^{N}$，其中$p_i$是类别分布，$b_i=(x_i,y_i,w_i,h_i)$是边界框，$s_i$表示目标性或检测置信度。

本文是**目标检测**系列的第一篇。全系列分为以下四篇：
- **I. 目标检测器**：介绍传统目标检测流程与深度学习目标检测器。
- [II. 评估指标与损失函数](https://0809zheng.github.io/2024/01/09/object-detection-2-metrics-loss.html)：介绍目标检测的评估指标与分类/边界框回归损失。
- [III. 非极大值抑制](https://0809zheng.github.io/2024/01/10/object-detection-3-nms.html)：介绍过滤重复检测框的非极大值抑制算法。
- [IV. 标签分配策略](https://0809zheng.github.io/2024/01/11/object-detection-4-assignment.html)：介绍训练时匹配预测框与真实目标的标签分配策略。

本篇主要梳理各类检测模型的网络结构和工作机制。首先回顾早期的传统检测流程；然后按发展脉络系统介绍深度学习时代的代表性目标检测器。

- **[1. 传统的目标检测算法](#traditional-detection)**
  - **[1.1 生成候选区域](#section-1-1)**
    - [滑动窗口 Sliding Window](#method-sliding-window)
    - [Felzenszwalb算法](#method-felzenszwalb)
    - [选择搜索算法 Selective Search](#method-selective-search)
  - **[1.2 设计特征描述子](#section-1-2)**
    - [图像梯度向量 Image Gradient Vector](#method-image-gradient-vector)
    - [方向梯度直方图 Histogram of Oriented Gradients](#method-histogram-of-oriented-gradients)
    - [尺度不变特征变换 Scale Invariant Feature Transform](#method-scale-invariant-feature-transform)
    - [Deformable Parts Model (DPM)](#method-deformable-parts-model-dpm)
- **[2. 基于深度学习的目标检测器](#deep-models)**
  - **[2.1 两阶段目标检测器](#section-2-1)**
    - [R-CNN：结合候选区域与卷积特征的深度检测范式](#method-r-cnn)
    - [Fast R-CNN：全图卷积特征共享与 RoI Pooling 的多任务端到端训练](#method-fast-r-cnn)
    - [Faster R-CNN：基于区域提议网络的全流程可学习检测](#method-faster-r-cnn)
    - [SPP-Net：空间金字塔池化解耦输入尺寸约束](#method-spp-net)
    - [R-FCN：位置敏感得分图实现全卷积区域检测](#method-r-fcn)
    - [FPN：目标检测的多尺度特征金字塔网络](#method-fpn)
    - [Cascade R-CNN：逐步提升 IoU 阈值的多级级联高精度回归](#method-cascade-r-cnn)
    - [IoU-Net：显式定位置信度预测与 PrRoI Pooling](#method-iou-net)
    - [Libra R-CNN：针对样本采样、特征融合与回归梯度的三维优化](#method-libra-r-cnn)
    - [TridentNet：多分支参数共享与尺度感知的感受野网络](#method-tridentnet)
    - [Sparse R-CNN：用固定数量的可学习候选框稀疏检测](#method-sparse-r-cnn)
  - **[2.2 单阶段的目标检测器](#section-2-2)**
    - [OverFeat：多尺度全卷积密集滑窗与分类回归联合学习](#method-overfeat)
    - [YOLO：将检测转化为整图网格划分的单次前向空间回归](#method-yolo)
    - [YOLOv2 / YOLO9000：聚类先验锚框与 WordTree 跨数据集联合训练](#method-yolov2-yolo9000)
    - [YOLOv3：残差骨干、多尺度预测与独立逻辑分类](#method-yolov3)
    - [SSD：利用分层卷积特征图的密集多尺度默认框检测](#method-ssd)
    - [RetinaNet：用 Focal Loss 训练稠密单阶段检测器](#method-retinanet)
    - [RefineDet：“由粗到细”级联回归的单阶段检测](#method-refinedet)
    - [Guided Anchoring：基于联合概率预测的锚框位置与形状生成](#method-guided-anchoring)
    - [ASFF：逐位置学习跨尺度特征对齐与融合权重](#method-asff)
    - [EfficientDet：双向加权特征金字塔与骨干-颈部复合缩放](#method-efficientdet)
    - [YOLOv4：系统组合实时目标检测的设计技巧](#method-yolov4)
    - [PP-YOLO：面向工程部署的检测优化技巧协同设计](#method-pp-yolo)
    - [Poly-YOLO：高分辨率单头预测与极坐标多边形实例分割](#method-poly-yolo)
    - [RTMDet：面向实时检测的模块与训练配方协同设计](#method-rtmdet)
  - **[2.3 Anchor-Free的目标检测器](#section-2-3)**
    - **[2.3.1 基于位置回归的检测器](#section-2-3-1)**
      - [FSAF：基于在线特征选择的单阶段无锚分支模块](#method-fsaf)
      - [FCOS：逐像素四边距离回归的全卷积无锚检测器](#method-fcos)
      - [ATSS：自适应正负样本选择与检测范式统一](#method-atss)
      - [YOLOX：任务解耦头、无锚框化与 SimOTA 动态匹配](#method-yolox)
      - [TOOD：任务对齐单阶段目标检测与协同学习机制](#method-tood)
    - **[2.3.2 基于关键点的检测器](#section-2-3-2)**
      - [CornerNet：角点配对检测与角点池化机制](#method-cornernet)
      - [CenterNet：目标即中心点与无 NMS 极简关键点检测](#method-centernet)
      - [ExtremeNet：极值点检测与几何中心点匹配的自底向上目标检测](#method-extremenet)
      - [RepPoints：自适应可学习点集表征与纯无锚框精细检测](#method-reppoints)
  - **[2.4 基于Transformer的目标检测器](#section-2-4)**
    - [DETR：基于 Transformer 与二分图匹配的端到端直接集合预测](#method-detr)
    - [Deformable DETR：端到端目标检测的可变形Transformer](#method-deformable-detr)
    - [Conditional DETR：条件空间查询与内容-位置解耦交叉注意力](#method-conditional-detr)
    - [DAB-DETR：动态先验锚框作为查询与尺度调制交叉注意力](#method-dab-detr)
    - [DN-DETR：查询去噪辅助训练与二分图匹配稳定性优化](#method-dn-detr)
    - [DINO：对比去噪训练、混合查询选择与双重向前看机制](#method-dino)
    - [H-DETR：混合匹配机制与一对多辅助训练加速](#method-h-detr)
    - [Co-DETR：协同混合分配训练与定制化正样本查询生成](#method-co-detr)
    - [RT-DETR：高效混合编码器与最小不确定性查询选择](#method-rt-detr)
  - **[2.5 其他目标检测器](#section-2-5)**
    - [Hierarchical Object Detection：基于深度强化学习的分层缩放主动目标检测](#method-hierarchical-rl-det)
    - [Pix2Seq：基于语言建模范式与离散词元自回归生成的目标检测](#method-pix2seq)
    - [DiffusionDet：从随机噪声框到目标框的去噪扩散概率检测范式](#method-diffusiondet)

<a id="traditional-detection"></a>

# 1. 传统的目标检测算法

传统的目标检测算法主要有三个步骤，
1. 在图像中生成候选区域(**proposal region**);
2. 对每个候选区域提取特征向量，这一步通常是用人工精心设计的特征描述子(**feature descriptor**)提取图像的特征;
3. 对每个候选区域提取的特征进行分类，确定对应的类别。


<a id="section-1-1"></a>
## 1.1 生成候选区域

常用的候选区域生成方法包括滑动窗口、**Felzenszwalb**算法、选择搜索算法。

<a id="method-sliding-window"></a>
### ⚪ **Sliding Window**：滑动窗口

候选区域通常是由**滑动窗口**实现的；结合不同尺度的图像以及不同尺度的窗口可生成大量的候选区域。

<a id="method-felzenszwalb"></a>
### ⚪ Felzenszwalb算法

- **paper**：[**Efficient graph-based image segmentation**](http://cvcl.mit.edu/SUNSeminar/Felzenszwalb_IJCV04.pdf)

**Felzenszwalb**算法通过基于图的方法把图像分割成一些相似的区域。使用无向图$G=(V,E)$表示输入图像，其中的一个节点$v_i \in V$代表一个像素，一条边$e_{ij} = (v_i,v_j) \in E$连接两个节点$i,j$，每条边$e_{ij}$有一个权重$w_{ij}$衡量两个节点$i,j$的不相似程度（可以通过颜色、位置、强度值来衡量）。则一个分割结果$S$是把节点$V$分配到多个内部相互连接的子集$$\{C\}$$中。相似的像素应该属于同一个子集，不相似的像素被分配到不同的子集。

构造一个图像的图的方法有两种：
- **网格图 (Grid Graph)**：每个像素只和其邻域内的像素连接（比如周围的$8$个像素），边的连接权重是像素的强度值之差的绝对值。
- **最近邻图 (Nearest Neighbor Graph)**：把每个像素表示为位置+颜色特征空间中的一个点$(x,y,r,g,b)$，两个像素之间的边权重是像素特征向量的欧氏距离。

首先定义以下几个概念：
- **内部差异 (Internal difference)**：$Int(C)=\max_{e \in MST(C,E)} w(e)$。其中**MST**表示最小生成树。移除所有权重大于$Int(C)$的边后，构成该最小生成树的边仍然保留，因此集合$C$保持连接。
- 两个集合之间的**差异 (difference)**：$Diff(C_1,C_2)=\min_{v_i\in C_1,v_j \in C_2,(v_i,v_j) \in E} w(v_i,v_j)$。若两个集合之间没有边连接，则定义$Diff(C_1,C_2)=\infty$。
- **最小内部差异 (Minimum internal difference)**：$MInt(C_1,C_2)=\min(Int(C_1)+k/\|C_1\|,Int(C_2)+k/\|C_2\|)$。阈值$k$越大则倾向于选择较大的子集。

给定两个区域$C_1,C_2$，则当下列判据成立时才把这两个区域视为两个独立的子集；否则分割过于细致，应该把两个区域合并。

$$
D(C_1,C_2) =
\begin{cases}
True & Diff(C_1,C_2) > MInt(C_1,C_2) \\
False & Diff(C_1,C_2) \leq MInt(C_1,C_2)
\end{cases}
$$

**Felzenszwalb**算法采用自底向上的处理流程。给定具有$\|V\|=n$个节点和$\|E\|=m$条边的无向图$G=(V,E)$：
- 把边按照权重升序排列$e_1,e_2,...,e_m$；
- 初始化时把每个像素看作一个单独的区域，则一共有$n$个区域；
- 重复以下操作$k=1,...,m$： 
1. 第$k-1$步的分割结果为$S^{k-1}$；
2. 选取排序后的第$k$条边$e_k=(v_i,v_j)$；
3. 如果$v_i,v_j$在分割$S^{k-1}$中属于同一个区域，则直接令$S^k=S^{k-1}$；
4. 如果$v_i,v_j$在分割$S^{k-1}$中属于不同的区域$C_i^{k-1},C_j^{k-1}$，若$w(v_i,v_j) \leq MInt(C_i^{k-1},C_j^{k-1})$则将两个区域合并；否则不做处理。

<details markdown="1">
<summary>代码实现</summary>

```python
from skimage import io, segmentation

img = io.imread("image.jpg", as_gray=True)
segment_mask = segmentation.felzenszwalb(img, scale=100)
```

</details>

<a id="method-selective-search"></a>
### ⚪ **Selective Search**：选择搜索算法

选择搜索算法是一种常用的提取潜在目标的区域提议算法。该算法建立在图像分割结果上（如**Felzenszwalb**算法的输出），并使用基于区域的特征执行自底向上的层次化合并。选择搜索算法的工作流程如下：
- 初始化阶段，使用**Felzenszwalb**算法生成图像的分割区域集合；
- 使用贪心算法迭代地执行区域合并：
1. 首先计算所有相邻区域之间的相似度；
2. 两个最相似的区域被合并为一组，然后计算新的区域和其邻域区域之间的相似度。
- 重复执行相似区域之间的合并，直至整个图像变成单个区域。
- 上述过程中产生的所有区域都被视为可能存在目标的区域。

在评估两个区域之间的相似性时，采用四种互补的相似性度量：
- 颜色
- 纹理：通过**SIFT**算子提取特征
- 尺寸：鼓励较小的区域尽早合并
- 形状：理想情况下，一个区域可以填补另一个区域的空白

通过调整**Felzenszwalb**算法的阈值$k$、改变颜色空间、选择不同的相似性度量组合，可以制定一套多样化的选择搜索策略。能够产生具有最高质量的提议区域的选择搜索策略为：不同初始分割结果的混合+多种颜色空间的混合+所有相似性度量的组合。算法也需要在质量（模型复杂性）和速度之间取得平衡。

<a id="section-1-2"></a>
## 1.2 设计特征描述子

常用的特征描述子包括图像梯度向量、方向梯度直方图**HOG**、尺度不变特征变换**SIFT**、可变形部位模型**DPM**。

<a id="method-image-gradient-vector"></a>
### ⚪ **Image Gradient Vector**：图像梯度向量

**图像梯度向量**定义为每个像素沿着$x$轴和$y$轴的像素颜色变化度量。若$f(x,y)$表示像素位置$(x,y)$处的颜色，则像素$(x,y)$的梯度向量定义为：

$$
\nabla f(x,y) = \begin{bmatrix} g_x \\ g_y \end{bmatrix}= \begin{bmatrix} \frac{\partial f}{\partial x} \\ \frac{\partial f}{\partial y} \end{bmatrix}= \begin{bmatrix} f(x+1,y)-f(x-1,y) \\ f(x,y+1)-f(x,y-1) \end{bmatrix}
$$

梯度向量的幅值(**magnitude**) $g$定义为向量的**L2**范数；梯度向量的方向(**direction**) $\theta$定义为两个偏导数方向之间的夹角。

$$
g = \sqrt{g_x^2+g_y^2}, \quad \theta = \arctan(\frac{g_y}{g_x})
$$

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-001-6480463d.jpg)

如上图中像素$(x,y)$的梯度向量为：

$$
\nabla f = \begin{bmatrix} f(x+1,y)-f(x-1,y) \\ f(x,y+1)-f(x,y-1) \end{bmatrix} = \begin{bmatrix} 55-105 \\ 90-40 \end{bmatrix} = \begin{bmatrix} -50 \\ 50 \end{bmatrix}
$$


<a id="method-histogram-of-oriented-gradients"></a>
### ⚪ 方向梯度直方图 Histogram of Oriented Gradients

- **paper**：[**Histograms of oriented gradients for human detection**](https://inria.hal.science/file/index/docid/548512/filename/hog_cvpr2005.pdf)


**方向梯度直方图 (HOG)** 的构造过程如下：
1. 预处理图像，包括尺寸调整和像素值归一化；
2. 计算每个像素的梯度向量，并进一步计算其幅值和方向；
3. 把图像划分成一系列$8\times 8$的图像块。对于每个图像块，把其中$64$个像素梯度向量的幅值累加到直方图的$9$个桶中，直方图根据梯度向量的方向绝对值($0-180°$)经验性地划分成$9$个均匀的桶；
4. 如果一个像素的梯度方向位于两个桶之间，则按距离进行线性插值；比如幅值为$8$、方向为$15°$时，向$0°$桶分配$2$、向$20°$桶分配$6$，这种分配方式对较小的图像形变更鲁棒；
5. 在图像上滑动$2\times 2$个图像块（对应$16\times 16$像素）。每个滑动窗口中的$4$个直方图被连接后进行归一化。最终的**HOG**特征向量是所有滑动窗口向量的级联。
6. **HOG**特征向量可以被输入到分类器中，用于学习目标识别任务。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-002-648056fe.jpg)


<a id="method-scale-invariant-feature-transform"></a>
### ⚪ 尺度不变特征变换 Scale Invariant Feature Transform

- **paper**：[**Object Recognition from Local Scale-Invariant Features**](https://www.cs.ubc.ca/~lowe/papers/iccv99.pdf)

**尺度不变特征变换 (SIFT)**是一种非常稳定的局部特征，具有旋转不变性、尺度不变性、亮度变化保持不变性。**SIFT**特征的构造过程如下：
1. **DoG尺度空间的极值检测**：为了使算子具有**尺度不变性**，先构造高斯差分尺度空间 **(Difference of Gaussian, DoG)**：通过不同$\sigma$值的高斯滤波和降采样构造图像的高斯尺度空间，再通过每组高斯空间中的相邻图像相减得到**DoG**图像。对于**DoG**中的每个像素点，将其与所在图像$3×3$邻域$8$个像素点以及同一尺度空间中上下两层图像$3×3$邻域$18$个像素点进行比较。当其值大于（或者小于）所有比较点时，该点为候选极值点；![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-003-648061cd.jpg)
2. **删除不稳定的极值点**：对**DoG**尺度空间函数进行二次泰勒展开求极值点，去掉局部曲率非常不对称的点。剔除的点主要有两种：低对比度的特征点和不稳定的边缘响应点；
3. **确定特征点的主方向**：统计特征点邻域内梯度方向的直方图，经典实现将$360°$划分为$36$个桶；主峰对应特征点的主方向，达到主峰一定比例的次峰也可生成额外关键点。![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-004-648064cf.jpg)
4. **生成特征点的描述子**：为了使算子具有**旋转不变性**，首先将坐标轴旋转为特征点的方向。以特征点为中心划分$4×4$的图像块，每个图像块包括$4×4$像素。对每个图像块构造**HOG**直方图（长度为$8$的向量），一个特征点可以产生$128$维的**SIFT**特征向量。为了使算子具有**亮度变化保持不变性**，对**SIFT**特征向量进行归一化处理。![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-005-64806711.jpg)


<a id="method-deformable-parts-model-dpm"></a>
### ⚪ Deformable Parts Model (DPM)

- **paper**：[**Cascade object detection with deformable part models**](https://ieeexplore.ieee.org/document/5539906/)

可变形部位模型(**DPM**)使用可变形部位的混合图模型（马尔可夫随机场）来识别目标。**DPM**主要由三个部分组成：
- 一个**根滤波器(root filter)**近似定义覆盖整个目标的检测窗口，并指定区域特征向量的权重；
- 多个**部位滤波器(part filter)**覆盖目标的较小部位，其学习分辨率设置为根滤波器的两倍。
- 一个**空间模型(spatial model)**对部位滤波器相对于根滤波器的位置进行评分。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-006-648660ba.jpg)

检测目标的质量是通过滤波器的得分减去变形成本来衡量的。令$x$为输入图像，$y$是$x$的一个子区域，$\beta_{root},\beta_{part}$分别代表根滤波器和部位滤波器，代价函数$cost()$衡量部位偏离其相对于根的理想位置的惩罚。则模型匹配图像$x$的得分$f()$计算为：

$$
f(model, x) = f(\beta_{root},x) + \sum_{\beta_{part}} \max_y [f(\beta_{part},y)-cost(\beta_{part},x,y)]
$$

得分模型$f(\cdot)$通常设置为滤波器$\beta$与区域特征向量$\Phi(x)$的点积：$f(\beta,x) = \beta\cdot \Phi(x)$。区域特征向量$\Phi(x)$可以由**HOG**算子构造。根滤波器中得分较高的位置检测出包含目标可能性高的区域，而部位滤波器中得分较高的位置证实了已识别的物体假设。

<a id="deep-models"></a>

# 2. 基于深度学习的目标检测器

传统检测器把候选区域、特征描述和分类器分开设计；深度检测器则使用深度神经网络联合学习视觉表示、目标分类与边界框回归。典型系统由三部分组成：
1. **骨干网络（backbone）**把图像转换为视觉特征；
2. **颈部网络（neck）**执行多尺度交互与特征增强；
3. **检测头（head）**预测类别、目标性、定位质量与边界框。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-007-5facf3b8.jpg)

目标检测器常按是否显式筛选候选区域分为两类：
- **两阶段（two-stage）**检测器先生成稀疏候选区域，再进行区域级分类与边界框回归；
- **单阶段（one-stage）**检测器直接在稠密特征位置上预测类别和边界框。


<a id="section-2-1"></a>
## 2.1 两阶段目标检测器

**两阶段目标检测器（Two-Stage Object Detectors）**的核心逻辑是将检测任务拆分为两个先后进行的阶段：
- 第一阶段（候选区域生成）：在整张图像中筛选出可能包含目标的候选区域（**Region Proposals**），过滤掉绝大多数背景负样本；
- 第二阶段（区域细化与识别）：提取各候选区域对应的特征，进行细粒度的类别分类和边界框位置微调。

<a id="method-r-cnn"></a>
### ⚪ **R-CNN**：结合候选区域与卷积特征的深度检测范式
- **paper**：[**Rich Feature Hierarchies for Accurate Object Detection and Semantic Segmentation**](https://arxiv.org/abs/1311.2524) (*CVPR 2014*)

**R-CNN**先用选择搜索算法产生约$2000$个候选区域，把每个区域无论长宽比如何都缩放到$227\times227$，再由在**ImageNet**上预训练的**CNN**提取$4096$维全连接特征。每个类别单独训练线性**SVM**对特征打分，最后由类别特定的线性回归器修正边界框。

训练分三个阶段：先在检测数据上以$K+1$类**softmax**微调网络（与真实框**IoU**$\ge0.5$的候选视为正样本）；由于微调后特征分布改变且正样本有限，**SVM**需在提取的特征上单独重训；再训练框回归器。它在**VOC 2007**上取得$53.7\%$的**mAP**，比当时最优的**DPM**高约$20$个百分点，首次证明深层卷积特征可以显著提升通用目标检测。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-008-64867803.jpg)

<a id="method-fast-r-cnn"></a>
### ⚪ **Fast R-CNN**：全图卷积特征共享与 **RoI Pooling** 的多任务端到端训练
- **paper**：[**Fast R-CNN**](https://arxiv.org/abs/1504.08083) (*ICCV 2015*)

**Fast R-CNN**先对整张图像只执行一次卷积，再把外部生成的候选框投影到共享特征图。**RoI Pooling**将任意尺寸区域划分为$H\times W$（常取$7\times7$）网格并逐格最大池化，从而生成固定长度表示；两个并行输出分别预测$K+1$类**softmax**概率与各类别的边界框偏移。分类与定位以多任务损失联合优化：

$$
\mathcal L=\mathcal L_{\mathrm{cls}}(p,u)+\lambda\,[u\ge1]\,\mathcal L_{\mathrm{loc}}(t^u,v)
$$

其中$\mathcal L_{\mathrm{cls}}$为对数损失，$\mathcal L_{\mathrm{loc}}$为作用在归一化偏移上的**Smooth L1**且只对非背景**RoI**计算。与**R-CNN**相比训练约快$9$倍、测试约快$213$倍，全连接层还可用截断**SVD**压缩以加速推理。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-009-6486bcbd.jpg)

<a id="method-faster-r-cnn"></a>
### ⚪ **Faster R-CNN**：基于区域提议网络的全流程可学习检测
- **paper**：[**Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks**](https://arxiv.org/abs/1506.01497) (*NeurIPS 2015*)

**Faster R-CNN**使用**区域提议网络（Region Proposal Network, RPN）**代替选择搜索。**RPN**在共享特征图上以$3\times3$卷积滑动小网络，对每个位置的多种**anchor**预测二元目标性和坐标偏移；常用配置为$3$种尺度（$128^2、256^2、512^2$像素）与$3$种长宽比（$1{:}1、1{:}2、2{:}1$）共$9$个模板。与某真实框**IoU**$\ge0.7$或为其最大**IoU**的锚框为正样本，**IoU**$<0.3$为负样本。

推理时解码、截断、排序并通过**NMS**得到少量**proposal**。这些候选区域再经**RoI Pooling**进入第二阶段，完成细粒度分类和边界框回归。**RPN**与检测头共享骨干特征，使候选生成也可学习；两阶段参数可通过四步交替训练或近似联合训练同步更新。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-010-6486c8f5.jpg)

<a id="method-spp-net"></a>
### ⚪ **SPP-Net**：空间金字塔池化解耦输入尺寸约束
- **paper**：[**Spatial Pyramid Pooling in Deep Convolutional Networks for Visual Recognition**](https://arxiv.org/abs/1406.4729) (*ECCV 2014*)

**CNN**的全连接层要求固定长度输入，因此**R-CNN**只能把每个候选区域缩放到同一尺寸，卷积也要对每个区域重复执行。**SPP-Net**对整张图像只执行一次卷积，在共享特征上引入空间金字塔池化层：第$i$级把区域划分为$k_i\times k_i$个网格并分别最大池化，连接后得到长度为$C\sum_i k_i^2$的向量；检测配置常取$\{6\times6,3\times3,2\times2,1\times1\}$共$50$个网格，形成$50C$维表示。多级网格同时保留粗略布局与局部细节，任意长宽比和尺度的候选区域都被映射为同一长度，无需把输入或候选区域强制缩放。

金字塔层可插在最后一个卷积层之后、全连接层之前。分类训练采用双尺寸交替：$224$与$180$输入的网络共享参数，缓解固定输入带来的尺度敏感。检测时整图卷积只需一次，候选区域直接映射到特征图上池化，比**R-CNN**快$24$–$102$倍且精度更高，多尺度特征图还允许多尺寸输入测试。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-imagecls-005-63abf68f.jpg)

<a id="method-r-fcn"></a>
### ⚪ **R-FCN**：位置敏感得分图实现全卷积区域检测
- **paper**：[**R-FCN: Object Detection via Region-based Fully Convolutional Networks**](https://arxiv.org/abs/1605.06409) (*NeurIPS 2016*)

**R-FCN（Region-based Fully Convolutional Networks**）提出了**位置敏感得分图（Position-Sensitive Score Maps）**与**位置敏感 RoI 池化（Position-Sensitive RoI Pooling）**，使几乎所有可学习权重层都在整图上共享前向计算，**RoI** 操作后无需任何卷积或全连接层，每个候选区域的处理成本几乎为零。

1. **位置敏感得分图**：骨干网络末端通过 $1\times1$ 卷积降维后，分别引出分类与回归两个全卷积分支。分类分支输出通道数为 $k^2(C+1)$，其中 $C$ 为前景类别数（$+1$ 为背景），$k\times k$ 对应候选区域内部相对网格划分；回归分支同理输出 $4k^2$ 通道。
2. **位置敏感 RoI 池化**：将大小为 $w\times h$ 的 RoI 划分为 $k\times k$ 个分箱（**bin**）。第 $(i, j)$ 个分箱仅在对应的第 $(i, j)$ 张特定相对位置特征图上进行池化采样（默认平均池化）。
3. **全局平均投票（Average Voting）**：对池化后得到的 $k\times k$ 个响应求平均，生成 $(C+1)$ 维向量后通过 Softmax 预测类别概率；回归分支同理聚合为 4 维偏移量 $(t_x, t_y, t_w, t_h)$。只有当候选框与真实目标精确重合时，各相对位置才能同时激活并投出高分。

由于 **RoI** 后的计算量极小，训练时可低成本结合在线难例挖掘（**OHEM**），在前向传播中直接评估全部候选框并筛选难样本反向传播。以 **ResNet-101** 为骨干，**R-FCN** 在 **PASCAL VOC 2007** 上取得 $83.6\%$ **mAP**，测试速度达每张图 **170 ms**，比 **Faster R-CNN** 快 2.5 至 20 倍。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-058-rfcn.png)

<a id="method-fpn"></a>
### ⚪ **FPN**：目标检测的多尺度特征金字塔网络
- **paper**：[**Feature Pyramid Networks for Object Detection**](https://arxiv.org/abs/1612.03144) (*CVPR 2017*)

卷积网络浅层分辨率高但语义弱，深层语义强但空间分辨率低。**FPN**从最深层开始自顶向下上采样，并与经$1\times1$卷积调整通道的横向特征相加，再用$3\times3$卷积减轻上采样混叠：

$$
P_l=\operatorname{Conv}_{3\times3}\left(\operatorname{Conv}_{1\times1}(C_l)+\operatorname{Up}(P_{l+1})\right)
$$

各级$P_l$具有较一致的高层语义，可按目标尺度分配**anchor**或**RoI**，两阶段模型常把宽高为$w\times h$的**RoI**分配到第$\lfloor k_0+\log_2(\sqrt{wh}/224)\rfloor$层。**FPN**是可插拔的颈部结构，后来广泛服务于两阶段、单阶段、无锚框和分割模型。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-011-648a798e.jpg)

<a id="method-cascade-r-cnn"></a>
### ⚪ **Cascade R-CNN**：逐步提升 **IoU** 阈值的多级级联高精度回归
- **paper**：[**Cascade R-CNN: Delving into High Quality Object Detection**](https://arxiv.org/abs/1712.00726) (*CVPR 2018*)

单个检测头通常在固定**IoU**阈值下训练：阈值较低（如$0.5$）会容忍定位不准的正样本，直接提高阈值又使正样本数量指数级减少，还拉大训练与推理时**proposal**质量分布的差距——推理时真实框未知，所有质量的**proposal**都要参与回归。**Cascade R-CNN**串联多个**RoI**检测头并依次使用更高阈值（$0.5、0.6、0.7$），前一级回归后的框作为后一级输入：

$$
B_{t+1}=f_t(B_t),\quad y_t=\mathbb I\left[\operatorname{IoU}(B_t,B^{gt})\ge u_t\right],\quad u_{t+1}>u_t
$$

每经过一次回归，样本分布都向真实框靠近、离群点被逐级滤除，高阈值阶段因此仍有足够正样本可用；每个阶段都在与其输入质量相匹配的数据分布上训练，推理取最后一级输出，在**AP75**等严格定位指标上的提升尤为明显。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-013-648a6d5a.jpg)

<a id="method-iou-net"></a>
### ⚪ **IoU-Net**：显式定位置信度预测与 **PrRoI Pooling**
- **paper**：[**Acquisition of Localization Confidence for Accurate Object Detection**](https://arxiv.org/abs/1807.11590) (*ECCV 2018*)

分类置信度只训练用于选择类别，并不保证定位质量；**NMS**按分类得分排序会保留定位差的候选。**IoU-Net**在每个候选框上额外预测它与匹配真实框的**IoU**，把定位质量也变成网络的直接监督量，作为独立的定位置信度。

**IoU-guided NMS**把排序依据换成预测**IoU**：每次保留预测**IoU**最高的框作为簇代表，把同一目标上分类得分最高者的类别与得分传递给它，从而把“定位最准”与“分类最自信”组合到同一个输出。定位精修阶段进一步把框坐标当作优化变量，沿预测**IoU**的梯度方向迭代更新：

$$
\hat x\leftarrow\hat x+\Delta\hat x,\quad \Delta\hat x\propto\frac{\partial\widehat{\operatorname{IoU}}}{\partial\hat x}
$$

该梯度能回传依赖于**PrRoI Pooling**（**Precise RoI Pooling**）：它不再量化采样点，而是对双线性插值后的连续特征在每个分箱上求精确二重积分

$$
\operatorname{PrRoIPool}(y_1,x_1,y_2,x_2)=\frac{\int_{y_1}^{y_2}\int_{x_1}^{x_2}f(x,y)\,dx\,dy}{(x_2-x_1)(y_2-y_1)}
$$

其中$f$为插值特征。整个过程无量化误差、处处可微，使基于梯度的框精修成为可能。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-059-iounet.png)

<a id="method-libra-r-cnn"></a>
### ⚪ **Libra R-CNN**：针对样本采样、特征融合与回归梯度的三维优化
- **paper**：[**Libra R-CNN: Towards Balanced Learning for Object Detection**](https://arxiv.org/abs/1904.02701) (*CVPR 2019*)

**Libra R-CNN**把两阶段检测的不均衡拆成样本、特征与优化目标三个层面，给出三个可独立插拔的组件。
- **IoU-balanced Sampling** 处理负样本内部的不均衡：随机采样时超过$70\%$的负样本落在**IoU**小于$0.05$的易学区间，而$60\%$的难负样本**IoU**大于$0.05$。改进做法是把负样本按**IoU**划分成$K$个区间（默认$K=3$），先在每个区间内均匀采样相同数量，不足时再从剩余样本随机补齐，显著提高难负样本的采样概率。
- **Balanced Feature Pyramid** 把**FPN**的跨尺度融合重整为四步：**rescaling**把$C_2$–$C_5$缩放到同一尺寸；**integrating**逐元素求平均$C=\frac{1}{L}\sum_l C_l$；**refining**用**non-local**（**embedded Gaussian**）生成注意力图增强语义；**strengthening**再插值回各层尺寸并与原特征逐元素相加，使各层级获得一致的语义强度。
- **Balanced L1 Loss** 平衡回归难易样本的梯度：**smooth L1**下中等误差的**inlier**只贡献约$30\%$的回归梯度。它先设计梯度再积分出损失，把**inlier**梯度改为随误差对数增长、**outlier**梯度截断为常数：

$$
\begin{aligned}
&\frac{\partial L_b}{\partial x}=\begin{cases}\alpha\ln(b|x|+1), & |x|<1\\ \gamma, & |x|\geq 1\end{cases} \\
&L_b(x)=\begin{cases}\frac{\alpha}{b}(b|x|+1)\ln(b|x|+1)-\alpha|x|, & |x|<1\\ \gamma|x|+C, & \text{otherwise}\end{cases}
\end{aligned}
$$

三项改进分别作用于数据采样、跨尺度特征和优化目标，对**Fast/Faster R-CNN**带来一致增益。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-012-652de603.jpg)


<a id="method-tridentnet"></a>
### ⚪ **TridentNet**：多分支参数共享与尺度感知的感受野网络
- **paper**：[**Scale-Aware Trident Networks for Object Detection**](https://arxiv.org/abs/1901.01892) (*ICCV 2019*)

网络感受野与目标尺寸高度相关：增大感受野能有效提升大目标的检测性能，但会直接损伤小目标的表现。**TridentNet**旨在用相同的特征表征能力为不同尺寸的目标构建自适应的感受野，核心设计包括：

1. **三叉戟模块（Trident Block）**：在骨干网络的深层阶段（如 **ResNet** 的 **conv4**）构建并行的三分支结构。各分支具有完全相同的网络拓扑，但 $3\times3$ 卷积采用不同的空洞膨胀率（默认设为 $1、2、3$），分别生成适配小、中、大目标的特征图。
2. **分支间完全共享参数（Weight Sharing）**：所有分支的卷积层以及后续的 **RPN** 和检测头均完全共享权重。这一设计不仅使模型参数量与基础网络持平、避免了参数冗余与过拟合，还保证了所有尺度的目标都经过相同变换能力的特征空间。
3. **尺度感知训练（Scale-Aware Training）**：为各分支划分专属的有效目标尺度区间 $[l_i, u_i]$（默认分别为 $[0, 90]$、$[30, 160]$ 与 $[90, \infty]$）。只有尺寸满足 $l_i \le \sqrt{wh} \le u_i$ 的样本才参与对应分支的训练，避免极端尺寸的目标在不匹配的感受野分支上产生错误监督。

标准推理流程将三分支的预测框合并后经 **NMS** 输出。此外，作者提出了快速近似方案 **TridentNet Fast**：推理阶段仅保留覆盖中等尺度的中间分支，无需执行多分支前向计算。得益于训练期的参数共享机制（等效于网络内部的多尺度增广），**TridentNet Fast** 在零额外参数和计算成本的前提下即可取得显著增益。在 **ResNet-101** 骨干下，**TridentNet** 在 **COCO** 数据集上取得了 $48.4$ **mAP** 的单模型表现。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-060-tridentnet.net)

<a id="method-sparse-r-cnn"></a>
### ⚪ **Sparse R-CNN**：用固定数量的可学习候选框稀疏检测
- **paper**：[**Sparse R-CNN: End-to-End Object Detection with Learnable Proposals**](https://arxiv.org/abs/2011.12450) (*CVPR 2021*)

传统目标检测器严重依赖密集候选区域先验（如 **RPN** 产生的成千上万个锚框），导致训练面临多对一标签分配敏感、推理必须依赖 **NMS** 去重等问题。**Sparse R-CNN** 提出了“纯稀疏输入、纯稀疏输出”的端到端框架。

模型不再使用密集的滑动窗口或候选区域生成网络，而是直接维护两组固定数量（默认仅 $N=100$）的全局可学习参数：
1. **可学习候选框（Proposal Boxes）**：形状为 $N \times 4$ 的连续坐标向量，代表数据集层面对潜在目标位置的统计先验，通过 **RoIAlign** 从 **FPN** 特征图上裁剪局部特征；
2. **可学习候选特征（Proposal Features）**：形状为 $N \times C$（$C=256$）的高维潜在向量，用于编码物体的姿态、轮廓等细粒度实例属性。

每个候选框切出的 **RoI** 特征送入**动态实例交互头（Dynamic Instance Interactive Head）**：由对应的候选特征动态生成卷积参数，对 **RoI** 特征执行逐实例过滤与自注意力交互。模型采用 6 级级联迭代优化边界框与特征，并结合匈牙利算法进行一对一集合匹配损失监督。整个流程完全摆脱了密集锚框设计、手工正负样本规则和 **NMS** 后处理，基于 **ResNet-50-FPN** 在标准 $3\times$ 调度下达到 $45.0$ **AP** 与 **22 FPS** 的高效表现。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-014-6534be43.jpg)

<a id="section-2-2"></a>
## 2.2 单阶段的目标检测器

<a id="method-overfeat"></a>
### ⚪ **OverFeat**：多尺度全卷积密集滑窗与分类回归联合学习
- **paper**：[**OverFeat: Integrated Recognition, Localization and Detection using Convolutional Networks**](https://arxiv.org/abs/1312.6229) (*arXiv 2013*)

**OverFeat**使用同一个卷积神经网络同时执行目标检测、定位和分类任务，其主要思想是：构建一个卷积神经网络（采用**AlexNet**结构：作为特征提取器的全卷积网络+作为分类器的全连接层），以滑动窗口的方式在不同尺度的图像的不同区域位置上进行图像分类，然后通过把分类器调整为回归器进行边界框位置预测。

**OverFeat**的训练流程：
1. 在图像分类任务上训练卷积神经网络；
2. 冻结特征提取器，把分类器替换为回归器，在每个空间位置和尺度上预测每个类别边界框的坐标$(x_{left},x_{right},y_{top},y_{bottom})$。

**OverFeat**的检测流程：
1. 使用预训练的卷积网络在每个位置上执行分类；
2. 对于生成的所有已分类区域预测目标边界框；
3. 合并重叠的边界框以及可能来自同一个目标的边界框。

注意到全卷积网络可以并行地以滑动窗口的方式提取图像特征。**OverFeat**采用$5\times 5$卷积核实现滑动窗口，相当于在输入图像上设置$14 \times 14$的窗口。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-015-648672f0.jpg)

<a id="method-yolo"></a>
### ⚪ **YOLO**：将检测转化为整图网格划分的单次前向空间回归
- **paper**：[**You Only Look Once: Unified, Real-Time Object Detection**](https://arxiv.org/abs/1506.02640) (*CVPR 2016*)

**YOLO**把图像划分成$S\times S$个网格，每个网格预测$B$个边界框的坐标与置信度，以及条件类别概率，输出尺寸为$S\times S\times(5B+K)$。若目标中心落入某个网格，该网格负责预测该目标；置信度同时反映存在目标的概率与预测框和真实框的**IoU**。原始版本取$S=7$、$B=2$、$K=20$，输入$448\times448$，一次前向同时回归所有网格的输出。

训练损失以平方误差为主：坐标项乘$\lambda_{\text{coord}}=5$，无目标置信度项乘$\lambda_{\text{noobj}}=0.5$以缓解大量空网格造成的正负失衡；宽高先开平方再回归，放大小框误差的贡献。由于整图一次推理，标准版达到$45$ **FPS**、精简版$155$ **FPS**，全局图像信息也使背景误检明显少于基于局部候选的检测器。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-016-648ab13b.jpg)

<a id="method-yolov2-yolo9000"></a>
### ⚪ **YOLOv2 / YOLO9000**：聚类先验锚框与 WordTree 跨数据集联合训练
- **paper**：[**YOLO9000: Better, Faster, Stronger**](https://arxiv.org/abs/1612.08242) (*arXiv 2016*)

**YOLOv2**保持实时速度并系统改进精度：为所有卷积层加入**Batch Normalization**改善收敛；检测前先以$448\times448$高分辨率微调分类器；骨干换为轻量的**Darknet-19**（$19$个卷积层与$5$个最大池化层，$3\times3$与$1\times1$卷积交替）；每$10$个批次在$\{320,\dots,608\}$的$32$倍数中随机切换输入尺寸做多尺度训练。它放弃直接回归坐标、改为预测锚框偏移，锚框尺寸由训练集真实框的$k$-**means**聚类得到：由于欧氏距离偏向大框，聚类距离改用$d(box,centroid)=1-\operatorname{IoU}(box,centroid)$，取$k=5$。给定锚框宽高$(p_w,p_h)$与网格坐标$(c_x,c_y)$，网络输出$(t_x,t_y,t_w,t_h)$并解码为：

$$
\begin{aligned}
b_x&=\sigma(t_x)+c_x, & b_y&=\sigma(t_y)+c_y,\\
b_w&=p_w e^{t_w}, & b_h&=p_h e^{t_h}
\end{aligned}
$$

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-054-yolov3.png)

中心偏移经$\sigma$约束在网格邻域内，宽高相对锚框指数缩放。**passthrough**层把浅层$26\times26\times512$特征重排为$13\times13\times2048$后与深层特征拼接，把细粒度信息带入输出层以改善小目标。

**YOLO9000**通过**WordTree**把**ImageNet**类别按**WordNet**层次组织为树形标签，联合**COCO**检测数据与**ImageNet**前$9000$类训练：检测图像上学习完整检测损失，分类图像上只更新分类相关分支。推断时类别概率沿树路径条件相乘：

$$
\Pr(\text{leaf}\mid obj)=\prod_{n\in path}\Pr(n\mid parent(n))\cdot\Pr(obj)
$$

使模型能预测远多于检测标注的类别。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-061-wordtree.png)

<a id="method-yolov3"></a>
### ⚪ **YOLOv3**：残差骨干、多尺度预测与独立逻辑分类
- **paper**：[**YOLOv3: An Incremental Improvement**](https://arxiv.org/abs/1804.02767) (*arXiv 2018*)


**YOLOv3** 引入了三项关键改进：
1. **Darknet-53 骨干网络**：结合残差连接与连续的 $3\times3$ 和 $1\times1$ 卷积构建 53 层卷积网络，在保持高浮点运算效率的同时，分类性能比肩 **ResNet-101**，但前向速度明显更快。
2. **多尺度特征融合预测**：分别在下采样 32 倍、16 倍和 8 倍的三个特征图尺度（如 $416\times416$ 输入对应的 $13\times13$、$26\times26$、$52\times52$）上独立预测边界框。深层特征通过上采样并与浅层特征通道拼接，结合通过 $k$-**means** 聚类预设的 9 组先验锚框（每尺度 3 组），补齐了对小目标检测能力较弱的短板。
3. **多标签独立逻辑分类**：对每个类别使用独立的 **Sigmoid** 二值交叉熵损失进行逻辑回归，使模型能够天然处理具有重叠或包含关系的复合类别标签（如“女性”与“人”）。

框坐标编码延续了 **YOLOv2** 基于网格偏置的参数化回归设计。在保持极高推理速度的前提下，**YOLOv3** 在传统评价指标（$\text{AP}_{50}$）上达到了与当时的两阶段模型及 **RetinaNet** 相当的检测精度。


<a id="method-ssd"></a>
### ⚪ **SSD**：利用分层卷积特征图的密集多尺度默认框检测
- **paper**：[**SSD: Single Shot MultiBox Detector**](https://arxiv.org/abs/1512.02325) (*ECCV 2016*)

**SSD**以**VGG16**为骨干（末端改用扩张卷积以保持分辨率）并追加若干卷积层，在$38^2、19^2、10^2、5^2、3^2、1^2$等不同分辨率的特征图上设置**default boxes**。第$k$个预测层的基准尺度按线性插值：

$$
s_k=s_{\min}+\frac{s_{\max}-s_{\min}}{L-1}(k-1),\quad s_k'=\sqrt{s_k\,s_{k+1}}
$$

（$L=6$、$s_{\min}=0.2$、$s_{\max}=0.9$），配合$\{1,2,\tfrac12,3,\tfrac13\}$的长宽比与额外尺度$s_k'$；对$h\times w$特征图上的每个位置和$a$个参考框，卷积预测$4$个偏移与$c$个类别得分，输出规模为$h\times w\times a(c+4)$；浅层负责小目标，深层负责大目标。

训练时按**IoU**匹配正样本，并采用困难负样本挖掘把负正比例限制在约$3:1$；数据增强使用放大补零的**zoom-out**与随机裁剪、翻转。一次前向即可完成预测。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-017-648acd40.png)

<a id="method-retinanet"></a>
### ⚪ **RetinaNet**：用 **Focal Loss** 训练稠密单阶段检测器
- **paper**：[**Focal Loss for Dense Object Detection**](https://arxiv.org/abs/1708.02002) (*ICCV 2017*)

**RetinaNet**以**ResNet**为骨干，在**FPN**的$P_3$–$P_7$各层放置锚框（$3$个倍频尺度$\{2^0,2^{1/3},2^{2/3}\}$乘$3$种长宽比共$9$个），并使用结构相同但参数独立的分类子网与回归子网。密集检测会产生数量远多于正样本的简单背景框，普通交叉熵使其总梯度淹没稀少前景；**Focal Loss**按易分类程度降权：

$$
\mathcal L_{\mathrm{fl}}=-\alpha_t(1-p_t)^\gamma\log(p_t)
$$

通常取$\gamma=2$、$\alpha=0.25$，使训练集中于困难样本；回归子网配合**Smooth L1**监督锚框偏移。

它证明单阶段检测器的主要精度瓶颈之一是前景—背景不平衡；密集预测的输出经置信度筛选与**NMS**去重后得到最终结果。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-018-648d115a.jpg)

<a id="method-refinedet"></a>
### ⚪ **RefineDet**：“由粗到细”级联回归的单阶段检测
- **paper**：[**Single-Shot Refinement Neural Network for Object Detection**](https://arxiv.org/abs/1711.06897) (*CVPR 2018*)

**RefineDet**把“由粗到细”的级联回归带入单阶段框架，串联两个模块。锚框修正模块（**ARM**）对每个锚框做前景/背景二分类并做第一步粗回归；目标检测模块（**ODM**）把修正后的锚框当作形状自适应的锚框，完成多类分类与第二步精确回归。转换连接模块（**TCB**）把**ARM**特征传入**ODM**：先用$1\times1$卷积统一通道，再经上采样与浅层特征逐元素相加（自顶向下路径），最后用$3\times3$卷积输出。它与**Cascade R-CNN**的级联回归思想类似，但推理只需一次前向、保持单阶段速度。

**ARM**的二分类同时承担难例筛选：训练与推断时都把背景置信度超过$0.99$（即目标性低于$0.01$）的锚框判为易分负样本并剔除，缓解稠密预测的前景—背景不平衡。多任务损失为：

$$
L=\frac{1}{N_{fl}}\sum_i L_{fl}(c_i,l_i^*)+\frac{\lambda}{N_{reg}}\sum_i \mathbb I[l_i^*\ge1]\,L_{reg}(t_i,g_i)
$$

其中$L_{fl}$为**Focal Loss**（**ARM**取前景/背景二分类、**ODM**取$C$类），$L_{reg}$为**Smooth L1**，$t_i$为偏移预测、$g_i$为对应回归目标。特征金字塔取**VGG16**的$conv4_3$、$conv5_3$、$conv_{fc7}$、$conv6_2$（步长$8$–$64$）；**VGG16**骨干下$320$与$512$输入在**COCO**上分别取得$29.4$与$33.0$ **AP**，**ResNet-101**下为$32.0$与$36.4$ **AP**。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-062-refinedet.png)


<a id="method-guided-anchoring"></a>
### ⚪ **Guided Anchoring**：基于联合概率预测的锚框位置与形状生成
- **paper**：[**Region Proposal by Guided Anchoring**](https://arxiv.org/abs/1901.03278) (*CVPR 2019*)

**Guided Anchoring**不在每个位置穷举固定模板，而是把锚框生成分解为位置与形状两个条件分布：

$$
p(x,y,w,h\mid I)=p(x,y\mid I)\cdot p(w,h\mid x,y,I)
$$

以**RetinaNet**为例，新增两条预测分支与原分类、回归分支并列：位置分支输出$h\times w\times1$的前景概率，形状分支输出$h\times w\times2$的宽高预测。位置分支是二分类问题，训练采用**Focal Loss**；真实框按**FPN**的尺度规则映射到特征层后，其中心区域标为正样本、周围环形区域标为忽略样本、其余为背景负样本。形状分支的回归位置由**ApproxMaxIoUAssigner**确定：对每个位置计算其$9$个默认锚框与真实框的**IoU**并取最大值，再按**MaxIoU**规则完成分配，正样本位置的回归目标即真实框宽高；损失采用有界形式：

$$
L_{shape}=\mathcal L_1\left(1-\min\left(\frac{w}{w_g},\frac{w_g}{w}\right)\right)+\mathcal L_1\left(1-\min\left(\frac{h}{h_g},\frac{h_g}{h}\right)\right)
$$

推断时对位置概率设阈值取出前景位置，读取对应形状预测并拼接成$(x,y,w,h)$的**guided anchors**，之后走与**RetinaNet**完全相同的分类回归流程。由于不同形状需要不同感受野，方法再用可变形卷积按预测锚框形状调整特征。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-019-65378c74.jpg)

<a id="method-asff"></a>
### ⚪ **ASFF**：逐位置学习跨尺度特征对齐与融合权重
- **paper**：[**Learning Spatial Fusion for Single-Shot Object Detection**](https://arxiv.org/abs/1911.09516) (*arXiv 2019*)

**FPN**按**IoU**准则把每个真实框唯一分配到某一层，其余层对应区域被当作背景；不同层学到的语义本应连续，这种不一致在训练中引起梯度冲突。**ASFF**（**Adaptively Spatial Feature Fusion**）把固定的相加或拼接换成逐位置的自适应融合。第一步**identically rescaling**把各层特征对齐到第$l$层：上采样用$1\times1$卷积压缩通道加双线性插值，$1/2$倍下采样用步长$2$的$3\times3$卷积，$1/4$倍下采样先最大池化再接步长$2$的$3\times3$卷积。第二步**adaptively fusing**：

$$
\begin{aligned}
&Y^l_{ij}=\alpha^l_{ij}X^{1\rightarrow l}_{ij}+\beta^l_{ij}X^{2\rightarrow l}_{ij}+\gamma^l_{ij}X^{3\rightarrow l}_{ij}\\
&\alpha^l_{ij}=\frac{e^{\lambda_{\alpha^l_{ij}}}}{e^{\lambda_{\alpha^l_{ij}}}+e^{\lambda_{\beta^l_{ij}}}+e^{\lambda_{\gamma^l_{ij}}}}
\end{aligned}
$$

权重由特征生成：三层对齐后的特征各自经$1\times1$卷积得到$n$通道权重图，拼接后经输出$3$通道的$1\times1$卷积得到空间权重，沿通道**softmax**归一化后逐位置加权求和，再经$3\times3$卷积输出$256$通道预测层。这样每个尺度、每个位置都能抑制冲突信息并选择更合适的感受野。作者还通过**mixup**、余弦学习率、**SyncBN**、**IoU Loss**与**guided anchoring**等训练技巧把**YOLOv3**从$33.0$提升到$38.8$ **mAP**。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-020-6537ac6b.jpg)

<a id="method-efficientdet"></a>
### ⚪ **EfficientDet**：双向加权特征金字塔与骨干-颈部复合缩放
- **paper**：[**EfficientDet: Scalable and Efficient Object Detection**](https://arxiv.org/abs/1911.09070) (*CVPR 2020*)

**EfficientDet**以**EfficientNet**为骨干，设计可重复堆叠的双向加权特征金字塔（**BiFPN**）：删除只有单一输入的低贡献节点，在同一层加入跨层跳接（含来自原始输入的额外边），并让自顶向下与自底向上路径反复交换尺度信息。不同输入对融合的贡献不同，快速归一化融合为每个输入引入可学习权重：

$$
O=\sum_i\frac{\operatorname{ReLU}(w_i)}{\epsilon+\sum_j\operatorname{ReLU}(w_j)}I_i
$$

权重经**ReLU**保证非负、分母加$\epsilon$避免数值问题，效果接近**softmax**融合而推理更快。复合缩放（**compound scaling**）用单一系数$\phi$联合控制所有维度：输入分辨率$R_{input}=512+128\phi$，**BiFPN**宽度$W_{BiFPN}=64\cdot1.35^\phi$、深度$D_{BiFPN}=3+\phi$，检测头深度$D_{head}=3+\lfloor\phi/3\rfloor$，骨干同步按**EfficientNet**系数缩放，由此得到$\phi=0,\dots,7$的**D0-D7**连续模型族。在**COCO**上以少$4$–$9$倍的参数量、低$2$–$4$倍的**GPU**延迟取得更高的**AP**。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-021-65365524.jpg)


<a id="method-yolov4"></a>
### ⚪ **YOLOv4**：系统组合实时目标检测的设计技巧
- **paper**：[**YOLOv4: Optimal Speed and Accuracy of Object Detection**](https://arxiv.org/abs/2004.10934) (*arXiv 2020*)

**YOLOv4** 的核心设计目标是使检测器在**常规单张 GPU（如 1080 Ti / 2080 Ti**）上即可完成高效训练，并在实时推理（$\ge 30$ **FPS**）与检测精度之间取得最优平衡。架构由三部分组成：
1. **骨干网络（Backbone）**：采用 **CSPDarknet53**。通过跨阶段局部网络（**CSPNet**）将特征图拆分为两部分分别进行卷积与跨阶段跳接，在保持 **Darknet-53** 大感受野和高表达能力的同时，有效降低计算量并丰富梯度传播路径。
2. **颈部网络（Neck）**：在骨干末端连接 **SPP 模块**，并行执行多种尺度（$1\times1、5\times5、9\times9、13\times13$）的最大池化以显著扩展感受野；多尺度特征融合采用改进版 **PANet（Path Aggregation Network**），将原版的逐元素相加短路连接替换为特征拼接，增强底层物理特征与高层语义特征的双向复用；配合逐点空间注意力模块（**Modified SAM**）进一步增强关键区域响应。
3. **检测头（Head）**：沿用 **YOLOv3** 的多尺度稠密锚框预测头。

为系统提升检测性能，作者将优化手段明确划分为两类：
- **免费优化包（Bag of Freebies, BoF）**：仅改变训练策略或增加训练代价，完全不增加推理耗时。包含四图拼接的 **Mosaic 数据增强**（丰富上下文背景并等效扩充小批量样本统计）、自对抗训练（**SAT**，先对图像施加梯度扰动欺骗网络再进行正常训练）、**DropBlock 正则化**、类别标签平滑以及跨小批次归一化（**CmBN**，在单批次内跨迭代累积统计量以适配单卡训练）。回归损失引入 **CIoU Loss**，综合考量重叠面积、中心点距离与长宽比一致性：

  $$
  \begin{aligned}
  &\mathcal{L}_{\text{CIoU}} = 1 - \text{IoU} + \frac{\rho^2(b, b^{gt})}{c^2} + \alpha v\\
  &  v = \frac{4}{\pi^2}\left(\arctan\frac{w^{gt}}{h^{gt}} - \arctan\frac{w}{h}\right)^2, \quad \alpha = \frac{v}{(1 - \text{IoU}) + v}
  \end{aligned}
  $$

  同时通过将网格坐标预测乘以缩放系数（消除网格敏感性），解决边缘网格因 **Sigmoid** 饱和而难以达到极值的问题。
- **特价优化包（Bag of Specials, BoS）**：仅增加极少推理延迟即可显著换取精度增益的插件式模块。包含平滑连续且自正则的 **Mish 激活函数**、**SPP/PAN 拓扑改进**，以及在后处理中融入中心点距离约束的 **DIoU-NMS**。

在 **MS COCO** 数据集上，**YOLOv4**（$608\times608$ 输入）在 **Tesla V100** 上以约 **62 FPS** 的实时帧率取得 $43.5\%$ **AP**（$65.7\%$ $\text{AP}_{50}$），成为工业界实时检测的重要基准。


<a id="method-pp-yolo"></a>
### ⚪ **PP-YOLO**：面向工程部署的检测优化技巧协同设计
- **paper**：[**PP-YOLO: An Effective and Efficient Implementation of Object Detector**](https://arxiv.org/abs/2007.12099) (*arXiv 2020*)

**PP-YOLO** 以 **YOLOv3** 为基础架构，在尽量不增加推理开销的前提下，系统组合并打磨了一组高效的工程优化技巧：

1. **骨干与特征增强**：采用经知识蒸馏预训练的 **ResNet50-vd** 取代原版 **DarkNet-53**，并在末级阶段引入可变形卷积（**DCN**）以低计算开销增强几何形变建模能力；在特征金字塔（**FPN**）中加入 **DropBlock** 空间正则化以防止过拟合，在顶层特征融入 **SPP** 模块扩大感受野，并在部分卷积层引入包含坐标信息的 **CoordConv**。
2. **检测头与损失优化**：在原有分支外新增独立的 **IoU** **Loss** 分支与 **IoU** **Aware** 定位质量预测分支，将预测的 **IoU** 乘入分类置信度以指导后续筛选；引入 **Grid** **Sensitive** 机制放大坐标偏移范围以消除网格边界敏感性；训练阶段配合大批次与指数移动平均稳定权重。
3. **高效并行后处理**：使用可并行计算的 **Matrix** **NMS** 替代串行的传统贪心 **NMS**，显著压低后处理阶段的耗时。

在 **MS** **COCO** 基准上，**PP-YOLO**（$608\times608$ 输入）在 **V100** 上的单图推理帧率达到 $72.9$ **FPS**（结合 **TensorRT** 可达 $155.6$ **FPS**），取得 $45.2\%$ 的 **mAP**。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-063-ppyolo.png)

<a id="method-poly-yolo"></a>
### ⚪ **Poly-YOLO**：高分辨率单头预测与极坐标多边形实例分割
- **paper**：[**Poly-YOLO: Higher Speed, More Precise Detection and Instance Segmentation for YOLOv3**](https://arxiv.org/abs/2005.13243) (*Neural Computing and Applications 2022*)

针对 **YOLOv3** 在密集场景下暴露的标签重写（**label rewriting**，同网格同锚框目标相互覆盖）与跨尺度头硬性划分锚框（**anchors distribution**）的缺陷，**Poly-YOLO** 对颈部和预测头进行了结构重构：
1. **高分辨率单头直接预测**：摒弃原版的三尺度独立预测头，统一在输入分辨率 $1/4$ 的单层高分辨率特征图上回归所有尺寸的边界框与锚框，显著减少了小目标在粗网格中被遮蔽丢弃的情况。
2. **阶梯式超列特征融合**：骨干网络改用精简通道并嵌入通道注意力（**SE**）的 **SE-Darknet-53**；颈部利用超列（**hypercolumn**）机制融合多深度表征，并采用逐级平滑放大的阶梯式上采样（**stairstep upsampling**）替代单步大倍率插值，在不增加额外计算开销的前提下消除了特征对齐伪影。
3. **极坐标边界多边形实例分割**：在目标中心建立极坐标子网格，预测各角度扇区内顶点的归一化极径与角度偏移，支持动态顶点数量的轮廓拟合，实现了尺度无关的多边形掩码输出。

**Poly-YOLO** 的参数量仅为 **YOLOv3** 的 $60\%$（$37.1$ **M** 对比 $61.5$ **M**），在 **Cityscapes** 等多项基准测试中相对提升了 $40\%$ 的 **mAP** 且达到实时的 **FPS**；衍生出的极轻量版本 **Poly-YOLO** **lite** 仅含 $16.5$ **M** 参数，极大便利了边缘端部署。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-023-6534f7fd.jpg)


<a id="method-rtmdet"></a>
### ⚪ **RTMDet**：面向实时检测的模块与训练配方协同设计
- **paper**：[**RTMDet: An Empirical Study of Designing Real-Time Object Detectors**](https://arxiv.org/abs/2212.07784) (*arXiv 2022*)

**RTMDet** 是由 **MMDetection** 团队系统总结实时检测设计经验后提出的通用工业级检测器。针对近期工业检测模型重度依赖结构重参数化（训练显存开销大且量化易产生误差）的问题，**RTMDet** 在架构拓扑与训练策略上进行了协同革新：

1. **大核深度卷积与对称容量架构**：在骨干与颈部的基础块中引入 $5\times5$ 的大核深度可分离卷积（**Depth-wise** **Convolution**）扩展有效感受野；精简网络深度并适度展宽通道以提升计算并行度；同时打破传统重骨干、轻颈部的设计，增大颈部（**CSP-PAFPN**）的计算与参数配比，实现两者的容量对称。
2. **多尺度共享头与独立归一化**：提出 **SepBNHead**，各特征尺度间共享检测头的卷积权重以压缩参数量，但保留各自独立的 **Batch** **Normalization**统计量，以适应多尺度特征的分布偏差。
3. **动态软标签分配机制**：改进 **SimOTA** 动态匹配流程，将基于二值标签的分类代价替换为 **IoU** 软标签交叉熵代价，采用对数尺度强化回归质量区分度（$-\log(\text{IoU})$），并引入软化中心区域先验，有效消除匹配歧义。
4. **两阶段训练与内存缓存**：采用 **Cached** **Mosaic** 和 **MixUp** 通过缓存队列消除高频读盘瓶颈；前 280 轮采用混合增强构建数据多样性，最后 20 轮切换至大尺度抖动（**Large** **Scale** **Jittering**, **LSJ**）进行无噪声微调，全程使用 **AdamW** 优化器配合平坦余弦（**Flat-Cosine**）学习率调度。

**RTMDet** 原生支持扩展至旋转框检测（**RTMDet-R**）与实例分割（**RTMDet-Ins**）。在 **MS** **COCO** 目标检测基准上，超轻量级 **RTMDet-tiny** 仅需 4.8**M** 参数即可达 $41.1\%$ **AP** 与 1000+ **FPS**；最大尺寸的 **RTMDet-x** 达到 $52.8\%$ **AP**，在 **NVIDIA** 3090（**FP16**）上的推理速度超过 300 **FPS**。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-055-rtmdet.png)


<a id="section-2-3"></a>
## 2.3 Anchor-Free的目标检测器

基于锚框（**Anchor-Based**）方法需要在特征图每个网格位置枚举多种尺寸和长宽比的人工先验框，不仅引入了繁琐的超参数调优，在应对长宽比极端或尺寸变化剧烈的目标时也存在适应性瓶颈。

**无锚框（Anchor-Free）目标检测器**是一类摆脱了预先设定候选框模板的检测范式，直接在特征图上建模目标的存在性并预测其空间几何属性，省去了复杂的候选框设计和正负样本重叠度匹配规则，极大地精简了检测头结构。

<a id="section-2-3-1"></a>

### 2.3.1 基于位置回归的检测器

**基于位置回归的检测器**将特征图上的网格位置直接视为采样点，逐像素回归该点到目标边界框四条边的距离（左、上、右、下）或中心偏移量。这种方式将检测简化为全卷积的密集回归问题。


<a id="method-fsaf"></a>
#### ⚪ **FSAF**：基于在线特征选择的单阶段无锚分支模块
- **paper**：[**Feature Selective Anchor-Free Module for Single-Shot Object Detection**](https://arxiv.org/abs/1903.00621)(*CVPR 2019*)

在结合特征金字塔的单阶段检测器中，实例样本分配存在两大约束：一是依赖手工设定的启发式规则（如依据物体尺寸公式或先验框大小硬性绑定层级），尺寸相近的目标可能被生硬拆入不同层；二是基于重叠度（**IoU**）采样锚框，无法灵活匹配极端长宽比目标。**FSAF**提出了**在线特征选择（Online Feature Selection）**机制，使每个实例在训练时能够根据其实例内容自适应匹配到最优的特征层。

1. **轻量全卷积无锚分支**：在特征金字塔（$P_3 \sim P_7$）的分类与回归子网末端，各并行接入一层 $3\times3$ 卷积构成无锚框预测头。分类头输出 $K$ 通道类别概率（**Sigmoid** 激活），回归头输出 4 通道与类别无关的偏移量（**ReLU** 激活）。每个像素位置直接回归到边界框四条边的物理距离向量 $d = [d_t, d_l, d_b, d_r]$，无需设计锚框模板。
2. **三级有效区域与损失设计**：为明确监督边界，**FSAF** 将目标真实框投影到特征图并划分三级区域：中心收缩比例为 $\varepsilon_e = 0.2$ 的区域为有效正样本区（**Effective Box**），在此区域计算 **Focal Loss** 分类损失与基于交并比的 **IoU Loss** 回归损失；收缩比例在 $\varepsilon_e \sim \varepsilon_i$（$\varepsilon_i = 0.5$）之间以及相邻特征层的重叠投影区设置为忽略区（**Ignoring Box**），不产生反向传播梯度；其余区域作为背景负样本。
3. **内容驱动的在线特征选择**：训练阶段，将实例前向传递至全部金字塔层级，在各层的有效区内分别计算分类与定位误差和 $L(l) = L_{\text{FL}}(l) + L_{\text{IoU}}(l)$，并动态选取总损失最小的特征层进行梯度反向传播：

   $$
   l^* = \arg\min_l \big( L^I_{\text{FL}}(l) + L^I_{\text{IoU}}(l) \big)
   $$

   该机制将“选择最佳建模特征层”转化为动态寻找特征空间下界的过程，突破了固定尺寸匹配公式的刚性限制。

在推理阶段，**FSAF** 既能完全脱离锚框独立运行，也可无缝与原版基于锚框的预测分支并行推断（将两分支预测框合并后统一执行 **NMS**），且仅增加约 6 ms 延迟。在 **MS COCO** 基准上，单模型结合多尺度测试的 **RetinaNet + FSAF（ResNeXt-101** 骨干）取得了 $44.6\%$ **mAP**。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-064-fsaf.png)

<a id="method-fcos"></a>
#### ⚪ **FCOS**：逐像素四边距离回归的全卷积无锚检测器
- **paper**：[**FCOS: Fully Convolutional One-Stage Object Detection**](https://arxiv.org/abs/1904.01355) (*ICCV 2019*)

**FCOS**将目标检测重新表述为类似语义分割的**逐像素密集预测（Per-pixel Prediction）**任务，实现了完全无锚框（**Anchor-Free**）且无区域提议（**Proposal-Free**）的设计。核心机制包含以下三方面：

1. **逐位置四边距离回归**：若特征图上的空间位置 $(x, y)$ 映射回原图后落在某真实目标的边界框内部，即被判定为正样本，网络直接回归该点到目标真实框四条边的物理距离向量 $t^\star = (l^\star, t^\star, r^\star, b^\star)$：

   $$
   l^\star = x - x_0, \quad t^\star = y - y_0, \quad r^\star = x_1 - x, \quad b^\star = y_1 - y
   $$

   其中 $(x_0, y_0)$ 与 $(x_1, y_1)$ 分别为真实框的左上角与右下角坐标。由于去除了每个位置预设 9 个锚框的冗余设计，模型的网络输出维度缩减至原来的 $1/9$。
2. **多尺度 FPN 消除标签歧义**：针对早期密集逐像素检测中多个重叠边界框难以明确归属位置的问题，**FCOS** 借助特征金字塔（$P_3 \sim P_7$）进行尺度分流。对各特征层显式限制最大回归边界阈值 $m_i$（如 $64, 128, 256, 512, \infty$），大目标分配至高层、小目标分配至底层；若单层内仍存在包含冲突，则优先匹配面积最小的真实框。
3. **中心度分支（Center-ness）**：由于目标边缘像素点感受野存在偏差，容易产生远离目标中心的大量低质量伪框。模型在分类分支旁并行添加了仅含单层卷积的“中心度”预测分支，输出该像素相对于所属框中心的几何偏差评分：

   $$
   \text{centerness}^* = \sqrt{\frac{\min(l^*, r^*)}{\max(l^*, r^*)} \times \frac{\min(t^*, b^*)}{\max(t^*, b^*)}}
   $$

   数值范围在 $0 \sim 1$ 之间，以二值交叉熵监督。测试时，将预测的中心度分数与分类得分相乘作为最终排序得分，从而在 **NMS** 阶段高效剔除边缘位置产生的低质量预测框。

在损失设计上，分类分支采用 **Focal Loss**，回归分支采用基于边界交并比的 **IoU Loss**，并结合 **Group Normalization（GN）**稳定优化。在标准 **MS COCO** 基准上，以 **ResNeXt-64x4d-101-FPN** 为骨干的单模型单尺度 **FCOS** 取得 $44.7\%$ AP。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-024-64c4bfc1.jpg)


<a id="method-atss"></a>
#### ⚪ **ATSS**：自适应正负样本选择与检测范式统一
- **paper**：[**Bridging** **the** **Gap** **Between** **Anchor-based** **and** **Anchor-free** **Detection** **via** **Adaptive** **Training** **Sample** **Selection**](https://arxiv.org/abs/1912.02424) (*CVPR 2020*)

**ATSS**（**Adaptive** **Training** **Sample** **Selection**）通过严格的受控消融实验指出，一阶段基于锚框（**Anchor-based**，如 **RetinaNet**）与中心回归类无锚框（**Anchor-free**，如 **FCOS**）检测器的性能差异在于正负样本的定义方式；一旦正负样本划分一致，两者的最终精度几乎完全相同。

针对传统方法依赖固定 **IoU** 阈值或刚性尺寸分层的缺陷，**ATSS** 提出了一套依据目标统计特性的自适应样本分配机制：
1. **多层候选初选**：对每个真实目标，在特征金字塔（**FPN**）的每一层挑选中心点与目标中心欧式距离（**L2** 距离）最近的前 $k$ 个候选样本（默认 $k=9$），多层累计汇集 $k \times L$ 个候选框。
2. **动态自适应阈值计算**：计算所有候选框与真实框的 **IoU**，求得均值 $m_g$（衡量候选样本的整体质量）与标准差 $v_g$（反映哪一层特征最适合检测该目标），将两者之和 $t_g = m_g + v_g$ 设为该真实框的动态正样本阈值。
3. **正样本过滤与约束**：仅选取 **IoU** 不小于 $t_g$ 且中心点落在真实框内部的候选样本作为最终正样本，其余全为负样本。

**ATSS** 几乎不含敏感超参数，在平衡不同尺度目标样本数量的同时，证明了合理分配机制下“单位置铺设多个锚框”并无必要。在 **MS** **COCO** 基准上，**ATSS** 在零额外推理开销的前提下单模型取得高达 $50.7\%$ **AP**。

<a id="method-yolox"></a>
#### ⚪ **YOLOX**：任务解耦头、无锚框化与 **SimOTA** 动态匹配
- **paper**：[**YOLOX: Exceeding YOLO Series in 2021**](https://arxiv.org/abs/2107.08430) (*arXiv2107*)

**YOLOX** 将现代目标检测的前沿学术成果系统融入 **YOLO** 架构，以 **YOLOv3** 为基线实现了面向 **Anchor-free** 范式的全方位重构：

1. **轻量解耦检测头（Decoupled Head）**：针对传统 **YOLO** 耦合头（**Coupled Head**）存在的分类与定位梯度冲突问题，先通过 $1\times1$ 卷积降维至 256 通道，再拆分出两个独立的平行分支（各含两层 $3\times3$ 卷积）分别负责分类与回归/目标性预测，显著加快了训练收敛速度。
2. **无锚框与多正样本采样（Anchor-free & Multi Positives）**：去除手工聚类的预设锚框，每个空间网格仅预测单个边界框，直接回归相对网格左上角偏移与高宽，将全图预测框数量压缩为原本的三分之一；同时引入中心 $3\times3$ 邻域作为正样本候选区，有效缓解正负样本极端失衡。
3. **简化最优传输分配（SimOTA）**：将最优传输（**Optimal Transport**, **OT**）标签分配算法工程化，避免耗时的 **Sinkhorn-Knopp** 迭代求解。以分类与回归损失之和构造代价矩阵（**Cost Matrix**），根据预测框质量动态统计每个真实目标所需分配的正样本数（**dynamic** **k**），在固定先验区域内实现全局自适应匹配。

训练过程采用 **Mosaic** 与 **MixUp** 强增广（在最后 15 个 **epochs** 关闭强增强以贴近真实分布）。**YOLOX** 覆盖从移动端极轻量模型 **Nano**（仅 0.91**M** 参数取得 25.3% **AP**）到大型工业模型 **YOLOX-L**（在 **V100** 上以 68.9 **FPS** 取得 50.0% **AP**）的完整梯队，在速度与精度的权衡上全面超越同代 **YOLOv5**。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-025-610765a3.png)

<a id="method-tood"></a>
#### ⚪ **TOOD**：任务对齐单阶段目标检测与协同学习机制
- **paper**：[**TOOD: Task-aligned One-stage Object Detection**](https://arxiv.org/abs/2108.07755) (*ICCV 2021*)

传统单阶段检测器普遍采用平行的双分支解耦头，且正负样本分配策略对分类和定位无差别对待，极易导致两任务预测空间失配（**Task** **Misalignment**）——分类置信度最高的候选位置往往定位不准，而定位精准的框却常因分类得分较低在 **NMS**（非极大值抑制）阶段被误剔除。

**TOOD**（**Task-aligned** **One-stage** **Object** **Detection**）提出了一种通过显式学习拉齐两任务的端到端方案：

1. **任务对齐头（Task-aligned Head, T-Head）**：利用多层级联卷积提取兼具交互性的多尺度特征（**Task-interactive** **Features**），并引入层注意力（**Layer** **Attention**）在通道维度上动态解耦出任务专用表征；配合任务对齐预测器（**Task-Aligned** **Predictor**, **TAP**），在输出端学习空间概率图与空间偏移量，分别自适应微调分类概率图与四个边界的回归坐标。
2. **任务对齐学习（Task Alignment Learning, TAL）**：提出统一的任务对齐度量指标 $t = s^\alpha \times u^\beta$（$s$ 为分类置信度，$u$ 为预测框与真实框的 **IoU**）。依据 $t$ 在各个实例内部动态挑选最高对齐质量的候选点作为正样本；同时将实例级归一化后的 $\hat{t}$ 作为软标签引入分类损失（变体 **Focal** **Loss**）以及边界框回归损失（**GIoU** **Loss**）的样本权重中，驱动两项任务共同收敛到相同的最优锚点。

在 **MS** **COCO** 测试集上，采用 **ResNeXt-101-DCN** 骨干的 **TOOD** 在单模型单尺度测试下取得 $51.1\%$ **AP**，在参数量与计算开销更低的情况下，大幅超越同期的 **ATSS**、**GFL** 与 **PAA**。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-065-tood.png)


<a id="section-2-3-2"></a>

### 2.3.2 基于关键点的检测器

**基于关键点的检测器**借鉴了姿态估计的思想，将矩形边界框转化为若干特定几何点或语义点集的定位任务。典型的代表方案包括通过热图检测目标的左上角和右下角，或者直接定位物体的中心极值点并同步回归目标的宽和高。

<a id="method-cornernet"></a>
### ⚪ **CornerNet**：角点配对检测与角点池化机制
- **paper**：[**CornerNet: Detecting Objects as Paired Keypoints**](https://arxiv.org/abs/1808.01244) (*ECCV 2018*)

**CornerNet** 将矩形框检测重构为成对关键点定位任务（左上角点与右下角点），彻底摒弃了锚框设计。模型以沙漏网络（**Hourglass-104**）为骨干，核心包含三项关键机制：
1. **角点池化（Corner Pooling）**：目标角点多位于物体外部边缘，局部缺乏直观的视觉证据。角点池化层通过水平向右与垂直向下（针对左上角点）分别执行最大池化并相加，将目标的最上沿和最左沿边界特征显式汇聚至角点位置。
2. **热图定位与惩罚衰减（Heatmaps & Offsets）**：分别预测所有类别的左上与右下角点热图。训练时在真值角点周围构建基于目标尺寸的高斯衰减圆域（保证圈内点重组框的 **IoU** $\ge 0.3$），并以变体 **Focal** **Loss** 降低该邻域负样本的惩罚损失；同时输出亚像素偏移量（**Offsets**）弥补特征下采样带来的量化精度损失。
3. **关联嵌入分组（Associative Embedding）**：为每个候选角点预测一维嵌入向量，通过拉力损失（**Pull** **Loss**）使同一目标的一对角点嵌入距离最小化，利用推力损失（**Push** **Loss**）拉开不同目标的角点嵌入距离，无需额外复杂的区域分类即可完成角点高效配对。

在 **MS** **COCO** 基准测试中，**CornerNet** 在多尺度测试下达到 $42.2\%$ **AP**，在当时刷新了单阶段目标检测的新纪录。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-028-64c0da39.jpg)

<a id="method-centernet"></a>
### ⚪ **CenterNet**：目标即中心点与无 **NMS** 极简关键点检测
- **paper**：[**Objects as Points**](https://arxiv.org/abs/1904.07850) (*arXiv1904*)

**CenterNet** 将目标检测视作纯粹的标准关键点估计任务，将每一个目标抽象为其边界框的唯一**几何中心点（Center Point）**。模型采用全卷积编码-解码架构（如 **DLA-34** 或 **Hourglass-104**），整体流程包含三个核心组件：
1. **中心点热图（Keypoint Heatmap）**：输出 $C$ 个类别的低分辨率热图（步长 $R=4$）。训练时以真实框中心为基准生成尺寸自适应的高斯核（**Gaussian** **Kernel**）软标签，并利用惩罚缩减的 **Focal** **Loss** 进行监督。
2. **中心偏移与尺寸回归（Offset & Size Regression）**：为克服特征图下采样引入的离散化量化误差，模型并行预测所有类别共享的 2 维亚像素局部偏移量；同时在中心点位置直接利用 **L1** 损失回归目标框在原图空间的绝对宽和高。
3. **极简推理与天然无 NMS 属性（NMS-free）**：在推理阶段，直接通过 $3\times3$ 最大池化提取热图中的局部峰值，并结合对应位置的偏移与尺寸预测直接解码出矩形框。整个流程完全免去了传统检测器繁琐耗时的 **IoU** 与 **NMS** 后处理，实现端到端可微。

该框架具有极高的通用性，只需在中心点并行增加输出分支，即可无缝扩展至 **3D** 目标检测（回归深度、三维尺寸与朝向）以及多人体姿态估计（回归人体关节点偏移）。在 **MS** **COCO** 基准上，采用 **DLA-34** 骨干的 **CenterNet** 达到 $37.4\%$ **AP** 并拥有 52 **FPS** 的实时性能，采用 **Hourglass-104** 时可达 $45.1\%$ **AP**。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-029-64c38230.jpg)

<a id="method-extremenet"></a>
### ⚪ **ExtremeNet**：极值点检测与几何中心点匹配的自底向上目标检测
- **paper**：[**Bottom-up** **Object** **Detection** **by** **Grouping** **Extreme** **and** **Center** **Points**](https://arxiv.org/abs/1901.08043) (*CVPR 2019*)

**ExtremeNet** 提出了一种完全基于实体表面外观特征的自底向上（**Bottom-up**）检测范式，将目标检测解构为定位物体的四个方向极值点（最上、最左、最下、最右，**Extreme** **Points**）与一个几何中心点（**Center** **Point**）。

模型以 **Hourglass-104** 为骨干，核心流程包括：
1. **多关键点热图与边缘聚合（Heatmaps & Edge Aggregation）**：为每个类别预测四张极值点热图与一张中心点热图，并预测亚像素坐标偏移量。针对水平或垂直物体边缘容易产生平坦、弥散响应的问题，设计边缘聚合（**Edge** **Aggregation**）算法，沿边缘方向聚合局部极值得分，显著强化边界响应峰值。
2. **纯几何中心分组（Center Grouping）**：算法在四个极值点热图上提取候选峰值并进行组合，直接计算候选矩形框的几何中心坐标，仅当该位置在中心热图上有高响应值时才判定为有效检测框。
3. **重影抑制与八边形实例拓展（Ghost Box Suppression & Octagonal Mask）**：针对同类紧密排列物体容易跨目标组合生成虚假大框的缺陷，引入针对内含多框异常的重影框抑制（**Ghost** **Box** **Suppression**）后处理；同时，检测出的四个极值点可直接延展相连生成粗粒度八边形掩码（**Octagonal** **Mask**），或无缝作为提示点引导 **DEXTR** 算法生成精准的实例分割掩码。

在 **MS** **COCO** **test-dev** 基准上，**ExtremeNet** 多尺度测试取得了 $43.7\%$ **AP**。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-066-extremenet.png)


<a id="method-reppoints"></a>
### ⚪ **RepPoints**：自适应可学习点集表征与纯无锚框精细检测
- **paper**：[**RepPoints: Point Set Representation for Object Detection**](https://arxiv.org/abs/1904.11490) (*ICCV 2019*)

传统的矩形边界框（**Bounding** **Box**）在建模物体时过于粗糙，难以紧密贴合目标的非刚性形变与姿态，并在特征提取时不可避免地引入大量背景噪声。**RepPoints** 摒弃了刚性矩形框表征，提出了一种自适应离散点集表征（默认 9 个采样点），以端到端自顶向下的方式联合建模目标的细粒度几何空间与语义关键特征。该方法依托 **RPDet** 检测器，核心机制包含：
1. **点集几何建模与可微外接转换（RepPoints & Pseudo Box）**：将传统目标表征重构为一组空间分布灵活的代表性点集。为适配现有目标检测的矩形真实框标注与评估协议，设计了完全可微的转换函数（如极值 **Min-Max** 操作或统计二阶矩 **Moment-based** 映射），将离散点集映射为外接伪矩形框以计算平滑 **L1** 定位损失。
2. **定位与识别双重弱监督驱动**：点集的学习过程由外接伪框的几何定位损失与后续分类分支的特征识别梯度共同驱动。在无需额外掩码逐像素监督的情况下，该点集能自发收敛至物体的外边缘极值点与富含判别力的关键语义部位。
3. **基于可变形卷积（DCN）的纯无锚框架（RPDet）**：网络在 **FPN** 各尺度上仅以目标中心点作为初始假设，经两级连续偏移回归逐步细化点集分布；分类子网直接采用可变形卷积（**Deformable** **Convolution**），复用定位子网生成的自适应采样点位置进行精确特征提取，彻底消除了手工设定先验锚框与粗糙的 **RoIAlign** 矩形池化操作。

在 **MS** **COCO** **test-dev** 基准测试中，采用 **ResNet-101-DCN** 骨干的 **RepPoints** 在多尺度测试下达到 $46.5\%$ **AP**（$\text{AP}_{50}$ 达到 $67.4\%$）。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-030-6534a6f7.jpg)

<a id="section-2-4"></a>
## 2.4 基于Transformer的目标检测器

基于 **Transformer** 的目标检测器将目标检测任务重塑为端到端的**直接集合预测（Direct Set Prediction）**问题。这类方法通过维护一组可学习的“目标查询”（**Object Queries**）在解码器中自顶向下检索目标表征，并引入二分图匹配（匈牙利算法）实现一对一的正负样本分配。

<a id="method-detr"></a>
### ⚪ **DETR**：基于 **Transformer** 与二分图匹配的端到端直接集合预测
- **paper**：[**End-to-End Object Detection with Transformers**](https://arxiv.org/abs/2005.12872) (*ECCV 2020*)

**DETR**（**DEtection** **TRansformer**）将检测器重塑为全流程端到端可微的**直接集合预测（Direct** **Set** **Prediction）**任务，由卷积骨干、**Transformer Encoder-Decoder**和共享前馈预测头组成。编码器建模全局图像特征，固定数量的可学习对象查询经解码器交叉注意力读取目标信息，每个查询输出一个类别（含“无对象”）和归一化边界框。
1. **全局上下文编码（Transformer** **Encoder）**：由 **CNN** 骨干网络提取图像特征并降维展开为一维序列，融入二维空间位置编码后送入编码器；依托多头自注意力机制捕捉全图长距离依赖，解耦不同实例的全局特征响应。
2. **并行目标查询与解码（Object** **Queries** **&** **Parallel** **Decoding）**：解码器并行输入一组预设数量（如 $N=100$）的可学习嵌入向量作为目标查询（**Object** **Queries**），通过层叠的自注意力和交叉注意力机制协同检索实例信息，最后交由共享前馈网络直接输出各槽位的归一化边界框参数与类别概率。
3. **二分图匹配损失（Bipartite** **Matching** **Loss）**：训练阶段利用匈牙利算法（**Hungarian** **Algorithm**）在预测集合与真实目标集合之间建立全局代价最小的一对一最优匹配，联合监督分类对数似然、**L1** 损失以及尺度无关的 **GIoU** **Loss**，未匹配的槽位则监督为无目标背景类（$\emptyset$）。

$$\hat\sigma=\mathop{\arg\min}_{\sigma\in\mathfrak S_N}\sum_i\left[-\hat p_{\sigma(i)}(c_i)+\lambda_1\lVert b_i-\hat b_{\sigma(i)}\rVert_1+\lambda_{giou}\mathcal L_{giou}\right]$$

在 **MS** **COCO** 基准上，**DETR** 取得了与高度优化的 **Faster** **R-CNN** 相当的综合性能，尤其在全局依赖显著的大目标检测（$\text{AP}_L$）及统一全景分割（**Panoptic** **Segmentation**）拓展中展现出显著优势。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-031-5eedb8e2.jpg)

<a id="method-deformable-detr"></a>
### ⚪ **Deformable DETR**：端到端目标检测的可变形Transformer
- **paper**：[**Deformable DETR: Deformable Transformers for End-to-End Object Detection**](https://arxiv.org/abs/2010.04159) (*ICLR 2021*)

**Deformable DETR**注意到**DETR**收敛慢的原因是注意力对全部空间位置的全局遍历：它把交叉注意力替换为多尺度可变形注意力，让每个查询只围绕参考点在每个尺度采样少量位置：

$$\operatorname{DeformAttn}(z_q,p_q,x)=\sum_{m=1}^{M}W_m\sum_{k=1}^{K}A_{mqk}\,W'_m x(p_q+\Delta p_{mqk})$$

其中$z_q$为查询特征，$p_q$为二维参考点，采样偏移$\Delta p_{mqk}$与归一化权重$A_{mqk}$均由$z_q$经线性投影直接预测；默认$M=8$个注意力头、每个头在每个特征层采$K=4$个点。多尺度特征取自**ResNet**的$C_3\sim C_5$并追加一层下采样（总步长$8/16/32/64$）。

解码器进一步利用参考点做逐层迭代框细化：每层查询以参考点为条件，由前一层输出的框更新参考点（梯度截断以稳定训练），逐层收敛到精确位置。两阶段变体先以轻量预测为编码器的每个特征位置打分，取置信度最高的候选作为区域提议，直接作为解码查询。

以上设计使其只需**DETR**约十分之一的训练轮数（$50$轮）即达到相当精度：**ResNet-50**下$43.8$ **AP**，配合迭代框细化达$45.4$ **AP**，两阶段变体达$46.2$ **AP**；两阶段**ResNet-101**达$48.7$ **AP**，配合**ResNeXt-101+DCN**达$50.1$ **AP**。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-032-6535e122.jpg)

<a id="method-conditional-detr"></a>
### ⚪ **Conditional** **DETR**：条件空间查询与内容-位置解耦交叉注意力
- **paper**：[**Conditional** **DETR** **for** **Fast** **Training** **Convergence**](https://arxiv.org/abs/2108.06152) (*ICCV 2021*)

针对原始 **DETR** 中内容查询与位置查询简单相加导致注意力混杂、高度依赖高质量内容嵌入而引发训练收敛极慢（需 500 **epochs**）的问题，**Conditional** **DETR** 提出了一种条件交叉注意力机制（**Conditional** **Cross-Attention**），在保持全局稠密注意力架构的同时大幅加速训练收敛：

1. **内容与空间解耦注意力（Decoupled** **Attention）**：打破原始 **DETR** 中 $(c_q + p_q)^\top (c_k + p_k)$ 的混合点积方式，改为将内容与空间部分分别拼接，使注意力权重严格拆解为独立的内容点积项 $c_q^\top c_k$ 与空间点积项 $p_q^\top p_k$，彻底解耦语义匹配与几何定位。
2. **条件空间查询生成（Conditional** **Spatial** **Query）**：根据未归一化参考点（**Reference** **Point**）坐标的正弦位置嵌入，结合前一层解码器输出通过前馈网络预测得到的对角变换矩阵，以逐元素相乘动态生成条件空间查询 $p_q$，精准表征目标边界相对于参考点的空间位移与尺度缩放。
3. **多头边缘感知带（Multi-head** **Extremity** **Localization）**：在条件空间位置约束下，解码器的多个注意力头能够自主分工，分别聚焦于目标外接框的四个极值边缘带（上下左右边界）或物体内部判别区域，缩小了定位特征的搜索范围，有效减轻了内容嵌入的优化负担。

在 **MS** **COCO** 基准上，**Conditional** **DETR** 在常规骨干网络 **R50** / **R101** 上实现了 6.7 倍的收敛加速，在 **DC5** 骨干上更取得高达 10 倍的训练加速（仅需 50 **epochs** 即逼近甚至超越原始 **DETR** 500 **epochs** 的 **AP** 表现）。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-070-cdetr.png)

<a id="method-dab-detr"></a>
### ⚪ **DAB-DETR**：动态先验锚框作为查询与尺度调制交叉注意力
- **paper**：[**DAB-DETR: Dynamic Anchor Boxes are Better Queries for DETR**](https://arxiv.org/abs/2201.12329) (*ICLR 2022*)

针对 **DETR** 中可学习查询向量（**Queries**）缺乏明确物理含义导致交叉注意力弥散、收敛极慢（需 500 **epochs**），以及后续变体多局限于 2**D** 坐标而忽略尺度信息的缺陷，**DAB-DETR** 提出了以**动态锚框（Dynamic Anchor Boxes）**作为查询表征的范式：

1. **4D 锚框显式查询构建（4D Anchor Box Queries）**：将解码器的位置查询直接显式定义为 4 维边界框坐标 $(x, y, w, h)$。中心点 $(x, y)$ 与尺度 $(w, h)$ 经正弦位置编码映射后生成显式位置查询向量，与解码器特征内容查询在自注意力与交叉注意力中协同作用。
2. **高宽调制交叉注意力（Width & Height-Modulated Attention）**：传统注意力隐式假设各向同性的固定高斯先验，而 **DAB-DETR** 在计算位置注意力相似度时，使用锚框的相对宽度与高度分别除以横纵轴坐标分量，将注意力先验自适应拉伸为椭圆分布，等效于在 **Transformer** 内部以级联方式执行逐层的“软性 **RoI Pooling**”。
3. **逐层级联动态更新（Layer-by-layer Dynamic Update）与温度调节（Temperature Tuning）**：每层解码器预测相对坐标偏移量 $(\Delta x, \Delta y, \Delta w, \Delta h)$，以自顶向下级联递进的方式直接更新下一层的锚框几何参数；同时将正弦编码的温度超参数从常用于离散序列的 10000 重新调节为 $T=20$，使其更适应区间为 $[0, 1]$ 的连续视觉坐标。

在 **MS** **COCO** 基准上，**DAB-DETR**（基于 **ResNet50-DC5** 骨干）仅训练 50 **epochs** 便达到 $45.7\%$ **AP**，在收敛速度与检测精度上均显著超越基线模型。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-067-dab-detr.png)

<a id="method-dn-detr"></a>
### ⚪ **DN-DETR**：查询去噪辅助训练与二分图匹配稳定性优化
- **paper**：[**DN-DETR: Accelerate DETR Training by Introducing Query DeNoising**](https://arxiv.org/abs/2203.01305) (*CVPR 2022*)

针对 **DETR** 类模型因二分图匹配（**Hungarian** **Matching**）不稳定而导致早期训练优化目标反复摇摆、收敛极慢的核心痛点，**DN-DETR**（**DeNoising** **DETR**）首次将去噪训练思想引入 **Transformer** 检测架构，提出了一套即插即用的端到端辅助去噪范式：

1. **显式查询去噪任务（Query** **DeNoising）**：在解码器输入阶段，除保留原本学习常规检测的匹配查询（**Matching** **Queries**）外，额外引入数组对真实目标添加微小扰动构造而成的去噪查询（**Denoising** **Queries**）。去噪维度涵盖边界框中心点漂移与宽高尺度缩放（**Box** **Denoising**），以及随机类别翻转（**Label** **Denoising**）。
2. **绕过二分图匹配捷径（Bypassing** **Bipartite** **Matching）**：去噪查询拥有天然唯一明确的监督目标（直接回归重建未加噪的原始 **GT** 几何与类别），无需参与离散二分图匹配分配，作为易学习的平滑优化路径显著加速了模型对局部相对偏移特征的感知收敛。
3. **注意力掩码隔离机制（Attention** **Mask）**：在解码器自注意力层中精细设计掩码矩阵，严格单向阻断正常匹配查询感知去噪查询的信息通路，并完全隔绝不同去噪组之间的特征可见性，杜绝信息泄露；该去噪分支仅在训练期参与反向传播，推理阶段直接剔除，带来完全零额外延迟的推理开销。

在 **MS** **COCO** 基准上，**DN-DETR** 仅用基线模型 $50\%$ 的训练周期（**epochs**）即可达到相当精度，在标准 **1x**（12 **epochs**）短周期调度下大幅超越同类模型。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-068-dn-detr.png)

<a id="method-dino"></a>
### ⚪ **DINO**：对比去噪训练、混合查询选择与双重向前看机制
- **paper**：[**DINO: DETR with Improved DeNoising Anchor Boxes for End-to-End Object Detection**](https://arxiv.org/abs/2203.03605) (*ICLR 2023*)

**DINO**（**DETR** **with** **Improved** **deNoising** **anchOr** **boxes**）通过对查询去噪、查询初始化和边界框回归更新机制进行改进，首次使端到端 **Transformer** 检测架构全面超越了传统高度优化的经典卷积检测器，其核心贡献包括三项关键设计：

1. **对比去噪训练（Contrastive** **DeNoising** **Training**, **CDN**）**：在 **DN-DETR** 的基础上进一步构建正负去噪样本对。对真实目标添加双重尺度扰动，将邻近 **GT** 的小噪声锚框作为正样本执行重建任务，而在内外同心区间内引入距离稍远的硬负样本并要求网络预测为“无目标（**no** **object**）”，从根本上抑制了邻近假阳性锚框引起的重复误检。
2. **混合查询选择（Mixed** **Query** **Selection**）**：针对 **Deformable** **DETR** 中直接使用编码器特征初始化内容查询容易引入模糊歧义的问题，**DINO** 仅利用编码器末层筛选出的 **Top-K** 高置信度位置特征来初始化解码器的 4**D** 动态位置先验（**Positional** **Queries**），而将内容查询（**Content** **Queries**）保留为可学习参数，促使首层解码器更加纯粹地聚焦于空间先验检索。
3. **双重向前看机制（Look** **Forward** **Twice**, **LFT**）**：打破传统逐层回归中隔断梯度的单向迭代限制，使第 $i$ 层的预测参数同时接受第 $i$ 层和第 $i+1$ 层的多阶段回归损失联合反向传播更新，利用更深层优化后的几何信息反哺校准前浅层的位置估计。

在 **MS** **COCO** 基准上，采用 **ResNet-50** 骨干的 **DINO** 仅经 12 **epochs** 训练即达 $49.4\%$ **AP**，在 36 **epochs** 下取得 $51.2\%$ **AP**；依托大规模预训练和大尺寸 **Swin-L** 骨干更创下了 $63.3\%$ **AP** 的榜首纪录。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-069-dino.png)


<a id="method-h-detr"></a>
### ⚪ **H-DETR**：混合匹配机制与一对多辅助训练加速
- **paper**：[**DETRs** **with** **Hybrid** **Matching**](https://arxiv.org/abs/2207.13080) (*CVPR 2023*)

传统 **DETR** 所依赖的严格一对一二分图匹配（**One-to-One** **Matching**）虽赋予了模型免 **NMS**（非极大值抑制）的端到端优势，但导致单张图像中仅有极少数查询（**Queries**）能被分配为正样本（绝大多数查询被划为背景 $\emptyset$ 仅接受分类损失），致使正样本训练效率低、定位监督严重匮乏。**H-DETR** 提出了一种极为简洁通用的混合匹配（**Hybrid** **Matching**）训练范式：

1. **双分支混合训练架构（Hybrid** **Branch** **Scheme）**：在解码器中并行维护主干一对一匹配分支与辅助一对多匹配分支（**One-to-Many** **Branch**）。辅助分支将真实目标（**GT**）重复复制 $K$ 次，使得大量辅助查询均能匹配到正样本并接受密集的边界框回归损失，显著改善了特征提取与定位梯度的回传质量。
2. **注意力隔离掩码（Masked** **Self-Attention）**：在解码器自注意力模块中施加注意力掩码，严格阻断一对一分支与一对多辅助分支之间的相互感知，杜绝信息泄露与特征污染。
3. **零推理开销与端到端保持（Zero** **Inference** **Overhead）**：辅助分支仅在训练阶段参与梯度反向传播，测试推理时被完全剔除，仅保留原生的一对一分支进行前向预测，在不引入 **NMS** 的前提下保持了完全一致的推理速度（**FPS**）与计算量（**FLOPs**）。

在 **MS** **COCO** 目标检测基准上，**H-Deformable-DETR**（**ResNet-50**）在标准 12 **epochs** 下取得 $48.7\%$ **AP**（相比基线大幅提升 $+1.7\%$ **AP**），采用 **Swin-L** 时达到 $59.4\%$ **AP**；该机制同时成功推广至 **3D** 目标检测（**PETRv2**）、人体姿态估计（**PETR**）及多目标跟踪（**TransTrack**）等广泛的 **Transformer** 视觉下游任务。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-071-hdetr.png)

<a id="method-co-detr"></a>
### ⚪ **Co-DETR**：协同混合分配训练与定制化正样本查询生成
- **paper**：[**DETRs** **with** **Collaborative** **Hybrid** **Assignments** **Training**](https://arxiv.org/abs/2211.12860) (*ICCV 2023*)

针对 **DETR** 系列中严格的一对一匹配（**One-to-One** **Matching**）导致解码器正样本极少、反向传播给编码器的监督信号极度稀疏，从而严重损害特征判别力的缺陷，**Co-DETR** 提出了一种创新的协同混合分配训练机制，借助经典的一对多（**One-to-Many**）标签分配范式协同优化端到端检测架构：

1. **多辅助头协同特征学习（Collaborative** **Auxiliary** **Heads）**：在 **Transformer** 编码器输出端接入多个轻量级并行辅助检测头（如 **ATSS**、**Faster** **R-CNN**、**FCOS** 等），利用成熟的一对多标签分配策略，在多尺度特征图上施加高密度的监督信号，迫使编码器学习区分度更高的前背景表征（大幅提升 **IoF-IoB** 判别分数）。
2. **定制化正样本查询（Customized** **Positive** **Queries）**：提取各辅助头在分配中判定的正样本空间坐标与对应特征，将其编码为多组独立的定制化正样本查询输入解码器，绕过离散二分图匹配直接计算回归与分类损失，显著增强了解码器交叉注意力学习正样本的充分性与稳定性。
3. **完全无害的零推理开销（Zero** **Inference** **Overhead）**：所有辅助头与定制正样本查询分支仅在训练期辅助反向传播，在推理时被彻底丢弃，在完全不增加模型参数量、计算开销且无需手工 **NMS**（非极大值抑制）的前提下保持纯粹的端到端特性。

在 **MS** **COCO** 基准上，**Co-DETR** 为基线 **Deformable-DETR** 带来高达 $+5.8\%$ **AP**（12 **epochs**）的性能飞跃，使 **DINO-Deformable-DETR**（**Swin-L**）提升至 $59.5\%$ **AP**；结合 **ViT-L** 骨干（**EVA-02** 预训练），在 **COCO** **test-dev** 斩获 $66.0\%$ **AP**、**LVIS** **val** 达 $67.9\%$ **AP**。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-072-codetr.png)


<a id="method-rt-detr"></a>
### ⚪ **RT-DETR**：高效混合编码器与最小不确定性查询选择
- **paper**：[**DETRs** **Beat** **YOLOs** **on** **Real-time** **Object** **Detection**](https://arxiv.org/abs/2304.08069) (*CVPR 2024*)

长期以来，实时目标检测领域被基于卷积神经网络（**CNN**）的 **YOLO** 系列主导，但这类方法严重受限于非极大值抑制（**NMS**）后处理引入的计算延迟与超参数不稳定性；而传统 **DETR** 类模型受困于极高的计算复杂度，难以落地于实时工业场景。**RT-DETR**（**Real-Time** **DEtection** **TRansformer**）作为业界首个实时端到端目标检测器，系统性突破了这一速度与精度的两难瓶颈：

1. **高效混合编码器（Efficient** **Hybrid** **Encoder）**：分析发现多尺度自注意力机制是限制 **DETR** 编码器吞吐量的主要元凶。**RT-DETR** 仅在高语义层级 $S_5$ 上使用基于注意力的尺度内特征交互（**Attention-based** **Intra-scale** **Feature** **Interaction**, **AIFI**），并在各层级间采用基于结构重参数化（**RepConv** / **RepBlocks**）的轻量卷积进行尺度间跨层特征融合（**CNN-based** **Cross-scale** **Feature** **Fusion**, **CCFF**），大幅削减特征计算冗余。
2. **最小不确定性查询选择（Uncertainty-minimal** **Query** **Selection）**：针对现有查询初始化仅依靠分类置信度挑选特征，极易引入定位质量极差的低质量候选点的问题，该方法在特征选取中引入认识不确定性度量（**Epistemic** **Uncertainty**），显式联合优化分类分布与定位分布的一致性，确保筛选出的高质量查询兼具精确语义与精准坐标先验。
3. **免重训的灵活推理调速（Flexible** **Speed** **Tuning）**：依托多层解码器架构设计，可在不重新训练网络的前提下，根据实际边缘端或服务器部署环境的算力约束，动态选择前向推理的解码器层数，实现端到端延迟与精度的平滑切换。

在 **MS** **COCO** 基准上，采用 **ResNet-50** 骨干的 **RT-DETR-R50** 达到 $53.1\%$ **AP**，在 **T4** **GPU**（**TensorRT** **FP16**）上推理速度达 108 **FPS**，精度超越 **DINO-R50** 达 $+2.2\%$ **AP** 且推理速度快约 21 倍，并在速度与精度的综合权衡上全面压制同等算力下的先进 **YOLO**（如 **YOLOv8**）。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-073-rtdetr.png)

<a id="section-2-5"></a>
## 2.5 其他目标检测器

<a id="method-hierarchical-rl-det"></a>
### ⚪ **Hierarchical** **Object** **Detection**：基于深度强化学习的分层缩放主动目标检测
- **paper**：[**Hierarchical** **Object** **Detection** **with** **Deep** **Reinforcement** **Learning**](https://arxiv.org/abs/1611.03718) (*NIPS* 2016)

针对传统检测器穷举稠密候选窗口带来的冗余开销，该研究借鉴人类视觉注视机制，将目标检测抽象为智能体（**Agent**）在视觉环境中自顶向下层级寻物的马尔可夫决策过程（**Markov** **Decision** **Process**, **MDP**），提出了一种基于强化学习的主动分层搜索检测框架：

1. **马尔可夫决策建模与记忆强化（MDP** **&** **DQN）**：系统状态由当前窗口的视觉表征与记录过去 4 步历史动作的 24 维记忆向量（**Memory** **Vector**）拼接而成，依托深度 **Q** 网络（**Deep** **Q-Network**, **DQN**）近似最优策略；设计以真实标注框的交并比（**Intersection** **Over** **Union**, **IoU**）增量为导向的奖励函数，引导网络在不确定性环境下序列决策。
2. **多尺度层级动作空间（Hierarchical** **Action** **Space）**：智能体在预设的空间金字塔结构中探索，动作空间包含 5 种层级缩放移动（分别聚焦于当前窗口的四个象限子区域以及中央重叠对焦区域，采用 **Overlapping** 覆盖策略避免边界截断漏检）以及 1 种触发停止的终止动作（**Terminal** **Action**），在几步离散跳跃中快速收敛至物体边缘。
3. **针对缩放区域的高分辨率独立表征（Image-Zooms）**：由于强化学习策略具有极高的注视稀疏性（平均仅需探索不到 3 个局部候选区域即可命中目标），该方法打破了传统检测共享卷积特征并依赖 **RoI** **Pooling** 导致空间分辨率损失的固有范式，直接对智能体每次缩放访问的局部原图区域独立送入 **VGG-16** 抽取高分辨率特征，显著减轻了分辨率退化对小物体辨识的干扰。

在 **PASCAL** **VOC** 实验表明，该方法证明了主动视觉搜索（**Active** **Search**）在目标定位中的可行性，以极少的动态提议框实现了对感兴趣目标的高效分层逼近。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-075-hod.png)

<a id="method-pix2seq"></a>
### ⚪ **Pix2Seq**：基于语言建模范式与离散词元自回归生成的目标检测
- **paper**：[**PIX2SEQ: A LANGUAGE MODELING FRAMEWORK FOR OBJECT DETECTION**](https://arxiv.org/abs/2109.10852) (*ICLR* 2022)

**Pix2Seq**将目标检测任务重构为以图像像素为条件的自回归语言建模（**Language** **Modeling**）任务：

1. **坐标量化与描述序列化（Quantization & Serialization）**：将物体连续坐标 $[y_{\min}, x_{\min}, y_{\max}, x_{\max}]$ 均匀离散化映射为特定区间的整数词元（**Tokens**，如划分为 1000 或 2000 个 **bins**），与离散类别标签 $c$ 拼接为五元组词元序列 $[y_{\min}, x_{\min}, y_{\max}, x_{\max}, c]$，并以终止符 **EOS** 结尾；通过多目标随机排列策略拼接全图目标，将空间几何检测转化为“文本读取”问题。
2. **通用编码器-解码器架构（Encoder-Decoder Architecture）**：采用标准视觉编码器（如 **ResNet** 或 **ViT**）感知全图特征，配合标准的自回归因果 **Transformer** 解码器，以标准的最大似然与 **Softmax** 交叉熵损失逐字生成检测序列。
3. **序列数据增强机制（Sequence** **Augmentation）**：针对自回归解码过早生成 **EOS** 导致漏检的问题，训练时在输入序列末端注入合成噪声框，并监督模型将其分类为特殊的“噪声”类别（**noise**），引导模型学会鉴别并剔除虚假/重复预测，从而在推理阶段可大幅推迟 **EOS** 截断以显著提升召回率。

在 **MS** **COCO** 基准上，无需任何检测专用归纳偏置的 **Pix2Seq**（**ResNet-50**）从零训练达到 $43.0\%$ **AP**，在 **Objects365** 预训练并迁移至 **ViT-L** 时达到 $50.0\%$ **AP**。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-074-pix2seq.png)


<a id="method-diffusiondet"></a>
### ⚪ **DiffusionDet**：从随机噪声框到目标框的去噪扩散概率检测范式
- **paper**：[**DiffusionDet: Diffusion Model for Object Detection**](https://arxiv.org/abs/2211.09788) (*ICCV* 2023)

**DiffusionDet** 将目标检测重构为一个从噪声到包围框的生成式去噪扩散（**Denoising** **Diffusion**）过程：

1. **前向加噪与逆向条件反演（Forward & Reverse Diffusion）**：在训练期，将真实目标边界框（**GT** **Boxes**）按方差调度逐步添加不同时间步长的高斯噪声，迫使检测解码器以图像特征为条件学习反向预测无噪声真实框的逆演过程；推理期直接以从纯高斯分布随机采样的边界框为起点（**Noise-to-Box**），通过 **DDIM** 采样算法逐步去噪收敛出高质量的目标坐标与类别。
2. **候选框数量解耦与动态评估（Dynamic Boxes & Iterative Evaluation）**：模型彻底解耦了训练与测试阶段的候选框数量约束，支持以固定数量（如 300 框）完成训练，而在推理时根据场景复杂度动态增减评估候选框数量（如扩展至 1000 或 2000 框）；同时无需重训网络，仅复用检测头增加采样去噪迭代步数即可持续提升检测精度。
3. **预测框焕新机制（Box Renewal）**：针对多步采样过程中远离目标区域的漂移框与低置信度噪点，设计过滤与替换策略，动态将其丢弃并重新注入新的随机高斯候选框，保证跨步迭代的数据分布始终与训练期的扩散加噪分布保持一致。

在 **MS** **COCO** 基准上，采用 **ResNet-50** 骨干的 **DiffusionDet** 单步采样即取得 45.8% **AP**，增加采样步数与框数可进一步攀升至 46.8% **AP**；在密集人群数据集 **CrowdHuman** 上的零样本迁移中取得超 5.0% **AP** 的显著增益。

![](https://pub-c304ca0128b34bff97119b39961bc4f0.r2.dev/dl-objdet-076-diffusiondet.png)
