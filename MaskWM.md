# MaskWM

在 LeWM 的 ViT 前加入单帧 Patch 选择器。用低秩背景约束帮助模型发现跨样本变化的区域，同时让动力学预测误差参与决定保留哪些 Patch。

## 视觉前端

输入为 224×224 RGB 图像。保留 [Takeda & Sakai (2024)](https://doi.org/10.1016/j.cviu.2024.103939) 的完整 Dual-frame U-Net 残差预测路径，在解码器最后一层共享特征上并联两个输出头。

| 分支 | 输出 | 用途 |
|---|---|---|
| Residual Head | 224×224×3 有符号残差 R | 仅训练时估计背景 |
| Mask Head | 16×16 个 logits | 用卷积核和步幅均为 14 的卷积对齐 ViT 网格，每个 Patch 独立决定是否保留 |

## 训练

将二值 Mask M（1 表示保留）按原网格展开到像素级，记为 M↑。仅允许选中区域的残差修正原图 X，得到背景估计：

$$
B = X - M^{\uparrow} \odot R
$$

将不同轨迹的背景图逐张展平并按行堆叠成矩阵。最小化该矩阵的核范数，鼓励背景具有低秩结构。面积损失按单张图的保留比例计算，仅惩罚超过预算的部分，为动力学需要的上下文留出空间。

$$
L = L_{\mathrm{LeWM}} + \lambda_{bg}\|B_{\mathrm{batch}}\|_* +
\lambda_{area}\,\mathbb E_i[\max(0,\mathrm{mean}(M_i)-\rho)^2]
$$

保留 LeWM 的预测损失和 SIGReg。Mask 前向使用二值决策，反向通过 STE 传递梯度。训练时在每层注意力中用可微门控屏蔽未选中的 Key/Value，始终保留 CLS，使预测误差能更新 Mask Head。仅用布尔索引选取 Token 会切断这条梯度路径。

## 编码与推理

ViT 接收选中区域的**原图 Patch**。按原始 16×16 网格索引取位置编码，筛选后不重新编号。推理时运行共享 U-Net 和 Mask Head，跳过 Residual Head，实际移除未选中的 Token。

当前观测和目标观测各自编码，目标不变时可缓存其 latent。后续沿用 LeWM 的 latent 接口、动作条件预测器和规划流程。中间 rollout 无需运行 U-Net 或 ViT。
