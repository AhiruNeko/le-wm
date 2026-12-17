# MaskWM

在 le-wm 根目录运行。脚本使用 Conda lewm，默认数据根目录为 ../pusht，支持 STABLEWM_HOME 覆盖。训练和评估使用相同的 HDF5 文件。

```bash
bash maskwm/train_pusht.sh
bash maskwm/eval_pusht.sh
# 指定 checkpoint 时保留同目录 config.yaml
bash maskwm/eval_pusht.sh policy=/absolute/path/to/last.ckpt eval.num_eval=50
STABLEWM_HOME="$PWD/../tworooms" bash maskwm/train_pusht.sh data=tworoom
STABLEWM_HOME="$PWD/../tworooms" bash maskwm/eval_pusht.sh --config-name=tworoom
conda run -n lewm python -m maskwm.verify
```

评估默认选同任务最近更新的 train_*/last.ckpt。训练可传 resume=/absolute/path/to/last.ckpt，保持原配置。只加载可信检查点。默认单 GPU、bf16-mixed、batch 8、AdamW 余弦退火。训练帧跳须与评估 action_block 一致。沿用原版 rollout 的 history_size=3。修改任务请同步核对数据列、环境初始化方法和动作维度。

## 输出

maskwm/runs/<任务>/<阶段和时间>/ 下保存配置及结果，外网不可用时可离线运行。

- metrics.jsonl 每行记录一个批次。train 的 loss 含所有项，原版 fit/loss 只含预测和 SIGReg。val 走稀疏路径，不计算背景、残差和面积损失。
- split.pt 保存原数据索引。训练和验证不保存逐批 NPZ。保留源 HDF5，未复制整套图像。每 epoch 保存完整 Lightning 检查点，last.ckpt 为软链接。长训练请预留磁盘空间及文件数量配额。
- 训练和验证默认每轮各保存一张首批 PNG，最多四帧，不另存预览张量。评估保存前 12 次编码的示例，CEM 重复评分可能产生相同画面。
- 评估保存环境视频、samples.npz 的行号/轨迹/起始步、metrics.pt 原始返回值、结果文本与耗时。

## 实现说明

主干按 [Takeda & Sakai (2024) Figure 1](https://doi.org/10.1016/j.cviu.2024.103939) 的三尺度结构实现，c=16。各块采用两次 Conv3×3、BatchNorm、ReLU，池化为 MaxPool2×2。按图示符号先计算解码特征减池化特征，再用最近邻上采样并拼接对应的编码特征。1×1 卷积输出单通道有符号残差，同一张残差图广播到 RGB 三通道。旧版四尺度检查点无法直接加载。以原网格位置嵌入后的 token 为输入，训练逐层对 softmax 权重做 STE 门控再归一化，推理按保留数量分组。背景核范数用每个时间切片的 Gram 矩阵特征值计算，面积损失直接取所有帧的平均 Patch 保留率。默认 bg_weight=1e-5、residual_l1_lambda=0.0043、area_weight=0。观察 keep 是否长期为零或接近一。验证命令检查门控梯度和两种路径的 CLS 数值一致性。

## 配置目录

训练入口为 maskwm/config/train/lewm.yaml，任务、模型和启动器分别位于 data、model、launcher。评估入口为 maskwm/config/eval/{pusht,tworoom}.yaml，规划器和启动器分别位于 solver、launcher。配置独立于原版目录。

## 训练监控

在 lewm 环境中安装 wandb 和 tensorboard。本地验证版本分别为 0.29.0 和 2.22.0。默认启用两者，W&B 读取 WANDB_MODE，未设置时使用 offline。命令行 wandb.mode=offline 可强制离线。在线模式会上传指标、配置、预览图和运行元数据。

```bash
tensorboard --logdir maskwm/runs --host 127.0.0.1 --port 6006
# 在个人电脑上建立隧道，打开 http://localhost:6006
ssh -N -L 6006:127.0.0.1:6006 user@server
# 已登录 W&B 的在线训练
bash maskwm/train_pusht.sh wandb.mode=online
# 按需关闭任一面板
bash maskwm/train_pusht.sh wandb.enabled=false tensorboard.enabled=false
# 联网后同步指定的离线记录
wandb sync <run_dir>/wandb/offline-run-...
```

每个训练目录包含 tensorboard/ 和 wandb/。训练指标逐批写入，验证指标按样本数加权汇总。grad_interval 控制裁剪前梯度范数的记录间隔，preview_every_epochs 控制独立 PNG、W&B 预览及训练概率直方图的轮次间隔，从第一轮开始，设为 0 可关闭。训练图从左至右为原图、遮罩、实际扣除的残差（中灰为零）、估计背景。验证图只含原图和遮罩。

## 动力学监控

copy_loss 在与 pred_loss 相同的时间对上计算直接复制当前 latent 的 MSE。dyn_score = 1 − pred_loss / copy_loss，正值表示优于复制。两者仅由日志回调计算，不参与优化。metrics.jsonl 逐批记录，TensorBoard 和 W&B 使用 train/ 与 val/ 前缀。验证曲线先按样本数汇总两种误差再计算比值。copy_loss ≤ 1e-12 时记录 null 并跳过该分数的绘图。

TensorBoard 每个训练批次写入标量，刷新间隔为 1 秒。每轮第 1、11、21… 批在内存生成训练图，写入事件文件。tensorboard.image_every_batches=0 可关闭额外图像。独立 PNG、W&B 图片和验证图片默认每轮一次。网页刷新受 TensorBoard 服务与浏览器刷新设置影响。

## 残差稀疏约束

训练总损失为 LeWM loss + bg_weight × (bg_loss + residual_l1_lambda × residual_l1_loss) + area_weight × area_loss。对实际扣除的单通道残差 M↑ ⊙ R 取绝对值，按样本和像素求和，再按时间平均。广播到 RGB 前只计一次。0.0043 取自论文 Airport 的 L1 实验，仅作 PushT 初始值。批大小变化会影响两项的相对尺度。设 residual_l1_lambda=0 可关闭此项。JSONL 和两个面板记录 residual_l1_loss、weighted_residual_l1，面板加 train/ 前缀。
