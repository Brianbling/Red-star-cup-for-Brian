# 工作日志

## 2026-07-28

### Phase 0 — 环境搭建 [完成]
- 创建目录 `checkpoints/`、`CE-CSL/CE-CSL/keypoints/{train,dev,test}/`
- 验证依赖：torch 2.7.1+cu128 (GPU)、mediapipe 0.10.35、opencv 5.0.0、numpy 2.2.6、ultralytics 8.4.105
- 生成 `requirements.txt`
- 更新 CLAUDE.md

### Phase 1 — 关键点预处理 [完成]
- **API 变更**：MediaPipe 0.10.35 用 `mp.tasks.vision.HandLandmarker`（旧版 `mp.solutions.hands` 已移除）
  - `visibility` → `presence`，`detect_for_video(image, timestamp_ms)` 替代 `detect()`
  - 需单独下载 `.task` 模型文件（`models/hand_landmarker.task`，~7.6MB）
  - **clearcut 遥测问题**：VIDEO 模式每 ~100s 触发 Google 遥测超时（~45s/次，被墙），改为 IMAGE 模式（`detect()` 无时间戳）+ 全局复用单个 HandLandmarker，消除阻塞
  - IMAGE vs VIDEO 模式对比：检测一致性 99.5%，坐标差异 0.012，无遥测阻塞
  - 实测 ~63ms/帧 CPU，单进程全量 5988 视频约 19h
- 创建 `src/preprocess_keypoints.py`，支持断点续跑
- 输出格式：(T, 84) float32 → `CE-CSL/CE-CSL/keypoints/{split}/{video_id}.npy`
- **多进程重写**：`multiprocessing.Pool` + 每 worker 独立 HandLandmarker + `imap_unordered`。32 进程 16GB OOM → 8 进程安全
- **全量完成**：train 4972/4973 (缺 train-01418)，dev 515/515，test 500/500。合计 5987 .npy，~0.4 GB
- 清理冗余：删除 `mediapipe-master/`、`hagrid-master/`

### Phase 2/3 — 模型 + 训练 + 解码 [代码完成，待训练]
- **`src/build_vocab.py`**：从 CE-CSL CSV 构建词表 → `vocab.json`（3515 tokens）
- **`src/model.py`**：1D Conv(84→256, stride=2×2 级联, 总降采样 /4) + BiLSTM(256→512, 2层,双向) + Linear(→vocab_size) + LogSoftmax + blank_bias=5.32，~13.5M 参数（3515 词表，84d kp-only；660d raw visual 时 ~14.0M）
- **`src/dataset.py`**：KeypointDataset 读取 .npy + CSV 标签，collate_fn time-major pad
- **`src/train.py`**：CTC Loss + Adam + ReduceLROnPlateau + early stopping(patience=10) + WER 评估（复用 TFNet WER.py）
- **`src/decode.py`**：CTC 贪心解码（argmax → unique_consecutive → 去 blank）
- 所有模块导入、shape、解码流程验证通过

### 文档维护
- **目录结构**：所有项目代码迁入 `src/`，与第三方库和数据分离
- **ARCHITECTURE.md 修复**：坐标归一化分母"双肩宽度"→"手腕间距"（MediaPipe Hands 无肩膀点）
- git init + .gitignore + 首次 commit

### 2026-07-28 (晚)
- **Phase 1 进度**：train 1796/4972 (36.1%)，正常运行中
- 清理无关进程：Anaconda Navigator (pythonw.exe x2)
- **文档校正**：ARCHITECTURE.md 训练流程描述（独立实现非复用 TFNet）、IMPLEMENTATION.md 词表 3515（非~500-1000）、模型 ~13.5M（非~5M）

## 2026-07-29

- **训练计划明确化**：硬约束——先跑通 CE-CSL 6000 句 baseline WER，再碰 CSL-Daily。禁止并行开工
- **新增 reference/**：wenet、espnet、landmark-extraction、slt、slt_how2sign、k2 代码参考项目
- **INSPIRATION.md 大幅扩展**：从 8 条增至 23 条，覆盖 7 个来源。5 位 agent 完成交叉头脑风暴，生成 v1 优先级投票、共识/分歧报告、解码能力升级路线
- **CLAUDE.md 治理增强**：新增代码参考索引（模块→参考文件:行号映射）、Landmines 表、CSL-Daily 三步训练计划
- **文档修正**：CLAUDE.md 代码参考索引标注已完成模块（✓）、ARCHITECTURE.md 修正过时的 TFNet 复用清单（仅 WER.py）、时序模型描述（84维非42维、未复用 BiLSTM.py）
- **新增数据集**：SLR_Dataset（CSL-2015，25K 孤立词 + 100 句连续）、CSL-Daily（E:/，~20K 句，下载中）
- **Phase 1 完成**：train 4972/4973（缺 train-01418），dev 515/515，test 500/500，合计 5987 .npy，~0.4 GB
- **多进程性能**：单进程 ~19h → 8 进程 ~3h。32 进程 16GB OOM → 降至 8 进程后稳定。预处理总帧数约 45 万帧
- **CLAUDE.md 精简整合**：314 行 → ~180 行，删除与 IMPLEMENTATION.md 重复的材料清单/工作量表/时间估算
- **Phase 2 首次训练完成**：Epoch 1-15，early stopping 触发。Best WER 93.15%（Epoch 5），train loss 7.24→5.99，dev loss ~6.3-6.5 不动
  - **结论：baseline 未通过**。缺少坐标归一化（存的是原始像素坐标）+ batch_size=1 + 纯 CTC 贪心解码，模型未学到有效模式
  - **下一步**：坐标归一化（手腕参考点）+ NaN 替代零值（INSPIRATION #15），预处理重跑后再训

### 2026-07-29 — CTC Blank 坍塌诊断与修复（进行中）

#### 背景
P0 修复 + 手部归一化 + top-478 子词表后，训练 WER 始终 ~93-95%（等同随机）。
诊断确认根因：**CTC blank collapse**。

#### 根因：CTC Blank 坍塌
- 99.7% 帧 argmax=blank（训练后模型），初始化时仅 0.2%
- 仅 2 个 unique class/sample（blank + 1 个随机 token）
- 16.1% 样本 zero_pred（空输出）
- Loss 从 9.37→5.35 下降，但 WER 无改善——因为 `zero_infinity=True` 过滤了 inf batch
- **T/L = 68:1**（188 帧 → 3.5 token），blank 是 CTC 的压倒性最便宜路径

#### 已尝试策略（按时间序）

| # | 策略 | 关键参数 | 结果 | 结论 |
|---|------|---------|------|------|
| 1 | 暴露真 loss | `zero_infinity=False` | 发现大量 inf loss | `zero_infinity=True` 是毒药，掩盖了 blank 坍塌 |
| 2 | SR-CTC（CR-CTC 论文 App A.1）| 1D depthwise conv 平滑 + KL divergence，β=0.2 | sr_loss 初版为负值（-1.9） | KL 公式 bug：用了 `probs` 替代 `log_probs` |
| 3 | SR-CTC 修正版 | 修正 KL 公式：`DKL(smooth ‖ original)` | sr_loss=0.0124 vs ctc=6.27 | **KL 力差 ~500x**，完全挡不住 blank 坍塌 |
| 4 | Conv stride=2 降采样 | T 188→94，T/L 68→27 | 仍 blank 坍塌 | 降采样有帮助但单独不够 |
| 5 | Conv stride=4 降采样 | T 188→47，T/L 68→13 | 仍 blank 坍塌 | 结构上方向对，需配合其他手段 |
| 6 | FC bias 极端反 blank | blank bias=-4.0, others=-2.0 | **模型死锁**：11 epoch WER=100%，zero_pred=263/509 不变 | blank 被压太死，CTC 丢失分隔符能力，无对齐路径 |
| 7 | 撤回 bias + stride=2 + SR-CTC | 回到方案 3 | WER=97%，zero_pred=402/509 | 确认 SR-CTC 力不够 |
| 8 | stride=4 + blank penalty 20x | penalty=(blank_prob-0.85).clamp(min=1e-8)·20 | **被中断，未出结果** | — |

#### 关键教训

1. **SR-CTC 的 KL 力不够**：smooth 后分布变化极小（KL≈0.01），不敌 CTC loss（~6.0）。论文中 SR-CTC 是辅助正则项，不是 blank 坍塌的银弹
2. **bias init 是双刃剑**：压过头（-4.0）模型无法学到对齐，CTC 需要 blank 做分隔符
3. **`zero_infinity=True` 是毒药**：inf batch 被丢弃后 loss 表面下降，实际没学到东西
4. **BiLSTM + CTC 天然易 blank 坍塌**：BiLSTM 在长 T/L 比下尤易塌陷（T/L=68:1），通过 1D Conv stride=2×2 级联（总 /4）+ blank_bias=+5.32 + blank penalty + 熵正则 + activity detection 联合解决

#### 尚待尝试（后续均已解决，见各日期条目）

- ~~stride=4 + 适度 blank bias（~-0.1，非 -4.0）~~ → 最终采用 **blank_bias=+5.32**（2026-07-31 验证必要性，见零成本优化节）
- ~~`zero_infinity=True` + stride=4（让 inf batch 跳过而非硬撑梯度爆炸）~~ → 训练改为 `zero_infinity=False` + 跳过 inf/nan batch
- ~~1D Conv+ResNet 替代当前模型（CSL-Daily 论文做法）~~ → 未采纳，模型架构不是瓶颈
- ~~先训最长句子（token 比空白多则 blank/T 比更低），而非全量数据~~ → 未采纳，用 activity detection + stride=2×2 级联解决
- ~~Conformer/Transformer encoder 替代 BiLSTM~~ → **未采纳**。实际模型保持 BiLSTM，配合 blank_bias + blank penalty + activity detection 解决坍塌（文档曾误标为 Conformer，09d3372 同步错误，2026-07-31 已更正）

### 2026-07-30 — Activity Detection 训练完成 + 四项审计

- **训练结果**：78 epoch early stop，best WER **66.85%** (Epoch 63)，best collapse **8.1%** (Epoch 50)
- **collapse% 从 31.2% → 9.4%**（相对降低 70%），但 WER 几乎没变（66.5% → 66.85%）
- **四项审计**：
  1. **丢弃帧 = 手部丢失帧**：99.7% 是零帧（手部丢失），0.3% 是 <5帧 的短有效段（正确丢弃），0 长有效段被误杀。min_active_frames=5 无误杀
  2. **多段样本 vs 坍缩重叠**：多段样本 81/509 (15.9%)，平均 2.3 段/样本。精确重叠需模型在原始 dev 集跑推理，但 15.9% < 31.2% 说明多段只是坍缩的部分原因
  3. **跨段合并风险**：4 帧零分隔符，BiLSTM 理论上可跨过，但零帧含零信息，实际影响应弱
  4. **collapse% 变化**：159/509 → 49/509 (31.2% → 9.4%, -70%)
- **核心结论**：activity detection 技术上成功定位 blank 坍缩，但 WER 没变说明坍缩样本不是 WER 瓶颈。剩余 66.85% 错误来自 token 预测错误（插入/删除/替换），而非 blank 坍缩
- **下一步方向**：分析 token 级错误分布 (insertion/deletion/substitution)，定位 WER 真正瓶颈

### 2026-07-30 — S/D/I 分解 + WER.py D/I 标签交换修复

- **初版 S/D/I 分解**（D/I 标签交换）：WER=66.85%，S=18.8%，D=3.4%，I=44.6%
- **发现 WER.py D/I 标签交换 bug**：编辑距离初始化 `d[i][0]`/`d[0][j]` 成本分配错位，
  backtrace 中 Insert/Delete 操作类型与代价常量不匹配。DEL/INS/SUB 代价为 1，总 WER 不受影响，
  但 `del_rate` 和 `ins_rate` 互换
- **修正后 S/D/I 分解**（旧模型在修复后 dataset 上推理）：
  WER=68.27%，S=18.7%，**D=47.5%**，I=2.1%。**Deletion 占错误 69.6%，不是 Insertion**
  - ref tokens 从 1810→1954（clean_word 修复后恢复 144 个之前被跳过的 token，全被删除，推高 D 约 7 个百分点）
  - 因果链修正：标签跳过 → 对应 token 从未出现在训练中 → 从未学出 → 推理时全被删。
    不需要复杂的"blank 边界不稳定"中间路径

### 2026-07-30 — clean_word 不一致修复

- **Bug**：`build_vocab.py` 调 `clean_word()` 去括号再存词表，`dataset.py` 只用 `w.strip()` 查 word2idx。
  含括号 token 静默跳过，全量词表 12.7% token 丢弃，top-478 子词表 34.3% 丢弃
- **新建 `src/vocab_utils.py`**：`clean_word()` 用 depth 计数器（支持嵌套括号），`build_vocab.py` 和 `dataset.py` 共享
- **`src/train.py`**：每 epoch 输出 S/D/I 分解
- **修正 `TFNet-main/WER.py`**：D/I 标签交换

### 2026-07-30 — clean_word 修复后重训结果

- **训练配置**：top-478 子词表，activity detection (min=5, gap=3)，BiLSTM ~10.8M
  - train 4910 样本（4009 被切分，移除 25.7% 帧），dev 512 样本（409 被切分，移除 32.6% 帧）
- **结果**：67 epoch early stop，**best WER=66.58% (Epoch 52)**
  - Best S/D/I：S=21.3%，D=41.8%，I=3.5%，collapse=4.1%，zero_pred=21/512
- **WER 几乎不变**：旧模型 66.85% → 重训后 66.58%，差异 <0.3 个百分点
- **D 主导全程**：Epoch 1 D=92.8% → Epoch 52 D=41.8%。冷启动 token 在前 15 epoch 学完后，
  D 仍然 ≥40%——模型在完整标签上仍然不敢输出
- **S 天花板 ~21%**：模型区分 token 的能力在 ~66% WER 触顶
- **结论**：clean_word 修复解决了数据 bug 但未改善 WER。瓶颈不在标签完整性，
  在**特征层面**——84 维关键点坐标无法区分 478 个 token。
  方向应转向特征增强（CNN 视觉特征拼接到关键点）

### 2026-07-30 — 视觉特征融合实验（MobileNetV3-Small）

#### 背景
之前 visual features 已用 MobileNetV3-Small 预提取完成（4972 train / 515 dev / 500 test，576d/帧）。
问题：576d ImageNet 特征是否对 CSL 手语识别有帮助？直接 concat（84+576=660d）曾得到 WER 84.79%、collapse 0%，
比全量 baseline（WER 66.58%）差很多，但 collapse 消除了。需要控制变量确认根因。

#### 实验设计
三个实验，均使用 visual-only 子集（4972 样本），控制数据集大小变量：

| 实验 | 配置 | 目的 |
|------|------|------|
| Exp A | kp-only（84d），子集 | 控制变量：子集本身是否更难 |
| Exp B | projected fusion（84→128 + 576→128 → 256d） | 解决 576d 噪声淹没问题 |
| 参考 | raw concat（84+576=660d） | 已有结果，collapse=0% 但 WER 差 |

#### 代码变更
- src/train.py：新增 --visual-only、--visual-fusion（raw/projected/none）、--checkpoint-dir 参数
- src/dataset.py：新增 no_visual 参数，控制是否 concat visual features
- src/model.py：新增 visual_fusion="projected" 模式，双线性投影层（kp_proj + vis_proj）
- 每个实验独立 checkpoint 目录（--checkpoint-dir checkpoints/kp_only/ 等）

#### 训练过程
- Exp A 和 Exp B 均用 detached Python 进程运行（python -u ... > log 2>&1 &），避免被后台系统误杀
- 均使用 blank penalty（threshold=0.55, weight=20.0）+ 熵正则（weight=0.01）+ 1D Conv stride=2×2 级联（总 /4）
- Exp A 和 Exp B 均跑到 epoch 29 时被手动停止

#### 最终结果

| 实验 | 样本数 | Best WER | Deletion | Collapse | 备注 |
|------|--------|----------|----------|----------|------|
| 全量 kp-only baseline | ~6000 | 66.58% | 41.8% | 31.2% | activity detection 后为 66.85% |
| **Exp A** (子集 kp-only) | 4972 | **80.94%** (e29) | 68.8% | 18.3% | 仍在下降趋势中 |
| Raw concat visual | 4972 | 84.79% | 65.6% | 0% | 之前实验 |
| **Exp B** (projected fusion) | 4972 | **91.61%** (e26) | 84.0% | 46% | 优化困难，被噪声主导 |

#### 结论

1. **视觉特征消除 blank 坍塌但未改善 WER**：raw concat collapse=0%，但 WER 84.79% 比全量 baseline 66.58% 差 18 个百分点
2. **视觉子集本身更难**：Exp A（子集 kp-only）WER 80.94% vs 全量 66.58%，差距 ~14 个百分点。过滤掉无 visual features 的 ~1000 样本恰好是简单样本
3. **Projected fusion 更差**：Exp B（91.61%）比 raw concat（84.79%）差 7 个百分点。给 576d 噪声和 84d 关键点分配相同投影维度（128d），让噪声获得了不对等的建模容量，优化更难
4. **ImageNet 特征不适合手语**：MobileNetV3-Small 的 576d 特征编码的是 ImageNet 物体类别（猫、车、建筑等），与手语手势几乎无关，本质是 576d 噪声淹没了 84d 有效信号
5. **根本问题不在特征维度**：collapse 消除说明视觉特征"打破了 silence"，但替换成了错误的 token 预测。问题不在 blank 坍塌，在 token 级识别准确率

#### 下一步
- 视觉特征路线暂时搁置。需要 domain-specific 的手部视觉 encoder（如在手语数据上 fine-tune MobileNetV3），而非直接用 ImageNet 预训练特征

## 2026-07-31

### 零成本优化路线实验 — 三项均未达预期

目标：在不改模型架构、不加新数据的前提下，通过训练/解码优化将 WER 从 66.58% 降到 50-54%。

#### 实验矩阵

| 实验 | 配置 | Best WER | vs Baseline | 耗时 |
|------|------|----------|-------------|------|
| Baseline (best.pt) | bs=1, no augment, greedy | 66.58% | — | — |
| **Exp-1** | grouped bs=4 | **68.83%** | 退步 2.3pp | 66 epochs |
| **Exp-2** | bs=4 + temporal augment | **75.69%** | 退步 9.1pp | 89 epochs |
| **Exp-3** | beam search (beam=3) | 60.00%* | 持平* | 10 样本测试 |

*Exp-3 仅测试 10 样本，greedy 和 beam 结果完全一致。另有 `checkpoints/exp3_beam/` 一次从 best.pt 继续的 beam 验证训练（`--beam-width 3`），WER 84.44%→83.57% 无实质提升，同样支持"beam 无收益"结论。

#### Exp-1：Grouped Padding (bs=4)

- 预期 2-4pp 改善，实际退步 2.3pp
- 分组 padding 减少了填充量（~60%→~20%），但每组 B=2-4 样本，有效 batch 变小
- S（替换）从 18% 波动到 18%，D（删除）从 41.8% 波动到 47-53%，collapse 10% 左右
- 分组后 blank penalty 失效风险高，batch 小导致梯度噪声大
- **结论**：分组 padding 对 CTC 训练无帮助，序列长度差异本身是有效的正则化
- 注：`logs/exp1_bs4.log` 含两次训练（第一次 early stop e60 best=77.53%，第二次追加续跑 e66 best=68.83%）。`checkpoints/exp1_bs4/best.pt` 存的是第一次的 77.53%，68.83% 是第二次续跑的最优值（文档以 68.83% 计）

#### Exp-2：时序增强 (temporal_scale + jitter + mask)

- 预期 5-7pp 改善（这是零成本路线的主要收益来源），实际退步 9.1pp
- temporal_scale 改变序列长度（0.8-1.2x），坐标 jitter（σ=0.005），关键点 mask（5%）
- S 从 18% 飙到 28-29%：增强引入了模型无法消化的变化，token 预测更不准
- D 保持在 42-43%（与 Exp-1 相近），collapse 7.8%（低于 Exp-1 的 10%）
- **结论**：在 84d 低维特征空间下，坐标级增强的噪声大于信号。数据量 ~5K 不足，增强放大了方差而非提升泛化

#### Exp-3：CTC Prefix Beam Search (beam=3)

- 预期 5-8pp 改善，实际 0pp
- 每样本 ~4.1s（比贪心 0.05s 慢 80x），512 样本需 ~35 分钟
- Greedy 和 beam 输出完全一致：模型 P(blank)≈0.77，概率分布过于尖锐，无备选路径可探索
- **结论**：beam search 只在模型输出足够"犹豫"时有价值，当前模型太偏 blank，多路径探索不到替代 token。未来不要尝试 beam search，除非模型架构/数据有根本性变化

#### 根本原因

数据量不足（~5K 样本）是 WER 瓶颈。三项优化思路在理论上正确（分组 padding 减少填充浪费、增强提升泛化、beam search 替代贪心），但在 5K 数据规模下：
- 分组 padding 减小的填充量不足以抵消 batch 变小带来的梯度噪声
- 坐标增强在低维特征下信噪比太差
- 模型的概率分布过于尖锐，beam search 和 greedy 等价
- **blank_bias=0 会让模型在 1 epoch 内 P(blank) 从 0→1.0**，+5.32 是正确设计

### blank_bias=0 验证（为什么 +5.32 是正确初始化）

- 去掉 `fc.bias.data[0] = 5.32` 后训练：**P(blank) 在 1 epoch 内从 0% 冲到 ~100%**，blank 坍塌立刻复现
- 说明 +5.32（P(blank)=σ(5.32)≈0.3）不是 hack，而是必要初始化——给 blank 一个合理先验，既不让它占绝对优势，也不完全压死（对比 -4.0 时模型死锁，WER=100% 永远不动）

**下一步**：要突破 66.58% 的平台，需要更多数据或预训练模型，而非训练/解码侧的工程优化。

#### 代码变更

- **新增** `src/augmentation.py` — 时序增强函数
- **新增** `src/beam_quick_test.py` — beam search 快速验证（10 样本）
- **新增** `src/validate_beam.py` — beam search 全量验证脚本
- **修改** `src/dataset.py` — `collate_fn_grouped` + augment 集成
- **修改** `src/decode.py` — `ctc_prefix_beam_search`
- **修改** `src/train.py` — `--group-size`/`--augment`/`--beam-width` 参数
- 数据迁移：KEYPOINT_BASE → `E:/CE-CSL/CE-CSL`（CE-CSL 与 CSL-Daily 数据集从 D 盘迁移至 E 盘）
- 当前最优路线：全量 kp-only + activity detection（WER 66.85%），继续分析 token 级错误分布

### 2026-07-31 — 数据扩展双线并行（isolated words + L1290 YOLO）

#### 孤立词时序数据（agent: ac4ff5f）【完成】
- **新增 3 文件**：`src/extract_isolated_words.py`（MediaPipe IMAGE 模式 + normalize_hand 手腕归一化，输出 (T,84) float32）、`src/build_isolated_index.py`（clean_word(filename) 匹配 vocab_top478 word2idx）、`src/isolated_dataset.py`（IsolatedKeypointDataset + CombinedDataset 可混入 CE-CSL train）
- **归一化对齐**：E:/CE-CSL 主数据是手腕归一化（middle_mcp norm==1.0 已验证），孤立词复用同一公式，保证特征分布一致
- **中文路径**：cv2.VideoCapture 实测可直开真实中文文件名，仍内置 copy2→ASCII 临时目录回退防御
- **性能**：单进程 ~0.3 视频/s → 8 workers 复用 landmarker ~1.1 视频/s（每视频重载模型慢 10 倍）
- **最终产物**（主仓库 `isolated_words/`，gitignore 不跟踪）：basic 235 + common 863 = 1098 个 .npy（T 36-248，全部 dims={84} float32，0 错误）
- **index.json：覆盖 87 个唯一 token，94 个匹配视频**（basic 48 + common 46，7 个 token 跨两数据集）
- **验证**：CombinedDataset(CE-CSL 4910 + 孤立词 94) = 5004，DataLoader + collate_fn + SLRModel forward + CTC loss 全通过，activity_detect 可用（63→41 帧）

#### L1290 YOLO 静态手势分类（agent: ab5817c）
- **数据完整性检查**：train 2148 图/2149 标签（含 1 个多余的 `classes.txt`，无对应图，YOLO 自动忽略）、val 210/211（同理）。图片与标签一一对应，无空标签/无目标图，全部标签格式合法（`class cx cy w h` 归一化坐标 0-1），35 类均有样本，train 每类 37-108 样本、val 每类 4-11 样本。原图 640x480
- **任务**：l1290_data.yaml + train_l1290.py（yolov8s + pretrained）→ 训练 → 验证 mAP
- **重要坑（ultralytics 8.4.105）**：`YOLO("yolov8s.yaml").train(pretrained=True)` **不会真正加载 COCO 预训练权重**（yaml 构建的模型无 ckpt，bool pretrained 不触发 load_checkpoint，log 里无 "Transferred" 行）。必须传 `.pt` 文件：`YOLO("yolov8s.pt")` 才会加载。另外 GitHub 下载 SSL 证书验证失败（被墙/证书问题），需 `ssl.CERT_NONE` + urllib 手动下载 yolov8s.pt（22.6MB），AMP check 的 yolo26n.pt 下载同样失败但自动跳过不影响训练
- **训练配置**：yolov8s + COCO 预训练（Transferred 349/355 items），imgsz=640，batch=16（GPU 3.5-4.0GB），epochs=100，workers=0（Windows），optimizer=auto→AdamW(lr=0.000256)
- **进度（2026-07-31）**：训练运行中，~1.3 it/s，每 epoch ~100-110s + val
  - Epoch 1：mAP50=0.973，mAP50-95=0.742，P=0.895，R=0.878
  - Epoch 2：mAP50=0.983，mAP50-95=0.752，P=0.864，R=0.959
  - loss 快速下降：box 1.40→1.01，cls 4.58→1.35，dfl 1.50→1.15（前 2 epoch）
- **对比（弃用）**：首轮误用 yaml+pretrained=True 从随机初始化训了 7 epoch（box 1.43/cls 2.09/dfl 2.14，无 val），停掉改用正确预训练加载。随机初始化在小数据（2148 图）上收敛慢且 mAP 明显更差，COCO 预训练是关键
- **输出**：`YOLOv8/runs/l1290/`（results.csv、weights/best.pt、last.pt），随机初始化痕迹在 `runs/l1290_random_init/`（可删）
- **预计完成**：100 epochs × ~2min ≈ 3.5h（已跑 ~15min）

### 2026-07-31 — Agent D 归一化对照实验【完成】

#### 关键发现：数据本已归一化（任务前提错误）
- 全量 **1,247,783 个有效手帧**（train 1,049,611 + dev 95,249 + test 102,923）检查：**所有帧 wrist=[0,0]、wrist→MCP9 距离恒为 1.0**（0 例外）
- 66.58% baseline **本来就在已归一化数据上训练**。归一化在 Phase 1 后原地做掉（train_scales.json 记录归一化前尺度，.npy 文件时间戳晚于 scales）
- "归一化未实现"的 Landmine 是**文档幻觉**：E: 数据已归一化，但 main 分支 `src/preprocess_keypoints.py` 仍是原始坐标版（归一化代码在 `worktree-fix-preprocess-normalization` 分支）

#### 交付代码（已合入）
- `src/preprocess_keypoints.py`：新增 `normalize_hand()`（wrist 原点 + 除 MCP9 距离，epsilon=0.1 防除零）
- `src/normalize_existing.py`：离线复归一化（8 进程，5987 文件 ~10s）
- `src/train.py` + `src/dataset.py`：`--keypoint-subdir` / `--keypoint-dir` / `--epochs` 参数

#### 15-epoch 对照实验（两个 Agent D 实例交叉验证）
| Epoch | D1 | D2 |
|-------|----|----|
| 5 | 96.52% | 94.42% |
| 10 | 89.36% | 90.17% |
| 15 | 85.36% | 84.90% |
| best | 85.36% (e15) | 83.88% (e12) |

- 两实例结果**交叉一致**（±1.5pp），训练轨迹 = baseline 冷启动复跑（blank 坍塌→恢复，仍在下降）
- **结论**：归一化是 baseline 已有状态，**不是 WER 瓶颈**。对已归一化数据再归一化不可能改变 WER。真实 raw-vs-normalized 对比无法做（原始坐标已不存在）
- 与既有结论一致：**瓶颈是数据量（~5K）**，下一步数据扩展（孤立词 94 已交付 + CSL-Daily 20K）

### 2026-08-01 — L1290 YOLO 训练完成【完成】

- **训练配置**：yolov8s.pt（COCO 预训练）+ l1290_data.yaml，imgsz=640，batch=16，epochs=100，workers=0，AdamW(lr 自适应)
- **训练中途被外部杀死一次**（epoch 35，无 traceback，疑似父 shell 清理）。用 `train_l1290.py --resume`（新增 flag，从 last.pt 恢复）以 PowerShell Start-Process 脱离会话重启，从 epoch 35 续跑到 100
- **最终指标**（val 210 图）：
  - 最终 epoch 100：P=0.982，R=0.985，**mAP50=0.983**，mAP50-95=0.795
  - **最优 mAP50=0.985**（epoch 18），最优 mAP50-95=0.805（epoch 55）
  - epoch ~20 后 mAP 即达饱和（0.98+），后续为损失微调
- **结论**：L1290 35 类静态手势分类在 COCO 预训练下 100 epoch 收敛良好，作为旁路 YOLO 静态手势识别的权重候选（`YOLOv8/runs/l1290/weights/best.pt`）
- **顺带**：`src/preprocess_keypoints.py` 合入 Agent D 的 `normalize_hand()`（wrist 原点 + MCP9 距离归一化），与 E: 已归一化数据公式一致，经功能测试（wrist→origin、MCP9→distance 1.0、退化尺度回退 0.1）

## 2026-08-01 — 全实验总结：数据量（~5K）是 WER 瓶颈的唯一结论

8 条 agent 线全部完成（A 视觉 ×2、C 文档 ×2、D 归一化 ×2、孤立词、L1290）。全部受控实验均指向同一结论：

| 实验线 | 假设 | 结果 | 结论 |
|--------|------|------|------|
| Baseline | 当前最优 | WER 66.58% | — |
| 零成本优化 ×3 | 分组 padding / 时序增强 / beam search | 68.83% / 75.69% / 0pp | 均退步或不改善 |
| Visual features | MobileNetV3 特征提升识别 | 84.79% / 91.61% | ImageNet 特征与手语无关，非瓶颈 |
| Agent D 归一化 | "归一化未实现" | 数据早已归一化，复归化无效 | 归一化不是瓶颈 |
| Isolated words | 数据扩展（94 孤立词混入） | 代码交付，未重训 | 数据量路线 |
| **L1290 YOLO** | 旁路静态手势分类 | **mAP50=0.985** | 旁路就绪 |

**唯一结论**：WER 66.58% 的天花板来自数据量（~5K 连续句样本），而非模型架构、特征维度、解码策略或归一化。下一步突破只能靠数据扩展（CSL-Daily ~20K 或 SLR 25K 孤立词预训练）。

## 2026-08-01 — 读 CE-CSL 原论文（2409.11960）+ TFNet 轻量化蒸馏路线

### 合并 + 双远端推送【完成】
- main fast-forward 到 f1b3b2e（全部实验 + 文档交叉验证内容），推送 origin（github）+ gitee2 双远端成功（c4c8380..f1b3b2e）

### 论文要点（哈工程 CE-CSL 原论文，TFNet 即 WER.py 来源项目）
- 数据集：12 表演者（A-L，8 女 4 男，I/J 听障），5988 视频，3515 词，10.52h，70+ 生活场景，train/dev/test = 4973/515/500，OOV=0
- **TFNet 在 CE-CSL 上 Dev/Test WER 42.1%/41.9%（本文 SOTA，第二名 MAM-FSD 44.9%）**；RWTH 18.6%/18.6%、RWTH-T 18.0%/19.1%、CSL-Daily 25.1%/23.5%
- 官方 README 称最新权重 test WER **32.46%**，在百度网盘（提取码 0000）
- TFNet 架构：RGB 全帧端到端（MAM-FSD CNN backbone）→ 双分支（时域 1D CNN+BiLSTM ⊕ 频域 DFT+1D CNN+BiLSTM）→ 相加 → FC；Loss = CTC + 双 VAE 辅助损失
- 训练细节：Adam lr=1e-4，**batch_size=2**（与我们一致），55 epochs，35/45 epoch lr 降 80%；随机裁剪 256→224 + 水平翻转(0.5) + 时序 ±20% 缩放；解码 beam=10
- 消融：纯 CTC 21.3% → +双 VAE 18.6%（RWTH 上 -2.7pp）；时序+频域融合比纯时域 -0.8pp
- 标注规范（佐证 clean_word 去括号逻辑）：方向词带括号（`他/帮(我)/开门`）、方言词有 Note 注记、数字词自动补齐

### 轻量化评估：TFNet 方案不满足轻量需求
- TFNet 推理 = 每帧全 RGB 过 CNN（224×224）+ 两套 BiLSTM（时域+频域）+ beam=10，吃 GPU；正是本项目"低算力退化为纯时序识别"想省掉的成本
- 结论：直接搬正面违反 v1 约束。但双 VAE 辅助损失是纯训练时正则（推理零成本，RWTH 上 -2.7pp），可迁移；频域分支收益小（-0.8pp）要养一套 BiLSTM，性价比低不迁

### 蒸馏路线：重训练一次，轻推理永远【已记入 INSPIRATION #4】
- **机制**：TFNet（RGB teacher，42%/32.46%）→ 蒸馏 → 我们的关键点模型（student，轻推理不变）
- 训练期重：RGB 帧与关键点帧**序号天然对齐**，teacher CTC 软概率做 frame-level KL；部署期轻：仍是 84d 关键点 + 单 BiLSTM + 贪心，MediaPipe ~63ms/帧
- loss：`α·CTC(student,GT) + β·KL(student,teacher)` 软标签；或**伪标签双杀**——teacher 跑 SLR 25K / CSL-Daily 20K 无标注数据生成 gloss，顺带解决数据扩展
- **成本**：teacher 一次训练最贵（RTX 3090Ti 24GB，训练量 ~10-20x 当前）。本地 TFNet-main 无 checkpoint（仅源码+百度网盘地址），可用官方权重当 teacher 免自训
- **预期上限**：~24pp 差距大头是表征鸿沟，蒸馏只能教对学生能表达的东西（对齐/切分/去误插），落点 ~60% 出头，别期待 40%
- 作者团队蒸馏是成熟路线：2303.06820 cross-resolution KD（本地 kdloss 出处）、2402.19118 frame-level 自蒸馏、2207.00928 TSRNet
- **待定**：teacher 词表 3515 vs student 子词表 479 的软标签对齐方式（student 升 3515 或 teacher 聚到子词表），动手时再定

## 2026-08-01 — CSL-Daily 关键点接入 + 混合训练启动【进行中】

### 四方向 agent 汇总（顺序执行：3 → 4 → 1 → 2）
- **方向4 双 VAE 辅助损失【已实现】**：`src/model.py` 加 `SequenceVAE`（接 BiLSTM 输出逐帧重建 + KL），`src/train.py` 加 `--vae-loss/--vae-weight`（默认关，weight=0.01）。CPU 冒烟通过，默认行为逐位不变。VAE loss 量级 ~62 vs CTC ~3.5，weight 0.01 缩放后同量级
- **方向1 TFNet teacher 权重【已分析】**：879MB checkpoint（epoch=38, dev 33.19，即 CSL-Daily→CE-CSL 微调版）。ResNet34MAM 双分支（时域 + FFT 频域）→ 2 层 BiLSTM(1024) → NormLinear(1024,3516=3515+blank)。词表与我们 99.9% 对齐（交集 3513，差标点+`２`）。加载：strict=True 全绿（22/44 分类头是别名副本需补进 sd）。**硬约束：单视频前向 ~830ms/1.46GB，只能离线缓存软标签**。90 帧窗口 teacher T'=23 vs 学生 T'=22 需插值。top-478 投影需边缘化 3037 词
- **方向2 SLR 孤立词【已分析】**：`slr500_words_joints/` 是 125K 个 .body.txt（Kinect 全身 25 关节，与 84d 不兼容，**废弃**）。真 npy 在 `SLR_Dataset/keypoints/train/`：**24,770 个 (T,84)** 与 CE-CSL 逐点吻合，但**只覆盖类 000-110（111/500 词），抽取中断**，全量应 11 万。词表命中 top478 仅 14%。**暂缓**（需续抽 389 类 + 命中低）
- **方向3 CSL-Daily【已接入】**：`E:/CSL-Daily/CSL-Daily/keypoints/` 20,653 个 (T,84) **是本项目 MediaPipe 管线抽的**（非 Kinect），与 CE-CSL 逐字节一致，frames_512x512 也完整。新增 `src/csldaily_dataset.py`（读 keypoints/{split} + labels.json，返回与 KeypointDataset 一致 dict，可复用 collate_fn/CombinedDataset）

### 词表命中率分析（决定用全量 3515 而非 top-478）
| 词表 | CSL-Daily token 命中 | 样本数 |
|------|---------------------|--------|
| top-478 子词表 | **65.6%** ❌ 唯一 token 命中仅 19.7% | 18315 |
| **全量 3515** | **90.5%** ✅（唯一 token 66.8%） | ~18K |

top-478 下 CSL-Daily 大量标签被静默丢弃（`_gloss_to_ids` 容错跳过），信号稀释严重；全量 3515 下命中 90.5%，且与 teacher 词表对齐（为蒸馏铺路）。**决定：混合训练用全量 3515 词表**。

### train.py 接入
- `--csldaily-base` 参数：非 None 时 CSL-Daily train 混入训练集（CombinedDataset），dev 保持 CE-CSL
- 修复 `epochs = 100` 硬编码 → `args.epochs`（VAE agent 改动时遗漏，实际 `--epochs` 一直未生效）
- 冒烟测试：CE-CSL 4910 + CSL-Daily 18315 = 23225 样本，DataLoader+collate+前向+CTC loss 全通过

### 训练启动【进行中】
- 命令：`train.py --vocab vocab.json --csldaily-base E:/CSL-Daily/CSL-Daily --activity-detect --vae-loss --visual-fusion none --checkpoint-dir checkpoints/csldaily_vae`
- detached PowerShell 启动（PID 32732），日志 `logs/train_csldaily_vae.log`
- Epoch 1 实测 ~27 it/s，11686 batch/epoch ≈ 7 分钟，100 epochs ≈ 11-12h
- 假设：数据量 4.7 倍应显著降 WER（验证"数据量是唯一瓶颈"）；VAE loss 顺带验证论文 -2.7pp 是否复现

### 2026-08-01 夜 — 三路诊断：4.7 倍数据为何收效甚微【Epoch 70, best 66.76%】

**现象**：混合训练到 Epoch ~69 best WER 66.76%，与 baseline 66.58% 几乎持平（collapse 31.2%→2.7% 大幅改善，但 D 41.8%→46.4% 退步）。4.7 倍样本几乎没换来 WER 下降。

**三路 CPU 诊断 agent 结论（不占 GPU）**：

1. **域偏移（A3）**：两数据集坐标量纲、运动能量完全一致，**唯一显著偏移是缺手率 CE 30.1% vs CSL-Daily 2.55%（12x）**。CSL-Daily 干净帧主导梯度，稀释 CE 学"无手帧→blank"的能力 → 解释了 D 退步。帧长反向（CE 183 vs DL 120）。**可管理偏移**，建议混入比例下调或对 CE 缺手帧加权
2. **OOV 映射（A1）**：CSL-Daily 663 个 OOV 词占 9.5% token，被 `_gloss_to_ids` 静默丢弃成负信号。分类：A 可分解 21.5%（组合词如"好了"）、B 近匹配仅 1.0%、**C 真新词 77.4%**（516 词，count≥10 有 297 词可并入词表回收 61% token，3515→3812 仅 +2.25% 参数，但样本稀疏易欠训）
3. **低频词覆盖（A2）**：dev 250 个 CSL-Daily 未覆盖瓶颈词（占 22.4% token），其中 132 个 train 出现 ≤3 次。数据源覆盖：**isolated_words 数据全在但索引不全**（见下）、SLR 已提取 190 类补 9 词、SLR 定向 10 类补 10 词

**关键发现：isolated_words 索引缺口**——`isolated_words/keypoints/` 实际有 **1057 词 npy**（basic 235 + common 863 全量，Phase 5 已全提取），但 `index.json` 只收录 **87 token**，**167 个在词表内的词从未被训练使用**（含 dev 8 个 ≤3 次最难词：信任/停车/圣诞节/挫折/明年/星期六/星期日/疼）。

### 2026-08-01 夜 — E3 孤立词数据解锁【完成】

- **重建 `isolated_words/index.json`**：87 → **254 token，271 样本**（167 新增），质量验证通过（帧长 36-139 全正常），无旧 token 丢失
- 覆盖 dev 瓶颈词 **23/235**（含 8 个 ≤3 次最难词），另 75 个词与 CSL-Daily 覆盖重合
- **`src/train.py` 加 `--isolated-index` 参数**：非 None 时 `IsolatedKeypointDataset` 混入训练集（CombinedDataset），冒烟测试 CE-CSL 4972 + CSL-Daily 18400 + isolated 271 = 23643 样本通过
- 提交 08d73ca（worktree 分支）
- **下一步（GPU 实验清单）**：E1 OOV 词表扩展重训（3515→3812 并 C 类 297 词）、E2 混入比例下调（缺手率域偏移修正）、E3 已完成、E4 SLR 定向 10 类（公务员/天文/就业/按钮/眼 等 5 个 ≤3 次词）

### 2026-08-02 — 新训（isolated 混合）突破 baseline【进行中】

**训练状态**：`checkpoints/csldaily_iso/`，命令 `train.py --vocab vocab.json --csldaily-base E:/CSL-Daily/CSL-Daily --activity-detect --vae-loss --visual-fusion none --isolated-index "D:/red star project/isolated_words/index.json" --checkpoint-dir checkpoints/csldaily_iso`（PID 50848）

- 数据组成：CE-CSL 4972 + CSL-Daily 18400 + 孤立词 271 = **23643 样本**
- **best WER 64.24%（Epoch 77/81，S=20.1% D=42.4% I=1.7%）**，跌破 66.58% baseline **1.81pp**，较旧训 66.76% 提升 2.52pp
- 关键轨迹：Epoch 47 平台 67.45% → lr 降至 0.000125 后 Epoch 63 首次跌破 baseline（65.25%）→ Epoch 77/81 至 64.24% → Epoch 84 lr 再降至 0.000063 后 64.36%
- **验证了"词汇覆盖是瓶颈"假设**：孤立词补的是 S（分类能力 21.3→20.1%），D（缺失检测）回到 41.8% 与 baseline 持平。CSL-Daily 混合单独用无效，必须配孤立词解锁
- **代码审查确认长度对齐 bug**（详见下节审计结论）：model.py:97 `input_lengths=(L//4)` vs conv 实际 `ceil(L/4)`，L%4≠0 时每序列末帧被静默丢弃。**修正规模**：dev 375/515 样本（72.8%）、134 个不同长度受影响，丢帧 = conv 输出帧的 1.55%（输入帧 0.39%），非"42 个长度 / ~4.5%"

### 2026-08-02 — Web 化前后端识别系统【规划，待实现】

**动机**：Phase 5 YOLO 旁路权重已训好（L1290 mAP50=0.985），但主路实时管线（Phase 4）未实现。为验证训练结果 + 承载主路/静态词，搭建 Web 化实时识别系统。架构详见 `ARCHITECTURE.md` v2 章节。

**分阶段**：
- **S1（本次样品）**：只接旁路 YOLO（帧→YOLO→35类→防抖→前端显示），验证 `l1290 best.pt` 实际效果。半天跑通
- **S2**：接主路（MediaPipe→84d→滑动窗口→BiLSTM+CTC→句子），顺带完成 Phase 4 实时管线
- **S3**：仲裁层融合双路 + config.yaml（解决路径硬编码待办）

**技术选型**：FastAPI（原生 asyncio+WS）后端 + 浏览器 getUserMedia 摄像头 + WS 传 JPEG 帧 @10fps + 推理独立线程。

**S1 文件布局**：`backend/main.py`（FastAPI+WS）、`inference/static_yolo.py`（YOLO 封装）、`frontend/index.html + app.js`。
**依赖**：fastapi / uvicorn / websockets 需新增（当前 yolov8 环境未装），补 requirements.txt。
**权重路径**：YOLO 权重实际在 worktree `.../exp+zero-cost-optimization/YOLOv8/runs/l1290/weights/best.pt`（主仓库该路径不存在，CLAUDE.md 已注明）。
**待确认**：摄像头在浏览器端（推荐）还是后端 cv2 直读；静态词先用 35 类还是等 SLR 完整词表。

### 2026-08-02 — S1 Web 系统落地【完成 + 平板适配进行中】

#### S1 前后端搭建【完成】

按"前端 UI agent + 后端推理 agent"分工（用户要求多 agent 并行）搭建完成，端到端验证通过：

**后端**（`backend/main.py` + `inference/static_yolo.py`）：
- **确认 L1290 是 yolov8s 检测模型**（task=detect，35 类，非分类），`infer()` 取整帧最高置信度检测框 class_id → 类名（从 `YOLOv8/l1290_data.yaml` names 读，如"时间/时候/你/您"）
- 防抖：同类别连续 ≥15 帧 + 置信度 ≥0.5 才输出词；WS 无帧超时 2s 重置防抖状态
- 推理跑独立 daemon 线程（queue.Queue 通道），WS 事件循环不阻塞（修复了 `queue.get` 直接放协程导致 WS 握手超时的 bug）
- `/health` 返回 `{"status":"ok","model_loaded":true,"classes":35}`，单帧推理 ~17ms GPU
- **注意**：后端 agent 验证时误用 `taskkill //F //IM python.exe` 按进程名全杀，连带杀掉了 CSL-Daily 训练进程（PID 50848，Epoch 87/100 中断，best 64.24% 已存档）。**教训：停服务必须用精确 PID，禁止按进程名全杀**（详见下方 Landmine）

**前端**（`frontend/index.html` + `app.js`）：getUserMedia 采集 → Canvas 480p + JPEG q0.6 → 10fps WS 上行；深色主题、中文 UI、词卡片（最近 5 个 + 置信度 + 时间戳）、状态灯（连接/识别/置信度）、丢帧统计（用 ws.bufferedAmount 积压估算，因后端无逐帧 ack）

**依赖**：requirements.txt 追加 `fastapi>=0.140`、`uvicorn>=0.52`、`websockets>=16.0`（已装入 yolov8 环境：0.141.1/0.52.1/16.1.1）

**验证**：`/health` 通过；WS 端到端收到 `{"type":"static_word","word":"时间/时候","conf":0.923}`；GET / 返回 index.html。

#### 训练进程被误杀【事故 + 决策待定】

- S1 验证重启服务器时 `taskkill //F //IM python.exe` 全杀，误杀 CSL-Daily 混合训练（PID 50848）
- 中断于 Epoch 87/100，`best.pt` = **64.24%**（Epoch 81 存档，完整）。Epoch 87 本身 wer=64.24% 平 best 且 **D=40.3% 历史最低**，说明还有下降空间
- train.py 无 `--resume`，续跑需从头（~14h/100epoch）。等待用户决策：接受 64.24% / 修复 bug 后重训 / 等代码审查出结果再定

#### 平板适配【进行中，多 agent 分工】

用户要**平板直接测试**。核心障碍：getUserMedia 要求 secure context，平板经 `http://192.168.1.8:8000`（局域网 WLAN IP）访问会被浏览器拦截摄像头 → **必须 HTTPS**（自签证书，平板接受警告后可用）。

Workflow（w7p1lwu5x，3 agent 分工）：
- 后端 agent：生成自签证书 `certs/`，main() 检测证书存在即 HTTPS + 绑定 0.0.0.0，写 start_server.py 一键启动，停旧服务（精确 PID 13396）后重启 HTTPS
- 前端 agent：平板触屏适配（大按钮/大字号、@media 响应式横竖屏、https 提示条、全屏按钮）
- 验证 agent：curl -k 验证 /health + wss 推帧端到端

前端已改：`app.js` WS URL 自适应（页面 https → `wss://location.host`，否则 `ws://`）。

**平板访问路径**：平板浏览器打开 `https://192.168.1.8:8000` → 接受证书警告 → 启动摄像头即测。

### 2026-08-02 — 主路代码链专项审查【Workflow 结论，已完成】

针对用户"WER 有没有可能是像之前一样的隐藏代码 bug"的质疑，开 Workflow（34 agent：5 板块审查 + 29 独立验证）逐项实测复现。**结论：22pp 差距不是隐藏 bug，主要是表征鸿沟（RGB 全帧端到端 vs 84d 关键点）+ 评估口径**。确认的 bug 均为低收益清理项。

#### 确认的代码 bug（都是真实缺陷，但 WER 影响全部 ≤0.2pp 或中性）

| 缺陷 | 位置 | WER 影响 |
|------|------|---------|
| `input_lengths=(L//4)` 低估 conv 实际输出 `ceil(L/4)`，末帧被 pack 静默截断 | `model.py:97` `train.py:287` | **~0.2pp 且实测 ceil 反而略差**（best ckpt dev 上 floor 64.28% vs ceil 64.48%，floor 更优）。被丢尾帧 P(blank)≈0.74 多为 blank，无 CTC 信息；train/eval 一致使用，非 train/infer 错位。修复优先级极低 |
| `normalize_hand` scale 兜底下限 1e-6，1e-6~0.08 小手尺度放大坐标 12~650 倍 | `preprocess_keypoints.py:62` | **低-中**。|c|>10 尖峰帧仅占有效手帧 0.33%（3380/1049611），且 dev/test 对称含尖峰（26.6%/31.6%），LayerNorm+LSTM 已吸收；scale 与尖峰幅值相关性 Pearson=-0.063（近零），主因是 MediaPipe 单帧整手离群（38/42 坐标同爆）而非分母爆炸。注意 25.9% train 文件含尖峰帧属实（1290/4972），但那是"文件级"计数 |
| activity-detect 后 `target>L//4` 样本产生 inf CTC，整批梯度静默丢弃 | `train.py:302`（`zero_infinity=False`） | 坏样本仅 0.026~0.06%，可忽略，非瓶颈。可选修 `zero_infinity=True` |
| 评估口径：dev 评估也套用 `activity_detect=True`，裁剪 32.6% 帧 | `train.py:183` | **+5.2pp 方向影响**（同权重 dev：裁剪后 64.28% vs 原始帧 69.49%）。TFNet 42.1% 是未裁剪全视频口径，两者不可直接比较——真实差距约 27.4pp 而非 22pp。**方向是让我们的数字更好看，不是更严** |
| `build_isolated_index.py` 硬编码 `vocab_top478.json`，重跑会把 ISO 从 271 缩到 94 样本 | `build_isolated_index.py:20` | 潜伏可复现性破坏。**已修复**（默认改用 `vocab.json` + `--vocab` 参数，重跑实测 254 token / 271 样本，与磁盘索引逐位一致） |
| 词表排除 `'。'` 导致 dev 387 个句号被静默丢弃（ref 少 13.6% token） | `build_vocab.py:29` | raw 口径 +3.07pp（69.49→72.56）。但 `'。'` 从未进词表/训练，保留进 ref 必然全变 delete，属"标点表示差异"而非模型缺陷。若要严格对齐 TFNet 需把 `'。'` 并入词表训练 |
| `'？'`(U+FF1F) 在词表内且模型常预测（dev 128 个命中 106-119） | `build_vocab.py:28` | **PLAUSIBLE 且方向反转**：把 `'？'` 当标点剔除反而让 WER +0.79~0.94pp（模型已学会预测它并匹配 ref）。当前自洽设计，非虚高 |

#### 审查排除的误报（REFUTED / 无影响）

- **TFNet 蒸馏分支缺失（FFT 双路 + KL 自蒸馏）**：gap 真实存在但影响 ≈0pp。FFT 分支已在 CHANGELOG 显式否决（-0.8pp 不划算）；KL 自蒸馏在小数据 regime 下与历史所有训练期辅助策略（SR-CTC、augment +9.1pp、grouped padding +2.3pp、visual fusion +18pp）结论冲突
- **TFNet 训练细节（hidden 1024 / lr 1e-4 / pad-to-multiple-of-4）**：差异属实但 ≈0pp，hidden 512→1024 在 ~5K 样本上反而有过拟合风险
- **逐句平均 vs 整体聚合 WER 口径**：差异仅 +0.24~0.76pp
- **解码顺序 / 空格 token / batch=1 vs 2 长度语义**：全部正确，0 影响
- **TSC 模块、blank_bias 继承、ReduceLROnPlateau**：REFUTED（TSC 从未实现；blank_bias=5.32 本就在 84d+LayerNorm 下校准）

#### 两个最重要的结论（改写了 CHANGELOG 之前的口径）

1. **"64.24% vs 66.58%"是混合分母的无效比较**：66.58% baseline 是 top-478 词表（dev reference 1954 token，丢 501 个 OOV token=20.4%，真实全词表 WER 下界 73.4%）；64.24% 是完整 3515 词表（dev 2455 token）。**64.24% 相对 baseline 的真实改善下界 ≥9.16pp**（可比的正确 baseline 是 66.76% → 差 2.52pp）。之前所有把 64.24% 与 66.58% 相减的记录（1.81pp）都不成立
2. **"数据量翻倍 = WER 提升"结论被进一步削弱**："4.7x 数据"按 distinct 内容实为 ~2.4x（18,400 文件 = 6,598 distinct 句子 × 平均 2.8 段/句，P 是 signer ID 非重复镜头）；CSL-Daily OOV 静默丢弃占 9.54% token、48.2% 样本含污染帧——但三路诊断（词汇覆盖 + 缺手域偏移）仍是主因，旁证 ISO 贡献 ~2.2pp（64.24% vs 无 ISO 66.40%，同一 seed 受控对比）

#### 审计确认 bug 修复【已完成，commit 待记】

用户"修复好之后把现在这个版本 commit 上去，要更新系统文档和日志"。据上表修复了两个低收益但真实的缺陷：

- **`normalize_hand` scale 兜底 1e-6 → 0.02**：三个文件统一修改（`src/preprocess_keypoints.py`、`src/extract_isolated_words.py`、`src/normalize_existing.py`），`MIN_HAND_SCALE = 0.02`，`scale < 0.02` 时用 0.1 兜底（而非 1e-6 把 1e-6~0.02 的极小尺度放大 12~650 倍）。`normalize_existing.py` 的 `n_zero_scale` 计数口径同步改为 `< 0.02`。**决策：不重跑现有 1,247,783 帧数据**——重归一化会静默改变已训权重（best 64.24% / csldaily_iso best.pt）的输入分布使 checkpoint 失效；尖峰帧仅 0.33% 有效手帧且 dev/test 对称，修复只在未来新提取数据时生效
- **`input_lengths=(L//4)` vs `ceil(L/4)`**：审计确认 WER 影响 ~0.2pp 且实测 floor 反而更优（64.28% vs 64.48%）、train/eval 一致使用故非 train/infer 错位。**决策：不修**，保留注释说明（低收益清理项，见 CLAUDE.md Landmine 长度对齐 `L//4`）

配套文档同步：ARCHITECTURE.md 归一化描述（兜底 0.02 + 0.1 下限）、CLAUDE.md Landmine normalize_hand 行（"建议加" → "已修复"，注明未重跑数据的口径）。

## 2026-08-03 — 概念片《无声之眼》（CONCEPT_FILM_BRIEF.md 交付）

- **任务**：按 CONCEPT_FILM_BRIEF.md 制作 45-60s 无声概念片（无旁白、纯视觉+配乐、无任何技术内容）。成片：_anim_skills/open-animate/examples/redstar/out/concept_film.mp4（54s / 1080p / 30fps / h264 + AAC 音轨）。
- **用什么做**：open-animate（Remotion）代码化动画——规避了需要 API key 的 ai-video-agent（环境未配 MySQL/AI 网关，未采用）；emilkowalski-skills 仅作审美打磨参考（克制、非对称缓动、anticipation/follow-through、blur 掩盖转场、float/pulse 静而活）。
- **作品结构**：三幕情感弧 = 静默(0-12s 冷夜剪影) → 表达(12-34s 双手打手语,每个手势漾出光之涟漪+粒子) → 被看见(34-44s 眼睛亮起,光流从手流向眼) → 收尾(44-54s 暖琥珀,双手捧光球,字幕"无声之眼 · 让手语被看见。")。
- **技术实现**：xamples/redstar/src/silenteye/（theme/hand/fx/acts + SilentEye.tsx + Root.tsx 注册 SilentEye 组成）；手部为参数化 SVG（五指 curl/spread/sway/wrist 关键帧插值，含 anticipation 与 settle）；配乐 scripts/synth_music.py 用 numpy 100% 离线合成 54s WAV（Am 冷 pad → 心跳节律 → C 大调解决，旋律对齐每个手势涟漪时刻，无版权风险）；public/music.wav + public/grain.png（胶颗噪声）。
- **踩坑记录**：TransitionSeries 中后续 Sequence 实际起点 = 前序累计时长 − 转场时长（源码 flatten 确认），导致最后一幕提前 78 帧结束、片尾全黑；修复：前三幕 durationInFrames 各 +26（转场时长）补偿，幕边界恢复 360/1020/1320。

## 2026-08-03 — 《无声之眼》v2（按用户反馈修订）

- **手部改版**：抽象 SVG 手 → **MediaPipe 21 点节点骨架**（hand.tsx 重写为 handLandmarks() 程序化生成 21 个关键点 + 骨架连线，palm 朝面向镜头）；第二幕改为**单手打"你好/打招呼"**（抬手 → 手腕左右轻摆三次 → 落回胸口）。
- **解说 + 字幕**：新增 Windows SAPI **Yaoyao 中文 TTS** 合成 4 句旁白（scripts/mix_vo.py 叠加到配乐并做 ducking），并用 SilentEye.tsx 的 Furthest 层显示对应字幕："世界的喧嚣，他听不见。/ 但他的双手，会说话。/ 有人停下来，用眼睛，读懂了它。/ 无声的手语，终于被看见。"
- **眼睛换新**：原"黑底+高强度琥珀虹膜"的瘆人眼 → **柔和温暖的插画风眼睛**（奶油色眼白、暖琥珀大虹膜、柔和眼睑睫线、淡眉、柔光晕，去掉了突兀的深色眼窝与锐利边框）。
- 配乐旋律时刻同步改写（对齐"你好"挥手节拍）；成片 54.0s / H.264+AAC / 17.5MB。

## 2026-08-22 — 取巧实时化管道 + 研究报告【补记，当日未入库】

**为什么补记**：这一天产出了 `inference/` 下的整句链路与 `docs/permanent/RESEARCH_REPORT.md`，但 CHANGELOG 无记录、代码也未 `git add`。事后追溯成本远高于当场记录，故据文件时间线与报告内容补上（内容以报告与代码为准）。

**产出**：
- `docs/permanent/RESEARCH_REPORT.md` — 表征能力分析与轻量化推理研究。结论：84 维关键点存在信息上限（WER 64% 量级，漏词主导）；升级到 RGB 深度时空表征可降到 34% 量级；再用「VAD 切句 + 整句识别 + LLM 后处理」把实时性与精度解耦，误差 ~49% 且可读
- `inference/segmenter.py` — 像素差静默分段（早期方案，已被 `SentenceVAD` 取代）
- `inference/sentence_recognizer.py` — `SentenceVAD`（手部关键点位移自适应阈值切句）+ `SentenceRecognizer`（流式逐帧喂入，成句返回词序列）
- `inference/tfnet_recognizer.py` — TFNet 官方权重（838MB）段级封装：预训练一致的 resize256→CenterCrop224→归一化 + left_pad=6 对齐 + CTC 贪心解码
- `inference/text_refine.py` + `inference/realtime_pipeline.py` — DeepSeek 词序列→通顺中文；管道串联
- `inference/validate_streaming.py` / `validate_sentence.py` — 离线验证脚本

**关键抉择（为什么）**：
- **为什么包 TFNet 而不是改用已有 BiLSTM 主路**：关键点主路的 64% 是模态信息上限所致（已由多轮实验确认），不是训练/解码问题。演示要的是可用性，故直接复用官方权重整句识别；主路保留为轻量化路线。
- **为什么是"段级"而非流式**：BiLSTM 双向依赖完整句子，改流式需重构模型。改用「轻量 VAD 决定何时识别 + 整句一次前向」，规避流式改造。RTX 5060 上前向 22-128ms，体验可接受。
- **为什么用 LLM 后处理**：词序列语序乱、有重复漏词，直接展示可读性差。这是 v1 约束（"不做语言模型校正"）之外的可选增强，默认关闭（见 2026-09-17）。

## 2026-09-17 — Web 前后端接入整句主路【完成】

**任务**：把 08-22 的 VAD+TFNet 整句链路接进 S1 已有前后端，使其成为默认模式（用户选型：整句主路 + LLM 可开关默认关）。

**新文件与地基**：
- `config.yaml`（新建，根目录）— 推理侧运行期配置：权重路径、静态/整句参数、refine 开关。**为什么现在建**（原计划 S3）：路径硬编码已散在 5 个文件里，接整句主路会再加一批，继续硬编码必然漂移；顺带清掉 CLAUDE.md 的 config.yaml 待办
- `inference/runtime_config.py`（新建）— 配置加载 + 项目根推导（`ROOT = 本文件上一级`）。**为什么**：backend / inference / start_server 以不同 cwd 启动，相对路径各自解析会漂移
- `inference/{static_yolo,tfnet_recognizer,sentence_recognizer,realtime_pipeline}.py` — 硬编码路径/常量改为读配置；扁平 import 改 `try: 相对 import / except ImportError: 扁平平坦 import`，使 `inference.*` 可作为包被 backend 导入，同时 CLI 直跑（`validate_*.py`）不受影响。实测两种入口均通且模块只加载一份

**后端（`backend/main.py`）**：
- 双模式：`{type:"mode"}` 切 sentence（默认）/ static；`{type:"config",refine,api_key}` 控制 LLM（key 仅存内存，不落盘不日志）
- 下行新增 `{"type":"sentence","words":[...],"refined":"...","ts":...}`；`refined` 空串是"未修正"的正常降级
- **TFNet 惰性加载**：838MB 权重首次用到才建（实测 10.2-10.8s），启动不阻塞；加载期间走 `error` 通道告知前端
- **会话隔离**：新 WS 连接重置 VAD/防抖状态，否则上一会话残留会串到新句子
- **推理线程异常不再逐帧刷屏**：相同错误 5s 内只发一条

**为什么加"空闲兜底"（本轮发现的真实缺陷）**：VAD 靠"动→静 20 帧"切句，而 `validate_sentence.py` 在循环末尾显式调了 `flush()` 兜尾句 —— WS worker 从不 flush，导致说完就停/视频末尾无静默时本句永远不输出（实测 dev-00001 全程无 sentence）。修法：空闲超过 `idle_flush_s`(1.5s) 主动 flush，并丢弃在途旧帧避免污染下一句。

**性能约束（本轮实测，非估算）**：
- **MediaPipe 是整句模式的唯一瓶颈**：IMAGE 模式 92ms/帧 @640×480、75ms @256×256 → 处理上限 ~11fps ≈ 前端 10fps 推流速率，**余量几乎为零**
- 曾误判为"每帧跑了两次检测"，改为一次检测同时产出运动信号 + 模型输入帧后**耗时未降**（仍 ~90ms），证实单次检测就是 92ms
- **决策：`feed_stride: 2`**（VAD 以 5fps 采样喂入）→ 实测 `[perf]` 队列深度恒 0、平均 81ms、兜底正常。**代价必须记住：模型看到的手势采样率约降为训练的 1/6（30fps→5fps），识别召回下降**（dev-00001 词数 5→3）。要拿满质量需给 MediaPipe 上 GPU delegate 或换更快检测器，属后续工作
- 加了一行 `[perf]` 真实统计（平均耗时/队列深度/兜底次数），使"是否跟得上"可观测而非靠猜

**前端（`frontend/index.html` + `app.js`）**：
- 模式分段控件（整句默认/静态词）、整句结果卡片（词 chips + 修正文本 + 时间戳，空串显示"未修正"）、LLM 开关（默认关）+ key 输入（仅 sessionStorage）
- 重连后补发 mode/config，避免服务端状态退回默认；切换模式清理跨模式残留
- 补了 `error` 报文处理（后端加载进度/异常上屏）—— 原本前端全程静默，整句首次使用会静默 10s
- 保留原有深色主题、触屏适配、状态灯、丢帧估算；所有后端数据经 `escapeHtml`

**验证（真实命令与输出）**：
- 离线：`validate_sentence.py --limit 20` → **WER 52.99%（D 18.80 / I 9.40 / S 24.79），平均切句 2.0（min1/max3）**，与报告 ~49% 同量级；证明 VAD 确实在切句（非只靠尾部 flush）
- 装配：YOLO 35 类加载、整句惰性(`sentence_loaded:false`)、默认 mode=sentence、refine=false
- 端到端：真 uvicorn 服务 + WS 推真实 dev 视频帧 @10fps（480p JPEG q60，~33KB/帧）→ 收到 `sentence`（2/2 视频）；`/health`、`GET /` 200
- 语法：`node --check app.js` 通过；24 个 JS 引用 id 在 HTML 中 24/24 匹配
- **未验证**：浏览器 + 真实摄像头（需用户实测）；HTTPS 平板路径未复测

**权重与环境（本轮踩到的坑）**：
- **L1290 YOLO 权重不在主仓库**：`inference/static_yolo.py` 指向 `YOLOv8/runs/l1290/weights/best.pt`，实际只存在于 worktree `.../exp+zero-cost-optimization/`。已复制回主仓库（21.49MB，worktree 可被清理，不可依赖）
- **`python` / `py` 都不是本项目环境**：依赖装在 conda env `C:\Users\lenovo\anaconda3\envs\yolov8\python.exe`（Python 3.10.20 / torch 2.7.1+cu128 / fastapi 0.141.1 / mediapipe 0.10.35 / ultralytics 8.4.105，CUDA 可用 RTX 5060）。`py -0p` 指向的 `D:\python.exe` 已不存在（stale 注册项）
- **requirements.txt 补 `pyyaml` + `cryptography`**：两者都被代码实际使用（runtime_config/config.yaml、start_server.py 生成证书）但一直未声明
- `start_server.py` 在**仓库根目录**（非 ARCHITECTURE.md 写的 `backend/start_server.py`），已修正文档

## 2026-09-17（续）— 前端改用 Tabler + 修复静态资源 404【完成】

**任务**：用户要求按 `cruip/tailwind-landing-page-template` 与 `tabler/tabler` 做前端。实测两个仓库后按用户选择走 Tabler 实装路线。

**选型时的实测依据（先说为什么没抄 cruip）**：
- `cruip/tailwind-landing-page-template` 是 **Next.js 15 + React 19 + TypeScript + Tailwind v4** 的营销落地页（`hero-home`/`large-testimonial`/`business-categories`/`cta`/`accordion`），**许可为 GPL-3.0**（README 声明，无 LICENSE 文件）。与本项目"FastAPI 直接发静态文件、前端零构建、单页摄像头识别"的形态不对口，且引入即传染 GPL。用户确认可接受 GPL，但结构仍不匹配，故未采用其代码。
- `tabler/tabler` 是 MIT，但它是 **monorepo（Turborepo + pnpm workspace + SCSS）**，仓库里**没有编译好的 CSS**（`core/dist` 不存在，`core/.build` 为空）。故改用 **npm 包产物**：`@tabler/core@1.5.1` tarball 里的 `dist/css/tabler.min.css`（678KB）与 `dist/js/tabler.min.js`（83KB）。深色主题由 `data-bs-theme="dark"` 启用，**无需单独的 dark 构建**；其 CSS 已含 `[hidden]{display:none!important}`，故前端靠 `hidden` 切换面板不受影响。字体走系统字体栈，无外部请求。

**为什么 vendor 到本地而不是 CDN**：平板/局域网演示要求离线可用，且不引远程依赖（沿用 S1 既有原则）。落盘 `frontend/vendor/`，MIT 全文从上游仓库取到 `LICENSE.tabler.txt`（npm 包内不含 LICENSE，只有各 libs 子目录的）。

**前端重写**：`frontend/index.html`（Tabler 组件：navbar / card / btn-group / form-switch / badge / footer）＋ 新增 `frontend/app.css`（只写 Tabler 覆盖不到的动态产物：`word-card`/`sentence-card`/`chip`/`lamp-value`/`dot`，取值全部复用 `--tblr-*` 变量以免另起主题）。`app.js` **一行未改** —— 它依赖的 25 个 id、`<ul>` 容器、动态 class 全部保留（实测校验：28 个 HTML id 覆盖 25 个 JS 引用，无缺失无重复，21 个动态 class 均有样式来源）。

**发现并修复的真 bug（比样式重要）**：
1. **前端资源全部 404**：`backend/main.py` 只注册了 `GET /` 返回 index.html，**从未挂静态目录** → `/app.js`、`/app.css`、`/vendor/*` 一律 404。也就是说 S1 前端至今在浏览器里是**无样式且完全不连 WS 的空壳**（之前只验证过 `GET /` 返回 200，没验证子资源）。修复：`app.mount("/static", StaticFiles(directory=FRONTEND_DIR))` + 页面引用改 `/static/...`。**教训：验证"页面能开"必须验证子资源，只测 `/` 的 200 会漏掉整个前端失效。**
2. **`ratio` 工具类把视频框撑满**：`.ratio.ratio-4x3` 是 flex 容器，4:3 的框被卡片高度撑开，1440×900 下把整个识别结果挤出首屏。改为比例定在 `#video` 自身（`aspect-ratio: 4/3` + `max-height: 52vh`），移动端 16/10 + 42vh。

**布局调整**：状态行提到最上（实时识别时它最该先看到），摄像头与识别结果并排（桌面 5/7）。未用 `order-*` 类——两个卡各在自己的栅格列里，不是同层 flex 子项，直接写 `order` 是无效的（本轮先写错后删）。

**验证（真实命令与输出）**：
- 静态资源：`/` `/static/app.css` `/static/app.js` `/static/vendor/tabler.min.css` 全部 **200**（修复前三个是 404）
- 契约：`CONTRACT OK`（25/25 id、21/21 动态 class、`#sentence-list`/`#word-list` 均为 `<ul>`）
- **视觉实测**：起真服务 + 无头 Edge（`--headless=new --screenshot`）截图 1440×900 与 820×1180 各一张，确认 Tabler 深色主题生效、状态行/摄像头/识别结果/底部统计在首屏内、平板单列正常；页面显示 **「已连接」** 证明 app.js 真的加载并连上 WS（此前 404 时不可能出现）
- **仍未验证**：真实摄像头画面与识别结果上屏（无摄像头权限，需用户实测）

**已知遗留**：`vendor/tabler.min.js`（83KB）当前**未被引用**——本页不需要 Tabler 的 JS 组件（开关/分段控件都是纯 CSS + 自写逻辑）。保留它是为了后续想用 Tabler 交互组件时不必重新下载；如果确认长期不用，删掉即可。

## 2026-09-17（续）— 运行时实测 + 修复自签证书生成【完成】

用户要求"运行看看"，遂走真实启动路径（`start_server.py`）实测，过程中又发现一个真 bug。

**修复的 bug：自签证书从未生成成功**（`start_server.py`）：
- `now = x509.datetime_now()` —— **这个函数在 `cryptography` 里不存在**（实测 `hasattr(x509, 'datetime_now') == False`，v50.0.0）→ `ensure_cert()` 抛 `AttributeError`，`start_server.py` 直接崩，**certs 目录一直是空的**。后果：`_certs_ready()` 返回 None → 服务静默降级为明文 HTTP → 平板经局域网 HTTP 访问时 `getUserMedia` 被浏览器拦（正是 ARCHITECTURE.md 里记录的"唯一可用路径是 HTTPS"那条约束失效）。改前只验证过 `GET /` 与 WS，**没有真正跑过 `start_server.py`**，所以这个缺口一直没暴露。
- 顺带修掉第二个错误：`.not_valid_after(now.replace(year=now.year + DAYS))` 是"加 365 **年**"不是"加 365 天"。改用 `now + datetime.timedelta(days=DAYS)`。
- 修复后实测：`certs/cert.pem + key.pem` 生成，subject=CN=局域网IP，**notBefore 2026-09-17 / notAfter 2027-09-17（正好 365 天）**，SAN 含 `[局域网IP, 127.0.0.1, localhost]`。

**运行实测（HTTPS + WSS 全链路）**：
- `https://127.0.0.1:8000/health` → `200`，`static_loaded:true / classes:35 / sentence_loaded:false`
- **WSS 端到端**：`wss://10.30.0.196:8000/ws/recog`（TLS，跳过自签校验＝等价平板点"继续访问"）推 dev-00001 全 236 帧 @10fps → 收到 `sentence: ['钓鱼','禁止','时间','不','。']`（参考 `10/年/鱼/禁止1/区/时间/长/不/。`）。**这是平板实际会走的那条链路，此前只用明文 HTTP 测过。**
- **惰性加载进度**：干净实例上首帧触发 → 依次下推 `error: 整句模型首次加载中（约 10 秒）` → `error: 整句模型已就绪`（8.4s），前端以黄色徽标显示（`#back-hint`）。此前只实现了这条通道，**未验证过它真的会发**。
- **UI 截图（HTTPS 页面）**：无头 Edge `--ignore-certificate-errors` 截 1440×900 与 820×1180，页面显示 **「已连接」** 且**橙色"当前连接不安全"警告条消失**——证明 `app.js` 的协议自适应（https → `wss://`）在真 HTTPS 下生效，且 `isSecureContext` 判定正确。摄像头画面因无摄像头权限仍为空。

**当前运行状态**：服务以 `start_server.py` 起在 `https://10.30.0.196:8000`（本机 `https://127.0.0.1:8000`），供用户用真摄像头实测。停服务按精确 PID（`Get-NetTCPConnection -LocalPort 8000` 查 PID），**不要按进程名全杀**。

## 2026-12-14 — 前端视觉升级：层次化 + 状态反馈【完成】

用户要求"找一个网页模仿，让前端具有层次化、更美观"，并让参考 `frontend-page-generator` 里的技巧。

**参考来源与取舍**：
- **版式参考**：`typomonster/parlor-jarvis` 的 UI 设计研究（`artifacts/08-ui-design-research.md`）里的 **"The Companion" 分栏布局**（左：带状态描边光的实时画面；右：结果流），以及 **"状态通过摄像头边缘发光表达"**（Siri 式环境反馈，不靠弹窗/大横幅）。核心原则：状态要在余光里可见、文字不能只靠动画、最新结果必须有最高视觉权重。
- **`frontend-page-generator` 中实际可用的规范**（采纳）：① 禁止 emoji 当图标 → 改为内联 SVG；② 动效只用 `transform`/`opacity`，并加 `prefers-reduced-motion` 兜底；③ 交互元素都有 hover/active/focus-visible；④ 空状态、加载提示、可访问性标签（`aria-label`/`for`/`aria-labelledby`）补齐；⑤ 不要全局 CSS reset（复用 Tabler preflight，只写它表达不了的样式）。
- **不采纳**：其技术栈优先级（React/Vue/Tailwind/Alpine/GSAP）——本项目前端仍是 FastAPI 直发静态文件、零构建，引入框架要加一整套 Node 构建链，与本项目的演示形态不匹配。

**改动文件**：`frontend/index.html`、`frontend/app.css`；**`frontend/app.js` 未改动**。保留全部 25 个 JS 引用 id、两个 `<ul>` 容器与全部动态 class（契约校验通过）。

**视觉层次**：
- 深色底 + 三团低透明径向渐晕；顶部毛玻璃黏性导航（品牌星标 SVG + 连接状态胶囊）
- Hero：eyebrow（`实时手语识别`）→ 渐变主标题 `让手语，被看见。` → 说明文案 → 两枚模式胶囊；信息有明确的三级层次
- 工作区两栏：左侧摄像头舞台（占位态/运行态二态；运行后边框暖色描边 + `LIVE` 呼吸点；识别中边缘转青色呼吸光）；右侧识别记录（最新一条加"最新"角标 + 暖色渐变高亮，旧条目降级、字号/对比度递减）
- 状态灯从"独立的大卡片"改为底部状态条：连接/识别/置信度 + WS/帧计数并排，降低视觉权重；警告条只在非 HTTPS 显示
- 空状态：虚线容器 + 居中图标与文案，不再是一条干巴巴的"等待识别…"

**交互细节**：结果插入有 `cardIn` 上滑淡入；按钮/卡片 hover 有位移与描边变化；`focus-visible` 有暖色 focus ring；`prefers-reduced-motion: reduce` 下禁用全部动画与位移；LLM 开关在深色下检查；`refine-key` 获得聚焦态。

**验证**：
- 契约脚本：25/25 JS 引用 id 全部存在、无重复；动态 class 21/21 在 `app.css` 或 Tabler 中有样式；`#sentence-list`/`#word-list` 仍为 `<ul>`；HTML 中无 emoji；`node --check frontend/app.js` 通过
- 真实页面（HTTPS `https://127.0.0.1:8000/`）+ 无头 Edge 截图：1440×960 空状态、820×1180 平板均已确认；真实页面顶栏显示「已连接」证明 `app.js` 加载并连上 WSS
- 带示例数据的本地预览截图（临时 HTML，不进仓库）：3 条整句（含 refined / unrefined 两种）、摄像头运行态 `LIVE`、识别中青色描边，确认卡片样式与层次正常
- 未验证：真实摄像头画面（无摄像头权限）

## 2026-12-14（续）— 命名改为「无声之眼」+ 柔和界面风重设计 + 界面与交互文档【完成】

**任务**：用户要求把软件名改为「无声之眼」，前端按「柔和界面风（light / airy）」规范重做，并梳理界面清单、结构关系、交互逻辑（按“界面数量 / 关系 / 交互 / 在哪里看”框架）。

**命名**：`frontend/index.html` 的 `<title>`、顶栏品牌、hero eyebrow、favicon 改为「无声之眼 / Silent Eye」；`backend/main.py` 的 FastAPI title 与模块 docstring、`start_server.py` docstring 同步改名（后端标题需重启服务生效；静态前端即时生效）。

**视觉重设计（`frontend/index.html`、`frontend/app.css`；`app.js` 仍未改）**：
- 主题从深色改为**柔和界面风浅色**：Indigo `#6366f1` 主色、Mist `#f1f5f9` 画布、Cloud `#ffffff` 卡片、Blossom `#ec4899` 仅小面积情绪强调（eyebrow 点、LIVE 点、「最新」标签）、Mint `#10b981` 成功/识别态、Amber `#f59e0b` 仅提示/连接中/丢帧；排除纯黑文字、纯饱和大面积填充与 1px 实色描边（`app.css` 中 `1px solid` 计数 0）。
- 大圆角：卡片 24px、按钮/输入框 16px、图标/胶囊 999px；内层结果卡与视频框 20px。
- 彩色柔光阴影：卡片 rest `0 12px 32px rgba(148,163,184,.25)` / hover `0 24px 48px rgba(99,102,241,.20)`（上浮 8px，图标块 10%→16% 底色并放大 1.1，500ms）；主按钮 rest `0 10px 24px rgba(99,102,241,.25)` / hover 上浮 4px + 阴影 35% / active inset `0 4px 10px rgba(67,56,202,.28)` + scale .96（300ms）；次按钮与全屏圆按钮为柔和变体。
- 排版：Inter（本地无文件，按规范回落 Nunito / 系统字体 / 中文字体）；字重 400/500/600/700；字号 12/14/16/20/28/36、display 36/700/1.2/-0.01em、heading 28/600/1.3；中文不引入外部字体请求。
- 间距与布局：8px 基准；页面最大宽度 1200px（容器 padding 24px）；桌面 12 栏 7+5（摄像头/识别记录），≤1024px 单列；卡片内边距 32px（窄屏 24/20）；卡片/元素间距 24px；hero 与工作区间距 96px（窄屏递减）；不压缩间距换密度。
- 组件：`.soft-card`、`.btn.btn-soft-primary`、`.btn.btn-soft-secondary`、`.btn.icon-btn`、`.mode-switch`、`.form-control.refine-key`（Mist 底、focus 白底 + 4px 靛蓝 20% 外环 + 柔光）、圆角 icon chip（品牌/面板 40px、空态/占位 56px）；空状态、加载中（`#back-hint`）、错误态、disabled 状态保留并重新配色；结果卡最新一条保留「最新」标签与靛蓝渐变高亮。
- 摄像头舞台：浅色渐变占位 + 56px 圆图标；启动后显示 LIVE（Blossom 点脉冲）并沿画面边缘加靛蓝柔光；识别中（`#lamp-recog.recog`）边缘转薄荷绿柔光；停止按钮、全屏 icon 按钮使用柔和样式。
- 响应式：≤1024px 单列、视频压成横幅（高 32vh、上限 300px）；≤640px 容器 16px、卡片 20px、主标题降到 28px、模式切换占满一行、状态条纵向、操作行紧凑（CDP 390px 实测 scrollWidth=390，无横向溢出）。
- 可访问性 / 动效：保留全部原生按钮与 aria 属性，focus-visible 外环，`prefers-reduced-motion: reduce` 关闭动画与位移；动效仅 transform / opacity / box-shadow。

**界面与交互文档（新建 `docs/permanent/UI_SPEC.md`，并在 `CLAUDE.md` 文件索引与目录树登记）**：
- 界面清单与统计：1 个独立页面 `/`、0 二级页面、2 个 Tab 视图（整句/静态词）、0 自建弹窗/抽屉、1 个原生 alert（摄像头失败）、4 个条件提示层、3 个状态标记、4 个后端入口。
- 结构关系：站点地图 / 信息架构、无路由库的说明、路由表（`/`、`/static/*`、`/health`、`/ws/recog`，均无鉴权、无参数）、WebSocket 与页面关系。
- 交互逻辑：页面加载与连接、启动/停止摄像头、10fps 帧上行循环、模式切换、识别结果回显（sentence/static_word/error）、LLM 开关与 key、全屏、非 HTTPS 提示、后端对应流程（惰性加载、空闲 flush、防抖超时）；均含触发 → 判断 → 结果 → 回退 / 异常，部分附 Mermaid 流程图。
- 单页控件表、键盘/可访问性、数据传递规则（WebSocket 上行/下行字段、sessionStorage `refine_key`、无 query/params/store、服务端 `_mode`/`_refine` 全局共享的单客户端限制）。
- 「在哪里看」按 ① 产品/设计交付（本项目无 PRD/Figma/原型，规范来自用户提供的柔和风格与 CHANGELOG；`frontend-page-generator/` 是辅助参考不是产品文档，技术栈不采用）② 前端代码（index.html/app.js/app.css/backend/main.py 的职责与关键函数）③ 运行时（DevTools Network→WS、/health、Session Storage）④ 补充（无 Storybook / 无 pageflow 插件）。

**验证（实际运行）**：
- 契约：25/25 JS 引用 id 存在且无重复；动态 class 均落在 `app.css`（或 Tabler）；`#sentence-list`/`#word-list` 为 `<ul>`；HTML 无 emoji；`node --check frontend/app.js` 通过；`py_compile backend/main.py start_server.py` 通过
- 视觉实测（无头 Edge）：真实页面 `https://127.0.0.1:8000/` 空状态（1440×1000）截图确认柔和浅色、无声之眼品牌、卡片/按钮/空态；本地预览页（临时 HTML，不入库）带 3 条整句 + 摄像头运行态：桌面 1440×1000、平板 820×1180、手机 390×844（CDP 设备模拟）截图确认层次、最新高亮、LIVE/柔光；CDP 390px 量得 `scrollWidth=innerWidth=390`、越界元素 0
- 未验证：真实摄像头画面（无摄像头权限）；Inter 字体本地不可用时的实际字形（当前回落系统字体）；后端标题改名后的运行实例（需重启 server 生效）

## 2026-12-14（续）— 登录/注册、账号设置、识别历史：具备上线基础【完成】

用户要上线服务器，要求"登录界面之类的，像一个 app 一样的功能应该都要有"。本轮补上账号体系与登录保护，并补齐对应页面与文档。

**新增文件**：
- `backend/storage.py` — SQLite 存储层（Python 标准库，无新依赖）：`users`（PBKDF2-HMAC-SHA256、每用户 16 字节随机盐、310,000 次迭代）、`sessions`（只存随机 token 的 SHA-256、含过期时间）、`history`（按 user_id 隔离的识别记录）；数据库默认 `data/app.db`（`config.yaml` 的 `storage.db_path`，可用 `RS_DB_PATH` 覆盖），已加入 `.gitignore`。
- `frontend/login.html` + `login.js` — 登录/注册页（居中柔和卡片，登录/注册 Tab，客户端校验 + 服务端错误回显，注册成功自动登录）。
- `frontend/history.html` + `history.js` — 识别历史页（当前账号的记录列表、类型/时间/词 chips/修正文本或置信度、删除单条、清空全部带原生 confirm；DOM 用 textContent 构建避免 XSS）。
- `frontend/settings.html` + `settings.js` — 设置页（个人资料：显示名称；修改密码；成功/错误提示）。
- `frontend/shell.js` — 三个登录后页面共用顶栏逻辑：`/api/auth/me` 填显示名、401 跳登录、退出按钮 POST logout 后跳 `/login`。

**后端（`backend/main.py`）**：
- 页面路由守卫：`/login` 公开（已登录 303 → `/`）；`/`、`/history`、`/settings` 需登录（未登录 303 → `/login`）。
- 账号 API：`POST /api/auth/register`（用户名 3-32 位中英文/数字/_.-、密码 8-128、显示名≤32；重复 409）、`POST /api/auth/login`（失败 401；同 IP+用户名 60s 内 ≥5 次失败返回 429）、`POST /api/auth/logout`、`GET /api/auth/me`、`POST /api/auth/profile`、`POST /api/auth/password`（验证当前密码，更新后删除该用户其他会话，当前会话保留）。
- Cookie：`rs_session`，`HttpOnly; SameSite=Lax; Path=/; Max-Age=7天`（`storage.session_days`）；请求为 https 或 `RS_COOKIE_SECURE=1` 时加 `Secure`。
- 历史 API：`GET /api/history?limit=`（1-200，默认 50）、`POST /api/history`（字段校验/截断：words≤50 项×100 字符、refined≤500）、`DELETE /api/history/{id}`（按 user_id 校验，越权 404）、`DELETE /api/history`（清空当前用户）。全部执行时限定当前登录 user_id。
- WS `/ws/recog`：必须带有效 `rs_session` Cookie；未登录下发 `error: 登录已失效，请重新登录` 并以 **4401** 关闭；**新增 `_active_ws` 单会话保护**：推理线程、队列、`_mode`/`_refine` 都是进程级全局，第二个已登录用户连接会收到 `error: 服务器当前正有识别会话在进行，请稍后再试` 并以 **4409** 关闭，避免多用户帧串进同一个识别器；`finally` 释放 `_active_ws`。

**前端（工作台 + 顶栏）**：
- `index.html` 顶栏加「识别/历史/设置」导航、用户胶囊（`#nav-user-name`）、退出按钮（`#nav-logout`）；底部加载 `shell.js`。
- `app.js`：① 收到 `sentence`（整句）与通过 2.5s 去重的 `static_word` 时调用 `saveHistory()` → `POST /api/history`（失败静默、不阻塞展示）；② `ws.onclose` 收到 code **4401** 时 `location.href='/login'`，不再无限重连；③ 其余识别/模式/LLM 逻辑不变。
- `app.css`：新增导航胶囊、用户胶囊、登录卡/表单字段、历史记录卡、设置双列卡片、错误/成功提示等柔和风格组件；无 1px 实线边框、无 emoji 图标。

**文档**：重写 `docs/permanent/UI_SPEC.md`（界面清单 4 页/2 组 Tab/2 种原生对话框、站点地图、路由表含账号与历史 API、页面守卫/登录/历史/设置/WS 流程、数据字段/Cookie/SQLite/单会话边界、上线能力与未做项、在哪里看）；`ARCHITECTURE.md` 更新文件布局/WS 鉴权契约/「账号、会话与历史」章节与已知限制；`CLAUDE.md` 更新目录树（frontend 新文件、backend/storage.py、data/）。

**决策（为什么）**：
- **为什么 WS 单会话而不是无脑多用户**：TFNet 838MB + MediaPipe 状态 + 单推理线程的现有架构下，多 WS 共享识别器会串帧/串模式；进程级单槽位 + 明确 4409 错误比"看起来能多用户但结果串号"更诚实。账号/历史/设置仍可多用户并发。真正并发需要按会话隔离 VAD/缓冲/解码状态（后续工作）。
- **为什么历史写入放前端而不是推理线程**：历史应记录用户实际看到的卡片（前端有 2.5s 同词去重与 5 条截断），且不把单推理线程与 DB/多用户身份纠缠；代价是网络失败/关页可能丢记录（已文档化）。
- **为什么用 SQLite + 标准库**：当前单机部署、零新增依赖、文件即备份；密码哈希/会话 token 用标准库 `hashlib/hmac/secrets` 足够，不再引入 ORM/数据库服务。
- **为什么开放注册**：上线要能直接体验；未做邮箱验证/邀请码/关闭注册/找回密码/管理后台，已列入 `UI_SPEC.md` 第 7 节待补清单。

**验证（真实运行）**：
- 语法/契约：`py_compile backend/main.py backend/storage.py`、`node --check` 5 个 JS 文件全部通过；`index.html` 25/25 JS 引用 id 存在；新增 CSS 类均有定义；`app.css` 中 `1px solid` 计数 0。
- 接口集成（临时端口 8014 + 临时 DB）：**48 项全部 PASS**，覆盖未登录 303/401、注册校验/重复 409、Cookie `HttpOnly; SameSite=lax; Max-Age=604800; Path=/`、注册自动登录、登录成功/失败、历史新增（整句/静态词/非法 kind 400）/列表倒序/用户隔离（user2 删除 user1 记录 404）/删除单条/清空、资料修改/超长 400、改密当前密码错误 400/成功/旧密码 401/新密码可登录/其他设备会话被踢、退出后 401、WS 未登录 error+4401、WS 第二会话 error+4409、第一会话关闭后释放可重连。
- 浏览器（Edge CDP 实际交互）：登录页渲染与 Tab；在 DOM 中填表单提交登录 → 跳 `/`、顶栏显示「演示用户」/WS「已连接」/导航三项；`/history` 显示 4 条种子记录（计数「共 4 条」）；`/settings` 表单回填 `demo_*`/「演示用户」，DOM 提交改为「演示用户二号」后显示「已保存」且顶栏同步；390×844 移动端登录→主页正常且 `scrollWidth=390` 无横向溢出。截图存 `%TEMP%/auth_shots/`（临时，不入库）。
- 正式服务已重启（`start_server.py`，HTTPS，端口 8000）：`/health` OK，未登录 `GET /` → 303 `/login`，`GET /login` → 200（标题「登录 · 无声之眼」）。
- **未验证**：真实摄像头画面/实际手语识别（无摄像头权限）；公网域名 + 真实 CA 证书 + 反向代理场景；高并发/长期运行下的 SQLite 锁竞争；`RS_COOKIE_SECURE=1` 在 TLS 终止反代下的实测。

## 2026-12-14（续）— 修复 LLM 文本修正的 API Key 未生效【完成】

**发现的问题**：前端工作台开启「LLM 文本修正」并输入 DeepSeek API Key 后，后端虽然把 key 存进 `_refine["key"]`，但推理线程只把开关布尔值传给 `RealtimePipeline.feed/flush`，真正调用 `refine_text()` 时用的是 `self._api_key`——它在 `RealtimePipeline` 启动时从环境变量 `DSH_DS_KEY` 读取，没有传入前端 key。结果是：未设置服务端环境变量时，前端填写的 key 完全被忽略，`refine_text` 收到空 key 后直接返回原词序列，界面仍把这段未修正的原文当作 `refined` 展示（不是「未修正」），功能名义存在但实际不生效。

**修改**：
- `inference/realtime_pipeline.py`：`feed()` / `flush()` 新增可选参数 `api_key`，`_maybe_refine()` 使用本次调用传入的 key（未传时回落到构造时/环境变量 key）；无开关、无 key 或单词句直接返回空串 `""`，不再调用 `refine_text`。
- `backend/main.py`：推理线程的 `pipe.feed(...)` 与空闲兜底 `pipe.flush(...)` 都传入 `api_key=_refine["key"]`，使前端 WS `config` 下发的 key 真正进入 DeepSeek 请求。
- 为什么按调用传 key 而不是构造时传：Web 端 key 属于 WS 会话配置，用户可随时改/清空，构造时固定会再次漂移；调用级参数同时保留 CLI 构造时传 key 的旧用法。
- 新增 `tests/test_refine_pipeline.py`（标准库 `unittest`，stub 掉 numpy/cv2/mediapipe 依赖，不联网）：覆盖前端 key 透传到 `refine_text`（feed 与 flush）、无 key/关开关/单词句不调用、构造时 key 回落、以及 `refine_text` 的 Authorization 头与降级行为。

**验证**：
- `python3 -m unittest discover -s tests -v`：9 项全部通过（修复前 5 项因 `api_key` 参数缺失报错）。
- `python3 -m py_compile backend/main.py backend/storage.py inference/*.py src/*.py start_server.py tests/*.py`：通过。
- `node --check frontend/*.js`：6 个 JS 文件全部通过。
- 本机最小环境无 fastapi/torch/mediapipe/numpy，未做真实 DeepSeek 联网调用与真实 WS 端到端；已用 stub 单测锁定不联网分支。

## 2026-12-15 — 新增图片 / 视频识别页面与媒体识别 API【完成】

用户要求增加「视频和图片识别板块」，并要求前端风格与既有柔和界面风一致、页面逻辑自行规划。

**页面规划**：
- 顶部导航扩为「识别 / 视频 / 图片 / 历史 / 设置」；`/video`、`/image` 两个受保护独立页面（未登录 303 `/login`），复用公共顶部栏与 `shell.js`。
- `/image`：双列「上传图片 + 识别结果」卡片；点击/拖拽 JPG/PNG/WebP（≤10MB）；`predict_once` 无连续帧去抖的静态词识别；显示词/置信度/空态，确认识别后自动写历史。
- `/video`：双列「上传视频 + 识别结果」；MP4/WebM/MOV（≤30 秒、≤100MB）；整句/静态词模式切换；整句可填 LLM Key；异步任务进度条 + 按时间码排序的 `.sentence-card` / `.word-card` 结果；任务错误/无结果有独立状态。
- 视觉：沿用 `:root` token、`.soft-card`、`.mode-switch`、`.empty-hint`、`.sentence-card`、`.word-card`；新增 `.media-workspace`、`.upload-zone`、`.media-preview-frame`、`.media-result-hero`、`.media-progress-*` 等柔和风组件；无 `1px solid`、无 emoji；≤1024px 单列，390px 无横向溢出。

**后端**：
- 新增 `backend/media.py`：图片/视频上传校验、图片一次性识别、视频异步任务（内存任务表 TTL 3600s/上限 200 条）、媒体槽位互斥、识别结果写历史、临时文件清理。
- `backend/main.py`：新增 `/video`、`/image` 页面路由；`POST /api/media/image`、`POST /api/media/video`、`GET /api/media/video/{job_id}`；活跃摄像头 WS 或媒体槽位占用时返回 409；媒体忙时 WS 发 error + `close(4409)`。
- `inference/static_yolo.py`：新增 `predict_once()`（取最高置信度框，阈值 0.5，不做连续帧防抖），原 `infer()` 不变。
- 视频任务：整句模式独立 `RealtimePipeline`，静态模式独立 `StaticYOLO`；后台线程约 10fps 采样，逐帧更新进度；结果写历史；临时文件处理完删除；`api_key` 仅随本次任务传递、不落库/不日志。
- 依赖：`requirements.txt` 增加 `python-multipart>=0.0.20`（本机实测 0.0.32）。
- **静态词去重修正**：真实 4 秒静止视频测试发现原按 2 秒间隔会重复输出同一词；改为「连续同一词只输出一次，连续约 2 个采样帧（0.2s）无词后再次出现同词才视为新手势」，并同步更新测试期望。

**测试与验证**：
- 后端 agent 与本机复核：`python -m unittest discover -s tests -v` **36 项全部通过**（新增 `tests/test_media.py` 27 项 + 原 LLM key 测试 9 项）；`py_compile`、6 个前端 JS `node --check` 均通过。
- 本地 8011 临时服务真实 HTTP：注册/登录 → 图片 L1290 真图返回 `word=时间/时候`、`conf≈0.92`、`saved=true` → 4 秒 WebM 视频静态模式只输出 1 条、整句模式任务 `done` 且写历史。
- Edge CDP 真机交互：图片页选图→预览→识别→结果（含「已保存到历史」）；视频页选 WebM→静态词结果 1 条→进度条可见→整句模式渲染 `.sentence-card`；图片/视频页 1440×1000 桌面与 390×844 移动截图检查通过，`scrollWidth=innerWidth=390`。
- 截图存 `%TEMP%/media_test/shots/`（临时，不入库）。

**部署记录（2026-12-15 16:52 已完成）**：
- 安全组放行当前出口 IP 后，SSH 恢复；已备份原文件到 `/opt/backups/silenteye-media-20261215.tar.gz`，上传功能代码、安装 `python-multipart` 0.0.32、将生产 nginx `client_max_body_size` 从 16m 调到 128m 并 reload，重启 `silenteye`。
- 线上健康检查正常，`/image`、`/video` 页面和 `/static/image.js`、`/static/video.js`、`/static/app.css` 均可经 HTTPS 访问；未登录访问仍 303 `/login`。
- 线上上传验证时检测到浏览器里已打开的 `/` 识别页持有 WebSocket 单会话，图片/视频接口按设计返回 409「摄像头识别会话正在进行」；测试账号已清理。关闭该识别页标签即可使用媒体识别。
- 演示样本验证（2026-12-15）：`CSL_basic_dataset/朋友.mp4`（3.08 秒真人手语，标签「朋友」）在生产服以「整句识别」模式实测 `done`，结果 `words: ["朋友", "。"]`、`saved: true`，与标签一致；CSL basic 词视频在静态词模式下未检出（模型领域不同），演示请用整句模式。整句样本 `CSL-Daily S000000_P0008_T00`（58 帧/25fps，标注「你们好！」）由原始帧合成 MP4，生产服整句模式实测 `done`，`duration: 2.32`，`words: ["你们", "好", "。"]`、`saved: true`，完整正确。
- 视频任务每次新建模型实例，连续上传视频会重复加载 TFNet（约 10 秒）；任务结果仅内存，重启丢失；真实连续手语视频的识别质量未重新评测（本次只验证媒体链路）。
