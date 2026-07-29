# Qwen3-TTS Base SFT 能力退化诊断

日期：2026-07-17

## 1. 结论摘要

Qwen3-TTS Base 在当前 `v2` 代码中经过 SFT 后能力明显下降，并不只是
`text_projection` 或 codec-0 loss mask 两个问题造成的。

当前最主要的原因有三类：

1. `sub-talker` 的 hidden state 与目标 codec 帧仍然错位一帧，训练时存在标签泄漏，
   且训练协议与推理协议不一致。
2. 仓库内可见的训练使用极少、极窄的数据对 1.7B 模型进行全参数更新，同时学习率
   偏高、没有 warmup、没有通用数据回放或 KL 约束，容易产生灾难性遗忘。
3. 公开 SFT 脚本并不等价于论文所说的完整后训练流程。论文模型在大规模预训练之后
   还经过 DPO、GSPO 和 lightweight speaker fine-tuning，而当前实现是直接对 talker 和
   code predictor 做全参数 AdamW SFT。

已经修复的两个问题是有效修复，但还不足以保证 SFT 正常：

- 文本 embedding 必须经过 `talker.text_projection(...)`。
- 手动切分 `inputs_embeds[:, :-1]` 和 `labels[:, 1:]` 后，不能再让
  Transformers 的 causal LM loss 做第二次 shift。当前显式 CE 的方向是正确的。

## 2. 尚未修复的关键 bug：sub-talker 错位

问题代码位于：

- `verl/workers/engine/fsdp/transformer_impl.py:127`
- `recipe/qwen3_tts/grpo_trainer.py:477`

当前 SFT 实现：

```python
hidden_states = outputs.hidden_states[0][-1]
talker_hidden_states = hidden_states[codec_mask[:, :-1]]
talker_codec_ids = codec_ids[codec_mask]
```

假设第 `p` 个序列位置是第一帧音频，codec-0 的正确自回归关系是：

```text
hidden[p - 1] -> codec_0[p]
```

但是当前 sub-talker 实际使用的是：

```text
hidden[p] -> codec_1_to_15[p]
```

`hidden[p]` 已经读入了第 `p` 帧全部 16 层真实 codec embedding，包括 sub-talker
需要预测的目标。因此这里会产生标签泄漏。训练 loss 可能正常下降，但推理时不存在这些
当前帧真值，导致明显的 train/inference mismatch。

Qwen3-TTS 推理时的真实过程是：

1. talker 用前一位置 hidden 预测当前帧 codec-0。
2. code predictor 使用该 `past_hidden` 和刚生成的 codec-0，预测当前帧 codec 1 到 15。
3. 当前帧全部 16 层 codec embedding 求和后，作为下一次 talker 自回归输入。

在当前 `outputs` 长度为 `T - 1` 的实现下，正确对齐应类似：

```python
target_codec_mask = codec_mask[:, 1:]
talker_hidden_states = hidden_states[target_codec_mask]
talker_codec_ids = codec_ids[:, 1:][target_codec_mask]
```

这会建立正确关系：

```text
hidden[p - 1] -> codec_1_to_15[p]
```

### 2.1 Base 模型实测

使用原始 `Qwen3-TTS-12Hz-1.7B-Base` 和仓库中全部 8 条数据进行只读前向测试：

```text
样本数                              8
音频 codec 帧数                     674
codec-0 loss                        1.50898
当前 v2 sub-talker loss             6.41708
推理协议对齐后的 sub-talker loss     5.64965
当前 v2 总 loss                     3.43411
对齐后的总 loss                     3.20388
```

未经 SFT 的 Base 模型本身就在推理协议对齐后得到明显更低的 sub-talker loss，说明这个
错位问题不是单纯的理论推断。

## 3. audio-only loss 的正确含义

对于 Qwen3-TTS，文本是条件输入，输出目标是 audio codec。因此只在 audio codec 位置
计算 codec CE 是正确设计，不应对输入文本位置计算 codec CE。

当前 codec-0 的实际监督 mask 是：

```python
codec_loss_mask = codec_0_labels[:, 1:].ne(-100)
```

batch 中的通用 `loss_mask` 主要用于 verl 的 token 数量统计和 micro-batch loss 归一化，
不是决定模型学习哪些 token 的唯一位置。

需要特别注意 EOS：

```python
codec_0_labels[..., audio_end_position] = codec_eos_token_id
```

EOS 必须保留在监督中。如果“只计算 audio”被实现成直接使用 `codec_mask`，从而把 EOS
排除，模型会更容易出现：

- 不生成结束 token；
- 一直生成到 `max_new_tokens`；
- 语速和时长漂移；
- 重复或长尾噪声。

因此正确目标是“audio codec 帧加 EOS”，不是严格意义上的“只有 codec 帧”。

## 4. 数据规模与灾难性遗忘

仓库中可见的完整 SFT 日志使用：

```text
数据条数                 8
总音频时长               53.63 秒
音频时长范围             4.27 到 10.75 秒
不同参考音频数           1
不同意图数               1
训练内容                 全部为查询银行账户余额
```

对应日志：

```text
logs/sft_full_20260623_1408/run_sft_full.log
```

该实验的主要训练配置为：

```text
模型                     Qwen3-TTS-12Hz-1.7B-Base
全局 batch size          1
optimizer step           8
学习率                   2e-5
学习率调度               constant
warmup                   0
weight decay             0.01
梯度裁剪                 1.0
训练前梯度范数           39.5 到 80.5
```

也就是说，每一步都处于强梯度裁剪状态，并使用固定学习率更新整个 talker 和 code
predictor。即使只有 8 个 optimizer step，也已经足以影响模型原有分布。

对原始 Base 与 `global_step_8` checkpoint 的权重进行只读比较：

```text
匹配权重张量数                     480
参数总数                           1,928,677,440
发生 bf16 数值变化的参数数         562,036,817
发生变化的参数比例                 29.14%
全局相对 L2 变化                   0.0717%
部分 code predictor 权重相对变化   约 0.3% 到 1%
```

虽然全局 L2 变化看起来不大，但生成模型对 code predictor、EOS、时长和采样分布的小幅
偏移非常敏感。8 步内让超过 5.6 亿个 bf16 参数发生变化，足以造成明显的生成退化。

## 5. 训练配置过于激进

当前 `v2` 默认配置位于：

```text
recipe/qwen3_tts/run_qwen3_tts_sft_fsdp.sh
```

主要默认值为：

```bash
TRAIN_BATCH_SIZE=2
MICRO_BATCH_SIZE_PER_GPU=1
LR=2e-5
TOTAL_EPOCHS=3
```

Qwen3-TTS 官方 finetuning README 后来给出的示例已经调整为：

```text
batch size = 32
learning rate = 2e-6
epochs = 10
```

这至少说明官方也观察到了原始 `2e-5` 配置的稳定性问题。对于只有几十分钟甚至几十秒
的单说话人数据，`2e-6` 仍不一定足够保守，应通过 `1e-7`、`3e-7`、`1e-6` 等配置
做短程扫描，并直接评估生成结果，而不是只看训练 loss。

## 6. 论文训练流程与公开脚本不同

Qwen3-TTS Technical Report 描述的训练流程包括：

1. 超过 500 万小时的多语言 General Stage 预训练。
2. 使用高质量数据进行 continual pre-training。
3. 将最大长度从 8,192 扩展到 32,768 的长上下文训练。
4. 基于人工偏好数据的 DPO。
5. 使用规则奖励的 GSPO。
6. 最后的 lightweight speaker fine-tuning。

论文没有说明第 6 步等价于公开 `sft_12hz.py` 中对全部 talker 和 code predictor 参数
执行 AdamW，也没有公开内部 speaker SFT 的数据混合、冻结策略、KL 约束、学习率或训练
步数。

因此，不能根据论文中 target-speaker 模型保持多语言能力的结果，推断公开全参数 SFT
脚本也会自动保留这些能力。

当前 `v2` SFT 没有：

- 原始多语言 TTS 数据 replay；
- Base 模型 KL 约束；
- 参数 L2 anchor；
- 通用能力验证集；
- instruction/control 数据；
- 长文本数据；
- checkpoint early stopping。

在这种目标下，训练只要求模型更好地拟合当前单说话人、单领域数据，没有任何 loss 项
要求它保留原来的跨语言、长文本、韵律多样性和指令控制能力。

## 7. 评测协议可能放大“能力下降”

Base voice clone 与导出后的 custom voice 使用的条件形式不同：

- Base voice clone 在推理时运行 speaker encoder。
- custom voice 把 speaker embedding 写入
  `talker.model.codec_embedding.weight[speaker_id]`，然后删除 speaker encoder。

如果直接比较 Base zero-shot voice clone 与 SFT custom voice，结果同时包含：

1. SFT 权重变化；
2. Base/custom-voice 条件协议变化；
3. speaker embedding 导出变化；
4. 随机采样差异。

建议增加一个零训练基线：直接从原始 Base 导出 custom voice，只写入相同 speaker
embedding，不进行任何 SFT。随后比较：

```text
Base zero-shot voice clone
Base -> custom voice，无训练
修复对齐后的 SFT custom voice
当前 v2 SFT custom voice
```

这样可以区分是导出/推理协议问题，还是 SFT 真正破坏了模型。

## 8. 建议的修复与实验顺序

### 8.1 第一优先级：修复对齐并从 Base 重训

同时修改：

- `verl/workers/engine/fsdp/transformer_impl.py`
- `recipe/qwen3_tts/grpo_trainer.py`

不要从已使用错误 sub-talker 目标训练过的 checkpoint 继续训练，应重新从原始 Base
开始。

### 8.2 降低更新强度

建议先做学习率扫描：

```text
1e-7
3e-7
1e-6
2e-6
```

同时：

- 使用 3% 到 5% warmup；
- 增大有效 batch；
- 每隔固定 optimizer step 保存 checkpoint；
- 不要默认训练满多个 epoch；
- 以生成评测选择 checkpoint。

### 8.3 增加能力保持约束

至少选择一种：

- 混入一定比例的通用、多语言、长文本 TTS 数据；
- 对通用 prompt 使用 Base 模型 KL；
- 对训练参数添加相对于 Base 权重的 L2 anchor；
- 使用 LoRA 或只训练少量适配层；
- 冻结 text embedding、text projection 或部分底层 talker；
- 只做 speaker embedding 注入，先验证是否已经满足需求。

具体冻结范围应通过消融实验决定，不能假设全参数更新一定优于 speaker embedding 或
LoRA。

### 8.4 建立双验证集

训练中同时评估：

1. 目标说话人验证集：测试音色、自然度和目标领域效果。
2. 通用能力验证集：测试未见中文、英文、长文本、标点、数字、跨语言和 EOS。

至少记录：

```text
CER/WER
speaker similarity
EOS 命中率
生成长度/目标长度比
重复率
UTMOS 或其他自然度指标
codec-0 loss
对齐后的 sub-talker loss
```

## 9. 建议的最小消融矩阵

| 实验 | sub-talker 对齐 | LR | 参数策略 | 通用 replay/KL | 目的 |
| --- | --- | ---: | --- | --- | --- |
| A | 原始错误实现 | 2e-5 | 全参数 | 无 | 复现当前退化 |
| B | 修复 | 2e-5 | 全参数 | 无 | 单独验证对齐修复 |
| C | 修复 | 2e-6 | 全参数 | 无 | 验证学习率影响 |
| D | 修复 | 1e-7 到 1e-6 | LoRA/部分冻结 | 无 | 验证参数更新范围 |
| E | 修复 | 低 LR | 全参数或 LoRA | 有 | 验证能力保持 |
| F | 不训练 | 0 | 只写 speaker embedding | 不适用 | 控制导出协议变量 |

所有实验必须从同一个原始 Base checkpoint 开始，并使用相同推理参数、固定随机种子和
同一组评测文本。

## 10. 外部证据

- Qwen3-TTS Technical Report：<https://arxiv.org/abs/2601.15621>
- 官方仓库 fine-tuning 后音频逐 epoch 加速的问题：
  <https://github.com/QwenLM/Qwen3-TTS/issues/179>
- 官方仓库 SFT 后 speaker similarity 下降的问题：
  <https://github.com/QwenLM/Qwen3-TTS/issues/314>
- 官方仓库 label alignment 修复 PR：
  <https://github.com/QwenLM/Qwen3-TTS/pull/278>
- 官方仓库低质量/噪声输出讨论：
  <https://github.com/QwenLM/Qwen3-TTS/issues/39>

## 11. 最终判断

当前能力退化不是单一原因，而是以下因素叠加：

```text
sub-talker 错一帧
    + 极小且单一的数据
    + 全参数更新
    + 偏高固定学习率
    + 无 warmup
    + 无 replay/KL/参数锚定
    + 无通用能力验证和 early stopping
```

其中，sub-talker 对齐是需要优先修复的确定性代码问题；数据、学习率和能力保持约束是
即使修复代码后仍必须处理的训练问题。只修 `text_projection` 和 codec-0 audio mask，
无法解决当前 SFT 的整体退化。
