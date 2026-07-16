# Part B 报告：用于 SVG Logo 生成的 Gemma 3 270M LoRA

## 摘要

本仓库实现了完整流程：奖励函数、PEFT LoRA 训练循环、自评估、样例生成、SVG 渲染以及报告。

初始 SFT 训练在 17 个验证 prompt 中只生成了 2 个完整 SVG，不少输出没能正确闭合标签。于是又加了一轮可渲染性训练，训练目标是从原始 assistant SVG 中提取出的紧凑版本：只保留少量安全且可见的图形元素，固定 `viewBox="0 0 256 256"`，并显式写出闭合标签 `</svg>`。这轮训练之后，17 个验证 prompt 全部生成了完整 SVG。


| 模型                | 平均奖励    | 完整 SVG 数 | 有效性     | 安全性     | 几何      | 调色板     | prompt  |
| ----------------- | ------- | -------- | ------- | ------- | ------- | ------- | ------- |
| base Gemma 3 270M | 0.0000  | 0/17     | 0.0000  | 0.0000  | 0.0000  | 0.0000  | 0.0000  |
| LoRA finetuned    | 0.8942  | 17/17    | 1.0000  | 1.0000  | 0.9100  | 0.8912  | 0.2742  |
| delta             | +0.8942 | +17      | +1.0000 | +1.0000 | +0.9100 | +0.8912 | +0.2742 |


生成的 SVG 放在 `examples/`，每个 finetuned SVG 都渲染成了 PNG，放在 `renders_renderable/`，其中 `contact_sheet.png` 是 17 个渲染结果的总览图。

## 奖励设计

奖励函数实现在 `student_kit/reward.py` 中，由 `reward.py` 重新导出，返回一个 0 到 1 之间的标量分数以及对应的分项解释，主要包含以下几项：

- `validity`：是否存在完整的 `<svg>...</svg>` 文档、XML 能否解析、根节点是不是 SVG、有没有 `xmlns`、是否用了 `viewBox="0 0 256 256"`，以及是否包含若干向量图形元素。
- `safety`：拒绝脚本、图片、远程 URL、`foreignObject` 之类的主动或外部内容，也拒绝像 `#G9A32A` 这样的非法十六进制颜色。
- `geometry`：元素数量是否合理、图形类型是否过于单一、坐标是否大致落在 256x256 画布内、数值分布是否退化。
- `palette`：奖励小而协调的调色板、fill/stroke 的合理使用，以及渐变。
- `prompt`：一个比较简单的词法指标，看 prompt 里出现的颜色词和常见形状/元素词是否在 SVG 里有对应证据。
- `anti_degenerate`：惩罚过短或过长的输出、重复字符、低字符熵，以及被单一图形类型主导的结果。

最终分数按以下权重加权：

```text
total =
  0.30 * validity
+ 0.18 * safety
+ 0.20 * geometry
+ 0.14 * palette
+ 0.10 * prompt
+ 0.08 * anti_degenerate
```

如果 `validity < 0.45` 或 `safety < 0.60`，总分会再乘以 `0.45` 作为惩罚。有效性给了最高权重，毕竟非法 XML 不管视觉意图如何都用不了；prompt 覆盖率权重较低，因为这个指标太容易被表面关键词糊弄过去。

## 训练

训练用的是带 prompt loss mask 的监督微调，不是 RL。奖励函数只作为自评估阶段的代理指标使用，adapter checkpoint 按验证 loss 挑选。

关键超参数记录在 `train_config.yaml` 中：

- LoRA rank `r=16`，alpha `32`，dropout `0.05`
- target modules：`q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate_proj`、`up_proj`、`down_proj`
- learning rate `2.5e-4`，weight decay `0.01`
- batch size `1`，gradient accumulation `8`
- 最大序列长度 `2048`
- early stopping patience 为 `5` 次验证检查
- greedy decoding，`max_new_tokens: 900`，repetition penalty `1.12`

最佳验证 loss 出现在 step 135：


| step | epoch | valid loss |
| ---- | ----- | ---------- |
| 15   | 1     | 0.9057     |
| 45   | 2     | 0.7258     |
| 75   | 3     | 0.6863     |
| 105  | 4     | 0.6678     |
| 135  | 5     | 0.6648     |
| 210  | 8     | 0.7001     |


训练在 step 210 之后触发了 early stopping。

## 自评估

最终评估用 17 个验证 prompt、greedy decoding，并加了一个只在评估时用的停止条件：生成中一旦出现 `</svg>` 就停止。这个条件不会替模型补标签，只是在模型自己写完闭合标签后不再浪费 token 继续生成。

base 模型在这个任务上表现很差：17 个输出里没有一个是完整 SVG，所有奖励分项都是 0。最终的 LoRA adapter 对每个验证 prompt 都能输出完整 SVG：

- 完整 finetuned SVG：17/17
- 非空 PNG 渲染：17/17
- finetuned 平均奖励：0.8942
- finetuned 奖励范围：0.8581–0.9069

## 分析

第一轮训练让模型学会了起手写 SVG，但经常收不了尾。第二轮训练换的是目标数据的分布——更短的样例、更少的图形元素、固定的画布元数据、显式闭合标签，模型结构本身没有变。这个改动正好对上了主要的失败模式，效果也比较明显：从偶尔能生成完整 SVG，变成稳定生成可渲染输出。

视觉质量还比较一般，有些输出更像是抽象徽章或简单几何标记，跟 prompt 的对应关系不强。奖励函数目前也会给简单但合法的 SVG 打偏高的分，而不是真正有描述性的 logo 设计。不过对于 Part B 里"设计程序化代理指标并微调 SVG 生成器"这个目标，最终 adapter 已经做到了稳定可渲染。

## 可复现性

所需提交文件均已包含：

- `adapter/adapter_config.json`
- `adapter/adapter_model.safetensors`
- `reward.py`
- `train_config.yaml`
- `results.json`
- `report.md`

额外的可复现与检查文件包括：

- `scripts/make_compact_data.py`
- `data/train_compact.jsonl`
- `data/valid_compact.jsonl`
- `examples/*.svg`
- `renders_renderable/*.png`
- `renders_renderable/contact_sheet.png`

这些脚本需要 CUDA，没有提供 CPU fallback。