# Part B Report: Gemma 3 270M LoRA for SVG Logos

## Summary

I treated the provided `student_kit/` as unavailable and implemented the full
pipeline in this repository: reward function, PEFT LoRA training loop,
self-evaluation, examples, and report.

The base model was `google/gemma-3-270m`, downloaded from ModelScope into
`../models/gemma-3-270m`.  The submitted adapter was trained on the 219 public
training examples and selected by validation loss on the 17 public validation
examples.

| model | mean reward | validity | safety | geometry | palette | prompt |
|---|---:|---:|---:|---:|---:|---:|
| base Gemma 3 270M | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| LoRA finetuned | 0.1023 | 0.1176 | 0.0965 | 0.1009 | 0.1176 | 0.0363 |
| delta | +0.1023 | +0.1176 | +0.0965 | +0.1009 | +0.1176 | +0.0363 |

The result is a small but real improvement: the base model never emitted a
parseable SVG in this fixed decoding setting, while the adapter emitted a
complete SVG for 2 of 17 validation prompts.  Most LoRA outputs still failed by
not closing XML tags before the generation limit, so the model learned SVG
syntax patterns but not reliable completion.

## Reward Design

The reward is implemented in `student_kit/reward.py` and re-exported by
`reward.py`.  It returns a 0..1 scalar plus a breakdown.

The main components are:

- `validity` checks for one complete `<svg>...</svg>` document, XML parseability,
  SVG root, `xmlns`, `viewBox="0 0 256 256"`, and at least a few vector shapes.
- `safety` rejects active or external content such as scripts, images, remote
  URLs, `foreignObject`, and invalid hex colors such as `#G9A32A`.
- `geometry` checks that element counts are reasonable, shape types are not too
  one-note, coordinates mostly stay near the 256x256 canvas, and numeric spread
  is not degenerate.
- `palette` rewards a small cohesive palette, use of fill/stroke, and gradients.
- `prompt` is a deliberately lightweight lexical proxy: color words and common
  shape/element words in the prompt should have corresponding SVG evidence.
- `anti_degenerate` penalizes very short/long outputs, repeated characters, low
  character entropy, and domination by a single shape type.

I weighted validity most heavily because invalid XML is unusable regardless of
visual intent.  Prompt coverage is intentionally lower weight because it is easy
to Goodhart with superficial keywords.

As a sanity check, the Sonnet target SVGs in `valid.jsonl` score high under this
reward: mean `0.9058`, min `0.8696`, max `0.9381`.

## Training

Training used supervised fine-tuning with masked prompt loss, not RL.  The reward
was used as the proxy metric for self-evaluation and qualitative selection; the
adapter checkpoint itself was selected by validation loss to avoid overfitting to
my hand-written reward too aggressively.

Key hyperparameters are exactly recorded in `train_config.yaml`:

- LoRA rank `r=16`, alpha `32`, dropout `0.05`
- target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
- learning rate `2e-4`, weight decay `0.01`
- batch size `1`, gradient accumulation `8`
- max sequence length `4096`; all 236 public examples fit under this limit
- early stopping patience `4` validation checks

Best validation loss was reached at step 195:

| step | epoch | valid loss |
|---:|---:|---:|
| 15 | 1 | 1.0331 |
| 60 | 3 | 0.7533 |
| 120 | 5 | 0.6953 |
| 180 | 7 | 0.6775 |
| 195 | 7 | 0.6760 |
| 255 | 10 | 0.6819 |

Early stopping triggered after step 255.

## Self-Evaluation

The fixed generation settings are in `train_config.yaml`:

- greedy decoding (`do_sample: false`)
- `max_new_tokens: 1200`
- repetition penalty `1.05`

Base model behavior was very poor for this task.  It did not start with SVG and
mostly repeated generic words such as `logo`, so every base output failed XML
parsing.

The LoRA model always started with `<svg`, showing that SFT taught the output
format.  However, only 2 of 17 generations contained a complete closing `</svg>`
within 1200 tokens.  The other 15 were partial SVG-like strings, usually ending
inside an open tag or repeated shape pattern.

Examples:

- Failed base example: `examples/00_base.txt`
- Failed finetuned example with SVG-like but unclosed output: `examples/00_finetuned.txt`
- Successful finetuned SVG: `examples/11_finetuned.svg`, reward `0.9048`
- Successful but imperfect SVG with invalid hex color penalty:
  `examples/15_finetuned.svg`, reward `0.8350`

## Analysis

The improvement is small but meaningful.  A 270M base model without instruction
tuning is not naturally an SVG generator under this prompt format; supervised
LoRA moved it from no parseable SVGs to occasional complete SVGs and consistent
SVG openings.  The main bottleneck is termination and structural consistency,
not the ability to memorize individual SVG tokens.

The model also learned some bad local patterns from the data: repeated shapes,
large background rectangles, and invalid pseudo-colors.  This is visible in the
successful examples too.  The reward catches some of these issues, but it still
overestimates simple parseable SVGs that are visually repetitive or poorly
aligned with the prompt.  This is exactly the proxy-metric risk: validity and
geometry can improve while real logo quality remains weak.

The most likely next improvements would be:

- train with a stop token or custom `</svg>` stopping criterion and include
  `</svg>` completion examples more explicitly;
- add a small synthetic auxiliary set of minimal valid SVG logos to teach closure;
- lower the learning rate or use a smaller rank after the model learns the format,
  because later validation loss flattened while generations remained repetitive;
- use a reward term that validates CSS color values and repeated identical
  elements more strongly during model selection.

## Reproducibility

The adapter files are in `adapter/`:

- `adapter/adapter_config.json`
- `adapter/adapter_model.safetensors`
- `adapter/train_metrics.json`

The main output file is `results.json`.  The exact environment is documented in
`requirements.txt` and the README.  The scripts require CUDA and intentionally do
not fall back to CPU.
