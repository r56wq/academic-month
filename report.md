# Part B Report: Gemma 3 270M LoRA for SVG Logos

## Summary

I treated the provided `student_kit/` as unavailable and implemented the full
pipeline in this repository: reward function, PEFT LoRA training loop,
self-evaluation, example generation, SVG rendering, and report.

The base model was `google/gemma-3-270m`, downloaded from ModelScope into
`../models/gemma-3-270m`.  The submitted adapter was trained in a CUDA-only
conda environment named `academic-month-gemma`.

After an initial SFT run produced only 2 complete SVGs out of 17 validation
prompts, I added a second-stage renderability pass.  That pass trained on compact
SVG targets derived from the original assistant SVGs: a small number of safe
visible shapes, fixed `viewBox="0 0 256 256"`, and an explicit closing `</svg>`.
The final model generated complete SVGs for all 17 validation prompts.

| model | mean reward | complete SVGs | validity | safety | geometry | palette | prompt |
|---|---:|---:|---:|---:|---:|---:|---:|
| base Gemma 3 270M | 0.0000 | 0/17 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| LoRA finetuned | 0.8942 | 17/17 | 1.0000 | 1.0000 | 0.9100 | 0.8912 | 0.2742 |
| delta | +0.8942 | +17 | +1.0000 | +1.0000 | +0.9100 | +0.8912 | +0.2742 |

The generated SVGs are in `examples/`, and every finetuned SVG was rendered to
PNG in `renders_renderable/`.  `renders_renderable/contact_sheet.png`
is a visual overview of the 17 rendered outputs.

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
- `prompt` is a lightweight lexical proxy: color words and common shape/element
  words in the prompt should have corresponding SVG evidence.
- `anti_degenerate` penalizes very short/long outputs, repeated characters, low
  character entropy, and domination by a single shape type.

I weighted validity most heavily because invalid XML is unusable regardless of
visual intent.  Prompt coverage is intentionally lower weight because it is easy
to Goodhart with superficial keywords.

## Training

Training used supervised fine-tuning with masked prompt loss, not RL.  The reward
was used as the proxy metric for self-evaluation; the adapter checkpoint was
selected by validation loss.

Key hyperparameters are recorded in `train_config.yaml`:

- LoRA rank `r=16`, alpha `32`, dropout `0.05`
- target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
- learning rate `2.5e-4`, weight decay `0.01`
- batch size `1`, gradient accumulation `8`
- max sequence length `2048`
- early stopping patience `5` validation checks
- greedy decoding with `max_new_tokens: 900` and repetition penalty `1.12`

Best validation loss was reached at step 135:

| step | epoch | valid loss |
|---:|---:|---:|
| 15 | 1 | 0.9057 |
| 45 | 2 | 0.7258 |
| 75 | 3 | 0.6863 |
| 105 | 4 | 0.6678 |
| 135 | 5 | 0.6648 |
| 210 | 8 | 0.7001 |

Early stopping triggered after step 210.

## Self-Evaluation

The final evaluation used the 17 validation prompts, greedy decoding, and an
evaluation-time stopping criterion that stops generation once `</svg>` appears.
This does not add or repair SVG tags; it only avoids wasting tokens after a
model-generated closing tag.

Base model behavior remained poor for this task: 0 of 17 base outputs were
complete SVGs, so all reward components were 0.  The final LoRA adapter emitted a
complete SVG for every validation prompt:

- complete finetuned SVGs: 17/17
- rendered nonblank PNGs: 17/17
- finetuned mean reward: 0.8942
- finetuned reward range: 0.8581 to 0.9069

## Analysis

The first training run taught the model to begin SVG documents, but it often
failed to terminate them.  The second renderability pass changed the target
distribution rather than the model architecture: shorter examples, fewer shapes,
fixed canvas metadata, and explicit closure.  That directly addressed the main
failure mode and moved the result from occasional complete SVGs to consistent
renderable outputs.

The visual quality is still simple.  Several outputs are abstract badges or
minimal geometric marks rather than rich prompt-specific logos.  The reward also
still overvalues simple valid SVGs compared with truly descriptive logo design.
However, for the Part B objective of a programmatic proxy metric plus a
fine-tuned SVG generator, the final adapter now satisfies the practical
renderability requirement.

## Reproducibility

The required submission files are present:

- `adapter/adapter_config.json`
- `adapter/adapter_model.safetensors`
- `reward.py`
- `train_config.yaml`
- `results.json`
- `report.md`

Additional reproducibility and inspection files:

- `scripts/make_compact_data.py`
- `data/train_compact.jsonl`
- `data/valid_compact.jsonl`
- `examples/*.svg`
- `renders_renderable/*.png`
- `renders_renderable/contact_sheet.png`

The scripts require CUDA and intentionally do not fall back to CPU.
