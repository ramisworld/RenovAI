# RenovAI Research Paper

This repository contains the public research write-up for **RenovAI**, an Australian renovation and painting assistant fine-tuned from **Qwen3-4B-Instruct-2507**.

The actual RenovAI source code, training notebooks, model files, and implementation repo are private. This public repository exists to showcase the research, methodology, results, and technical process behind the project.

## Paper

**Fine-Tuning Qwen3-4B for an Australian Renovation & Painting Assistant Using Synthetic Data and G-Eval-Style LLM Judging**

## What is RenovAI?

RenovAI is a domain-specialised AI assistant focused on Australian residential painting and surface preparation.

It was designed to help with:

* Interior and exterior painting
* Surface prep
* Decks and fences
* Product recommendations
* Paint defects and troubleshooting
* Safety-sensitive DIY questions

## Research Goal

The goal was to test whether a smaller open-source model could be adapted into a useful domain assistant using:

```text
Synthetic data → LoRA fine-tuning → benchmark evaluation → LLM-as-judge scoring
```

## Model

```text
Base model: unsloth/Qwen3-4B-Instruct-2507
Fine-tuning method: LoRA
Framework: Unsloth
GPU: RTX 3090
```

## Dataset

The training data was fully synthetic and generated using **GPT-5-mini** as a teacher model.

```text
Examples: 552
Domain: Australian painting and renovation
Format: Chat-style JSONL
Identity/safety data: ~11%
Human-written examples: 0
```

The dataset covered painting workflows, product advice, safety refusals, troubleshooting, planning, and identity/jailbreak resistance.

## Training Run

```text
Training steps: 414
Training time: 569.52 seconds
Final loss: 0.2959
```

The model was trained using `train_on_responses_only`, meaning only assistant responses were optimised. This helped focus the model on the desired RenovAI behaviour rather than learning to imitate user prompts.

## Evaluation

RenovAI was evaluated against the base model using a **G-Eval-style LLM-as-judge pipeline**.

The benchmark used:

```text
60 Australian painting questions
6 painting subcategories
4 scoring criteria
GPT-5-mini as judge
```

The criteria were:

* Correctness
* Helpfulness
* Coherence
* Australian domain alignment

## Results

| Criterion        | Base Qwen3-4B | Fine-tuned RenovAI |
| ---------------- | ------------: | -----------------: |
| Correctness      |      2.18 / 5 |           3.17 / 5 |
| Helpfulness      |      1.93 / 5 |           3.02 / 5 |
| Coherence        |      2.68 / 5 |           4.17 / 5 |
| Domain alignment |      2.20 / 5 |           3.67 / 5 |

The fine-tuned model improved across every measured category, with the strongest gains in structure, clarity, and Australian-specific painting advice.

## Key Findings

* Small open-source models can be meaningfully specialised with a focused synthetic dataset.
* LoRA fine-tuning was enough to shift the model’s behaviour toward Australian painting advice.
* Too much identity data caused overfitting, while ~11% identity/safety data worked better.
* LLM-as-judge evaluation gave a practical way to compare the base and fine-tuned models.
* The fine-tuned model produced more structured, local, and safety-aware answers.

## Limitations

* The dataset was fully synthetic.
* No expert human painter evaluated the outputs.
* GPT-5-mini was used as both teacher and judge, which may introduce bias.
* The project currently focuses only on painting and surface preparation.
* GGUF export was not completed during this experiment.

## Future Work

* Expand RenovAI into tiling, flooring, carpentry, and broader renovation tasks.
* Add expert human evaluation from Australian tradespeople.
* Test independent judge models.
* Improve deployment and inference tooling.
* Run deeper safety and jailbreak testing.

## Status

```text
Research paper: public
Source code: private
Training notebooks: private
Model files: private
Implementation repo: private
```

This repository is a public research showcase for RenovAI, not the production codebase.
