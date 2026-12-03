# VIKON

**Beyond Visual Hallucinations: Benchmarking Video Understanding via Knowledge Conflicts**

<p align="center">
  <a href="https://arxiv.org/abs/2612.03202">
    <img src="https://img.shields.io/badge/Paper-arXiv%3A2612.03202-brown?style=flat&amp;logo=arxiv" alt="arXiv Paper">
  </a>
  <a href="https://huggingface.co/datasets/KhalilJay/VIKON">
    <img src="https://img.shields.io/badge/Hugging%20Face-Dataset-yellow?style=flat&amp;logo=huggingface" alt="Hugging Face Dataset">
  </a>
</p>

## Introduction

**Can video large language models (Video-LLMs) understand what they see, even when it contradicts what they know?** VIKON explores this question through counterfactual videos that depict visually coherent events with outcomes that conflict with prior world knowledge. Models are asked to answer questions based on the video, so a model must follow the visual evidence even when its prior knowledge suggests a different answer.

VIKON contains 391 videos and 467 video–question pairs across 212 distinct cases. The four categories cover commonsense, stories, science, and algorithms.

![VIKON dataset construction pipeline](images/pipeline_overview.png)

## Benchmark performance

Scores are accuracy on VIKON (%). Bold marks the best score within each model group.

| Model | Commonsense | Stories | Science | Algorithms | Overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Human Performance | 93.80 | 100.00 | 87.50 | 81.30 | 90.60 |
| *Proprietary Models* | | | | | |
| Gemini 4 Argon | **75.19** | **46.43** | **55.00** | 43.62 | **55.89** |
| Gemini 3.1 Pro | 63.91 | 35.00 | 31.00 | 38.30 | 43.04 |
| Qwen3.8-Max | 52.63 | 16.43 | 24.00 | **44.68** | 34.05 |
| *Open-source Models* | | | | | |
| Kimi K3 | **49.62** | 17.86 | 28.00 | 27.66 | 31.05 |
| Cosmos3-Super | 27.07 | **31.43** | 26.00 | 35.11 | 29.76 |
| Cosmos3-Nano | 22.56 | 26.43 | 22.00 | 20.21 | 23.13 |
| Gemma 4 31B | 43.61 | 30.00 | 26.00 | 38.30 | **34.69** |
| Gemma 4 12B | 23.31 | 22.14 | 20.00 | **47.87** | 27.19 |
| Qwen3.8-27B | 47.37 | 22.14 | **33.00** | 35.11 | 34.26 |
| Qwen3-VL 32B Instruct | 19.55 | 19.29 | 16.00 | 29.79 | 20.77 |
| Qwen3-VL 32B Thinking | 30.83 | 18.57 | 15.00 | 26.60 | 22.91 |
| Qwen3-VL 8B Instruct | 20.30 | 10.00 | 14.00 | 25.53 | 16.92 |
| Qwen3-VL 8B Thinking | 33.83 | 7.14 | 9.00 | 30.85 | 19.91 |

## Setup

```bash
git clone https://github.com/KhalilJay/VIKON
cd VIKON
conda create -n vikon python=3.12 pip -y && conda activate vikon
pip install -r requirements.txt
```

The generated videos, their corresponding questions, and reference answers are available on [Hugging Face](https://huggingface.co/datasets/KhalilJay/VIKON). 

```bash
hf download KhalilJay/VIKON --repo-type dataset --local-dir VIKON
```

### API Keys

Set the API keys needed to evaluate models on VIKON.

```bash
export LLM_API_KEY="<your_key>"
```

| Model | Environment variable |
| --- | --- |
| GPT-5.6 Luna Pro | `OPENROUTER_API_KEY` |
| Gemini 3.1 Pro and Gemini 4 Argon | `OPENROUTER_API_KEY` |
| Qwen3.8-Max | `DASHSCOPE_API_KEY` |
| Kimi K3 | `MOONSHOT_API_KEY` |

We use GPT-5.6 Luna Pro to judge the correctness of model answers. A full evaluation with Qwen3.8-Max or Kimi K3 uses the model provider's key for QA and the OpenRouter key for judging. When using a local model with the cloud Judge, set only `OPENROUTER_API_KEY`.

## Evaluation

Run evaluation on knowledge-conflicting videos across all four categories.

```bash
python scripts/evaluate.py --model gemini-4-argon
```

List available models:

```bash
python scripts/evaluate.py --help
```

| Argument | Default | Description |
| --- | --- | --- |
| `--model MODEL` | Required | Select one model per run. |
| `--input-condition CONDITION [...]` | `knowledge_conflicting_videos` | Select one or more of `knowledge_conflicting_videos`, `description` (text-VIKON), `normal_videos`, and `question_only`. |
| `--category CATEGORY [...]` | All four | Select one or more of `algorithms`, `commonsense`, `science`, and `stories`. |
| `--stage both\|qa\|judge` | `both` | Generate and judge answers, generate only, or judge saved answers. |
| `--reasoning on\|off` | `on` (`off` for Qwen3-VL Instruct) | Use a reasoning mode supported by the selected model. |

**Local Inference with vLLM**

For regular evaluation with a local model, start its vLLM server before running `scripts/evaluate.py`. Keep the server running while the model answers questions.

For example, to evaluate Qwen3.8-27B, run the following in a terminal on the GPU machine.

```bash
QWEN_MODEL=Qwen/Qwen3.8-27B \
  HF_HOME="$HOME/.cache/huggingface" HF_HUB_OFFLINE=0 CUDA_VISIBLE_DEVICES=0 \
  bash scripts/vllm/start_qwen38_vllm.sh
```

| Local model                            | Launcher in `scripts/vllm/`                                  |
| -------------------------------------- | ------------------------------------------------------------ |
| Cosmos3-Nano / Super                   | `start_cosmos_nano_vllm.sh` / `start_cosmos_super_vllm.sh`   |
| Gemma 4 31B / 12B                      | `start_gemma4_vllm.sh` (add `--model google/gemma-4-12B-it` for 12B) |
| Qwen3.8-27B                            | `start_qwen38_vllm.sh`                                       |
| Qwen3-VL 8B / 32B, Instruct / Thinking | `start_qwen3_vl_vllm.sh` (select models with `QWEN_MODEL`)   |

Results are saved to `results/evaluation/<category>/<model>/cases/`. 

### Contrastive Decoding

Run VKCD, TCD, or SEASON on VIKON. The contrastive decoding script loads model weights directly on the selected GPU.

```bash
python scripts/evaluate_cd.py --model gemma4-31b --method VKCD
```

| Argument | Default | Description |
| --- | --- | --- |
| `--model MODEL` | Required. | Select `cosmos3-nano`, `cosmos3-super`, `qwen3.8-27b`, or `gemma4-31b`. |
| `--method METHOD` | Required. | Select `VKCD`, `TCD`, or `SEASON`. |
| `--category CATEGORY [...]` | All four | Select one or more dataset categories. |
| `--stage both\|qa\|judge` | `both` | Generate and judge answers, generate only, or judge saved answers. |
| `--gpu GPU` | `0` | Select one physical GPU for QA. |
| `--alpha ALPHA` | `1.0` | Set the nonnegative contrast weight. |
| `--beta BETA` | `0.1` | Set the VKCD or TCD token threshold in `(0, 1]`. |
| `--season-beta BETA` | `0.33` | Set the SEASON temporal mixing strength in `[0, 1]`. |

Results are saved to `results/cd/<method>/<model>/<configuration_id>/`. 

### Summarize

Calculate model answer accuracy from saved answers. 

```bash
python scripts/summarize.py --model gemini-4-argon --input-condition knowledge_conflicting_videos
python scripts/summarize.py --model gemma4-31b --method VKCD
```

Results are saved to `<results-dir>/summaries/evaluation/<selection>/` for regular evaluation or `<results-dir>/summaries/cd/<method>/<selection>/` for contrastive decoding. 

## Dataset Construction

Set `OPENROUTER_API_KEY` to use GPT-5.6 Luna Pro for authoring and `ARK_API_KEY` to use seedance2.5 for video generation.

```bash
# Create the case JSON and video prompts, then generate knowledge-conflicting and normal videos.
python scripts/dataset_construction/run.py author --group "$category" --case-id "$case_id"
python scripts/dataset_construction/run.py generate --group "$category" --case-id "$case_id"

# Generate corresponding questions and reference answers.
python scripts/dataset_construction/run.py questions --group "$category" --case-id "$case_id"

# Text-VIKON: add a description of each knowledge-conflicting video.
python scripts/dataset_construction/run.py description --group "$category" --case-id "$case_id"
```

## License

This repository is released under the MIT License. See [LICENSE](LICENSE).
