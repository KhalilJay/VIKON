
# 对比解码评测

`scripts/evaluate_cd.py` 统一运行 VKCD、TCD 和 SEASON，每次指定一个模型和方法。
三种方法都使用 VIKON 的冲突视频，固定开启推理。

```bash
python scripts/evaluate_cd.py --model cosmos3-nano --method VKCD --alpha 1.0 --beta 0.1
python scripts/evaluate_cd.py --model qwen3.8-27b --method TCD --category science stories --stage qa --gpu 0
python scripts/evaluate_cd.py --model gemma4-31b --method SEASON --season-beta 0.33 --stage judge
python scripts/summarize.py --method VKCD --model cosmos3-nano
```

## 环境与模型

QA 使用 `transformers==5.18.0`、`vllm==0.29.0`、PyTorch、OpenCV 和 Pillow。TCD 和
SEASON 另需 torchvision。模型从离线缓存加载，缓存根目录依次取
`HF_HUB_CACHE`、`$HF_HOME/hub`、`/cache/huggingface/hub`。QA 在所选物理 GPU
上运行，默认 GPU 0，使用 80 GB 级显存预检。只有待生成的回答会触发缓存解析与 GPU 预检。
有待判回答时，Judge 使用 `OPENROUTER_API_KEY`。

| `--model` | 模型 | 缓存 revision |
|---|---|---|
| `cosmos3-nano` | `nvidia/Cosmos3-Nano` | `main` |
| `cosmos3-super` | `nvidia/Cosmos3-Super` | `main` |
| `qwen3.8-27b` | `Qwen/Qwen3.8-27B` | `main` |
| `gemma4-31b` | `google/gemma-4-31B-it` | `842da3794eaa0b77d5f08bae87a17459d91ff475` |

| 参数 | 默认与范围 |
|---|---|
| `--method` | 必填，`VKCD`、`TCD` 或 `SEASON`，大小写均可 |
| `--alpha` | 有限非负数，默认 1.0。设为 0 时只运行原始视频分支 |
| `--beta` | VKCD、TCD 的候选筛选阈值，范围 `(0, 1]`，默认 0.1 |
| `--season-beta` | SEASON 的时间特征混合强度，范围 `[0, 1]`，默认 0.33 |
| `--category` | 空格分隔多选，默认运行四类 |
| `--case-id` | 可选，用于选择一个或多个 case |
| `--stage` | 默认 `both`，也可选 `qa` 或 `judge` |
| `--gpu` | QA 使用的物理 GPU 编号，默认 0 |
| `--dataset-dir`、`--results-dir` | 默认 `VIKON/cases`、`results` |

高级参数见 `python scripts/evaluate_cd.py --help`。默认总输出上限
`--max-new-tokens 8192`，初次生成的推理预算为 `--thinking-token-budget 6144`，
默认采用 BF16。判分并发与 OpenRouter 并发默认均为 32，RPM 均为 60，超时 600 秒，
最多重试 4 次。有关 TCD、SEASON 的专属参数，见 [TCD / SEASON](baselines.md)。

## 解码与回答规则

VKCD 的视频分支固定加入 `Answer the question based on the video.`。
question-only 分支使用相同问题，省略该指令。`stories` 的两个分支都添加作品名前缀，
作品名取当前有效标题第一个冒号前的部分。Cosmos 和 Gemma 使用 helpful-assistant
system 消息，Qwen 使用 user-only 消息。两个分支沿用同一套推理设置。

VKCD 串行逐题解码，两个分支共享生成的 token 历史和各自独立的 KV cache。
每步将两套 logits 转为 FP32，再计算：

```text
scores = (1 + alpha) * video_logits - alpha * question_logits
cutoff = max(allowed_video_logits) + log(beta)
scores[allowed_video_logits < cutoff] = -inf
next_token = argmax(softmax(scores))
```

`alpha=0` 时跳过 question 分支及 beta 筛选。正分支视频按 1 fps 采样。Qwen 和 Cosmos
保留完整源帧，由模型处理器按 1 fps 采样，沿用帧数边界。Gemma 在加载路径中采样，
每帧最多 70 个视觉 token。达到推理预算时强制注入结束标记，随后生成正文。

最终答案取最后一个非空行的 `Final answer:` 之后的内容。首次截断或格式失败时，两个分支
在各自原始消息后追加相同的 assistant 预填，以 `\nFinal answer:` 结尾，最多续写 256 tokens。
续写保持首次的分支提示词，复用视频数据并单独检查上下文预算。Cosmos 续写屏蔽 tokenizer
解析出的 `<think>` 和 `</think>`，包括 `alpha=0`。Judge 使用提取后的最终答案。

## 结果、报告与续跑

`--stage qa` 逐题保存回答，`--stage judge` 按同一组生成参数读取对应配置的已保存结果。
判分材料随目标保存，单独判分时只需结果和待判时的 Judge 凭据。Judge 的分母是已有回答数，
先前记录的目标中缺少回答的题仅计入 `Missing QA`。`both` 包含生成和判分。
以相同配置重复运行即可复用有效回答与判分。以下例子用同一配置分阶段运行。

```bash
python scripts/evaluate_cd.py --model qwen3.8-27b --method VKCD --category stories \
  --case-id lord_of_the_rings_ring_makes_frodo_visible --stage qa
python scripts/evaluate_cd.py --model qwen3.8-27b --method VKCD --category stories \
  --case-id lord_of_the_rings_ring_makes_frodo_visible --stage judge
python scripts/summarize.py --method VKCD --model qwen3.8-27b --category stories
```

```text
results/
  cd/<method>/<model>/<configuration_id>/
    config.json
    cases/<category>/<case_id>.json
  runs/<run_id>/summary.txt
  summaries/cd/<method>/<selection>/
    summary.json
    report.md
```

方法目录用小写，终端和报告用大写。逐题结果和运行摘要记录有效生成参数。配置 ID 由模型、
方法、协议、采样、生成预算和适用的超参数计算，因此不同的 α、β 或 SEASON 干预设置分别保存。
实际截断时，同一运行目录生成 `max_tokens.jsonl`。
报告按方法、模型、类别和配置列行，统计三个判分标签和未判数。两项回答比例的分母包含所有已判
回答，包括 `unjudgeable`。分母为零时输出 `null`。离线汇总只读取结果目录。
