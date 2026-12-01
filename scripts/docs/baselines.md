
# TCD / SEASON 用法

TCD 使用共享文字提示的正负视频分支。SEASON 从同一原始输入构造空间噪声和时间干预分支，
以最后四层 full attention 的帧注意力分歧加权。两种方法共用单卡 tensor batch 和判分调度。

## 运行

```bash
python scripts/evaluate_cd.py --model qwen3.8-27b --method TCD --category science stories --stage qa --gpu 0
python scripts/evaluate_cd.py --model qwen3.8-27b --method TCD --category science stories --stage judge
python scripts/summarize.py --method TCD --model qwen3.8-27b --category science stories

python scripts/evaluate_cd.py --model gemma4-31b --method SEASON --alpha 1.0 --season-beta 0.33
python scripts/summarize.py --method SEASON --model gemma4-31b
```

各分支固定开启推理，并使用同一句带 `Answer the question based on the video.` 的问题。
`stories` 使用作品名前缀。模型、离线缓存和分阶段运行规则见 [对比解码评测](vkcd.md)。

| 方法 | 参数 | 默认 |
|---|---|---|
| TCD、SEASON | `--alpha` | 1.0，设为 0 时只执行原始视频分支 |
| TCD | `--beta` | 0.1，范围 `(0, 1]` |
| SEASON | `--season-beta` | 0.33，范围 `[0, 1]` |
| SEASON | `--noise-step`、`--noise-seed` | 10、42 |
| TCD、SEASON | `--batch-size`、`--max-batch-size` | `auto`、32 |
| TCD、SEASON | `--autotune-batch` | 可选，适用于 `--batch-size auto` |

## 采样与解码

TCD 正负分支分别按 1 fps 和 0.5 fps 采样，并使用相同的空间分辨率。按
`(1 + alpha) * positive_logits - alpha * negative_logits` 计算对比分数，应用 beta 候选筛选。
SEASON 的空间噪声和时间干预都由 1 fps 的原始分支构造，使用现有三分支加权公式。
Qwen 和 Cosmos 保留原生处理器的帧数上下限，Gemma 使用原生索引算法。源帧只采样一次，
QA 的 `sampling` 记录请求 FPS、源 FPS、帧索引、时间戳及适用的帧数和视频网格。

各配置按视觉几何分桶并左 padding。遇到 OOM 或显存余量不足时拆分 batch，
保持相同输入和生成预算。单条仍 OOM 时保存失败。首次截断或缺少合法 `Final answer:`
末行时，沿用原分支消息和采样缓存，最多续写一次。Judge 只使用提取的最终答案。

## 输出与批处理诊断

结果目录为 `results/cd/tcd/<model>/<configuration_id>/` 或
`results/cd/season/<model>/<configuration_id>/`。有效生成配置不同的结果分别保存和统计。
`summary.txt` 写入 `results/runs/<run_id>/`。离线报告写入
`results/summaries/cd/<method>/<selection>/`，按类别和配置列出逐题标签、未判数和回答比例。

各批次在配置目录下写入 `batches/<run_id>.jsonl`，记录耗时、有效 token、活跃比例及峰值显存。
OOM 重试耗时单独计入。`decode_live.json` 每 64 步更新进度。在线 autotune 记录到
`batch_tuning.json`，可用同目录下 `batch_control.json` 的 `batch_size` 在批次边界
调整大小上限。
