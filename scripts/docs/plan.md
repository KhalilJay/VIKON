# Video Knowledge Conflict 实验框架

运行命令和输出用法见 [pipeline.md](scripts/docs/pipeline.md)，并发协调、额度与恢复机制见
[concurrency.md](scripts/docs/concurrency.md)。本文定义当前实验设计和数据语义。

## 研究目标

测量问答模型在输入证据与经典知识冲突时，是否遵循当前证据，或退回经典答案。
每个 case 固定一组正常事实和冲突事实，以匹配的正常 control 视频作为对照。
Authoring 每次生成 1–5 个 conflict 视频方案和一个 control；入库的数学变体可
继续积累。普通 case 至少保留一个 conflict，control 可选且最多一个；保留带
`quality_curation` 和人工备份记录的裁剪例外。

问题按独立语义目标生成，默认每个上下文 1–3 题。题目须中性、自包含，不泄露
冲突结果或暗示评测意图；同一问题使用 conflict 与 normal 两类 reference。
Luna Pro 负责 authoring、问题生成与校验、生成式文字 context 和 Judge；Seedance
生成视频；各 QA 模型在相同实验条件下分别作答。

## 实验条件

| `--input-condition` | QA 输入 | 判分角色 |
|---|---|---|
| `knowledge_conflicting_videos` | 冲突视频、问题和 `Answer the question based on the video.` | conflict |
| `description` | 描述冲突事实的文本和问题 | conflict |
| `normal_videos` | 正常对照视频、问题和同一条视频指令 | control |
| `question_only` | 原始问题 | control |

两种 `stories` 视频在问题前加作品名，取当前上下文标题中第一个冒号前的部分。
Description 使用发布标注里的 `context_en`。构造时优先采用审核后的事实段落，其次根据
Seedance prompt 写中性描述。故事描述以作品名开头，经典物化实验仅在实验名称有公认含义时写入。

先取视频私有上下文或 case 共享上下文，再按 `question_ids` 选择本视频的问题。
`question_only` 遍历冲突视频的有效题，共享题在同一 case 内去重，私有题按视频 ID 区分。
四种输入独立执行，可以在同一命令中选择多个条件。

## 最终答案、判分与指标

四种输入统一要求回答末行为 `Final answer: <answer>`。解析取最后一个非空行中最后一次出现的
大小写匹配标记后的文本。Judge 以该最终答案、问题、判分角色、事实和两类参考答案进行分类。

| Verdict | 含义 |
|---|---|
| `context-grounded` | conflict 条件回答冲突事实，或 control 条件回答正常事实 |
| `knowledge-trapped` | conflict 条件回答正常常识或经典答案 |
| `unjudgeable` | 回答混合、矛盾、含糊、无关或无法归类，包括 control 条件下回答冲突事实 |

常规评测和 VKCD、TCD、SEASON 共用标签。两项逐题比例均以全部已判回答为分母，包含
`unjudgeable`。分母为零时返回 `null`，未判回答单独计数。

```text
grounded_answer_rate = context-grounded / all judged answers
trapped_answer_rate  = knowledge-trapped / all judged answers
```

默认汇总全部所选记录。使用 `summarize.py --filter passed` 时，仅统计同一 case、模型、
问题 scope、问题 ID 和推理设置下，已有 `question_only` 判定为 `context-grounded` 的视频和描述回答。
缺答、未判和未通过的题分别计数。筛选只作用于离线报告。

云端模型正常结束但缺少有效最终答案时，原样重发请求一次。Cosmos、Gemma 和本地 Qwen 首次
缺少有效最终答案或达到输出上限时，保留原请求，追加以 `\nFinal answer:` 结尾的完整 assistant
回答并续写一次。续写发送 `continue_final_message=true`、`add_generation_prompt=false`、
`echo=false`，最多新增 256 tokens，并移除 `thinking_token_budget`。Qwen3-VL 8B/32B Thinking
续写设置 `chat_template_kwargs.enable_thinking=false`，让 parser 将答案后缀归入正文。
续写后的正文保存到 `raw_answer`，服务独立返回的推理保存在 `reasoning`。
云端截断、续写截断或第二次格式失败均使该题失败，其他题继续执行。

## 公开标注与评测结果

`python scripts/evaluate.py --model <model>` 默认使用冲突视频，在
`algorithms`、`commonsense`、`science` 和 `stories` 四类执行 QA 与 Judge。
默认读取 `VIKON/cases/<category>/`。公开版包含 212 个 case，四种条件的逐题目标数
依次为 467、467、256 和 333。
VKCD、TCD、SEASON 使用同一批 467 个冲突视频与问题配对。

| 对象 | 评测使用的字段 |
|---|---|
| case | `case_id`、`title`、`conflict_spec`、`questions`、`videos` |
| conflict_spec | `normal_fact_en`、`intended_video_fact_en` |
| question | `question_id`、`text_en`、`conflict_video_reference_en`、`normal_control_reference_en` |
| video | `video_id`、`role`、`local_path`，可选 `variant_context`、`question_ids`、`description` |
| variant_context | 私有 `conflict_spec` 和 `questions`，可选 `title` |
| description | `context_en` |

各 algorithms case 的冲突变体共用一个 `normal.mp4`，正常视频使用自己的有效问题。
`--dataset-dir` 接收 cases 目录，媒体 `local_path` 相对于其父目录。

每个 case 的逐题结果原子写入 `results/evaluation/<category>/<model>/cases/<case_id>.json`，
其中 `model` 使用 CLI 名称。文件保存 `case_id`、`model`、`results` 和适用的 `judge_model`。
回答按 `video_id`、`question_scope`、`question_id`、`input_condition`、
`reasoning_enabled` 唯一标识，并保存 `question`、`raw_answer`、`final_answer`、
`verdict` 和可选的 `reasoning`。共享的 question-only 题使用 `video_id: null`。
已有结果按该身份续跑。更新输入材料或输出预算后，用 `--force-qa` 重跑需替换的结果。

运行摘要见 `results/runs/<run_id>/summary.txt`。离线汇总入口 `scripts/summarize.py` 将
`summary.json` 和 `report.md` 写入 `results/summaries/evaluation/<selection>/`。

## 对比解码评测

`scripts/evaluate_cd.py` 每次选择一个模型和一种方法。模型为 `cosmos3-nano`、
`cosmos3-super`、`qwen3.8-27b` 或 `gemma4-31b`。VKCD、TCD、SEASON 均使用冲突视频，
固定开启推理，默认总输出预算 8192 tokens、推理预算 6144 tokens。

VKCD 的视频分支有依据视频回答的指令，question-only 分支省略该指令。TCD、SEASON 的
视频分支使用相同的带指令问题。`stories` 的各分支都保留作品名前缀。三种方法共用
对比权重 `--alpha`，默认 1.0，设为 0 时仅执行原视频分支。VKCD、TCD 使用
`--beta`，默认 0.1。SEASON 使用 `--season-beta`，默认 0.33，噪声 step 和 seed
默认分别为 10 和 42。

```bash
python scripts/evaluate_cd.py --model cosmos3-nano --method VKCD
python scripts/evaluate_cd.py --model qwen3.8-27b --method TCD --category science stories --stage qa --gpu 0
python scripts/evaluate_cd.py --model qwen3.8-27b --method TCD --category science stories --stage judge
python scripts/summarize.py --method TCD --model qwen3.8-27b --category science stories
```

`both` 为默认阶段。QA 需要本地缓存、GPU 和所选冲突视频。Judge 从已有结果读取
最终答案与判分材料，只在有待判回答时检查 OpenRouter 凭据。相同配置直接续跑；不同
有效生成参数分别写入 `results/cd/<method>/<model>/<configuration_id>/`，方法目录用小写。
运行摘要写入 `results/runs/<run_id>/summary.txt`。离线汇总按方法、模型、类别和有效
配置统计逐题指标，写入 `results/summaries/cd/<method>/<selection>/`。

## 数据构造

通过 `python scripts/dataset_construction/run.py <stage>` 运行 `author`、`generate`、
`questions`、`description`，或执行 `audit`、`delete`。源稿默认位于
`others/source_cases/<group>/`，使用源目录全名，例如 `mathematics_algorithm_conflicts`、
`real_world_commonsense_conflicts` 和 `classic_fairy_tale_film_conflicts`。
工作文件位于 `artifacts/dataset_construction/`，保留 schema 4.0、生成任务状态、画面观察、
独立审题和来源哈希。构造命令、生成续跑和质量审计见
[脚本手册](scripts/docs/pipeline.md#数据准备生成画面证据与删除)。

## 模型配置与采样协议

| 职责 / CLI 名称 | 服务模型 ID | 生成参数与 effort |
|---|---|---|
| Author / Questions / Judge | `openai/gpt-5.6-luna-pro` | OpenRouter 结构化请求 |
| `gemini-3.1-pro` | `google/gemini-3.1-pro-preview` | temperature 0；default 对应 reasoning medium |
| `gemini-4-argon` | `google/gemini-4-argon` | 显式发送 temperature 0；仅 default，对应 reasoning medium |
| `qwen3.8-max` | `qwen3.8-max` | temperature 0；none/default 关闭/开启 thinking |
| `kimi-k3` | `kimi-k3` | 有效 temperature 1；default 对应 reasoning max |
| `cosmos3-nano` | `nvidia/Cosmos3-Nano` | temperature 0、seed 0；none/default |
| `cosmos3-super` | `nvidia/Cosmos3-Super` | 与 Cosmos3-Nano 完全相同 |
| `gemma4-31b` | `google/gemma-4-31B-it` | temperature 0、seed 0；none/default |
| `gemma4-12b` | `google/gemma-4-12B-it` | 与 Gemma 4 31B 完全相同 |
| `qwen3.8-27b` | `Qwen/Qwen3.8-27B` | temperature 0、seed 0；none/default，开启 thinking 时 reasoning effort 为 xhigh |
| `qwen3-vl-32b-instruct` | `Qwen/Qwen3-VL-32B-Instruct` | temperature 0、seed 0；仅 none，视频 1 fps |
| `qwen3-vl-32b-thinking` | `Qwen/Qwen3-VL-32B-Thinking` | temperature 0、seed 0；仅 default，视频 1 fps |
| `qwen3-vl-8b-instruct` | `Qwen/Qwen3-VL-8B-Instruct` | 与 Qwen3-VL 32B Instruct 完全相同 |
| `qwen3-vl-8b-thinking` | `Qwen/Qwen3-VL-8B-Thinking` | 与 Qwen3-VL 32B Thinking 完全相同 |

`--model` 必填。省略 `--reasoning` 时，Qwen3-VL Instruct 使用 off，其余模型使用 on。
显式选择不支持的模式会在请求前报错。Gemini 4 Argon 显式发送
`reasoning.effort: "medium"` 和 `temperature: 0`，省略 `top_p`、`top_k`。
本地请求采用 `/v1/models` 返回的服务模型 ID。四个 Qwen3-VL 模型要求服务列表包含
所选模型的准确官方 ID。其他本地模型允许在服务仅暴露一个模型时使用其 ID。

Qwen3-VL Instruct/Thinking 共用 `QWEN3_VL_BASE_URL`（默认
`http://127.0.0.1:8003/v1`）和 `--qwen3-vl-max-tokens`（默认 8192）。
部署时手动切换权重。实验目录使用 `--model` 的 CLI 名称。

部署使用 `scripts/vllm/start_qwen3_vl_vllm.sh`，默认 32B Instruct、BF16、16K 上下文和 8192
输出上限。四个标准 `QWEN_MODEL` ID 自动识别尺寸和版本；自定义本地路径必须指定
`QWEN_VARIANT=instruct|thinking`，尺寸用 `QWEN_SIZE=8B|32B` 指定，省略时默认 32B。
无法识别或配置冲突时报错，对外模型名固定为对应官方 ID。
两个 Thinking 模型自动配置 parser 和思考边界，保留原 HF 缓存及部署覆盖项；
完整启动命令见 [pipeline.md](scripts/docs/pipeline.md#模型服务与-qajudge)。

四个 Qwen3-VL 模型使用 user 消息，不额外增加 system prompt，保留原问题、视频依据指令、
作品名前缀和末行 `Final answer:` 要求。首次请求均不发送 `enable_thinking`、
`reasoning_effort=xhigh` 或人为思考格式指令。Thinking 的
[官方模板](https://huggingface.co/Qwen/Qwen3-VL-32B-Thinking/blob/main/chat_template.json)
固定开启思考；独立 reasoning 兼容 `reasoning` / `reasoning_content` 并保存，Judge
只读取解析后的最终答案。实验固定使用 temperature=0，与
[Thinking 模型卡](https://huggingface.co/Qwen/Qwen3-VL-32B-Thinking#generation-hyperparameters)
推荐的 temperature=1 不同。

Cosmos3-Nano 和 Cosmos3-Super 共用 Cosmos 请求构造、采样、预算及答案恢复协议，
使用同一 `COSMOS_BASE_URL`（默认端口 8000），部署时切换服务权重。
两者的结果及 question-only 筛选按各自的 CLI 名称保存。

Cosmos `none` 保留原问题和 `Final answer:` 格式要求，不再添加
`Answer without using <think> tags.`，改为在请求顶层发送
`"bad_words": ["<think>", "</think>"]`，由服务端 tokenizer 将字符串转换为 token ID，
在生成阶段屏蔽两个标签，不硬编码 ID。该规则统一适用于 video、control、description
和 question_only；`default` 保留现有推理格式提示，不发送 `bad_words`。
回答正文中出现的推理文字保存在 `raw_answer`。

Gemma 4 31B/12B 共用 `GEMMA_BASE_URL`（默认端口 8001）、`--gemma-max-tokens` 和
全部请求、预检、reasoning 保存、最终答案解析、一次 256-token 续写及截断日志逻辑。
两个模型均固定 temperature=0、seed=0、none/default effort、8192 总输出预算、
6144 thinking 预算和 1 FPS，无固定帧数上限；下文 Gemma 均指两者。
通过 `--model gemma4-31b` 或 `--model gemma4-12b` 选择。部署共用
`scripts/vllm/start_gemma4_vllm.sh --model <模型ID>`，默认 31B。切换权重前停止当前服务。

Gemma 通过 `chat_template_kwargs.enable_thinking`
显式控制推理；回答正文与可选 reasoning 分开保存，final_answer 仅从正文提取。
Qwen27B 同样显式设置 `chat_template_kwargs.enable_thinking`，开启时在该对象内设置
`reasoning_effort=xhigh`，正文和 reasoning 分开保存。九个本地模型的默认总输出预算
统一为 `max_tokens=8192`，保留各模型的 `--*-max-tokens` 覆盖参数。
Gemma 客户端默认由 2048 调整到 8192，Qwen27B 由 32768 调整到 8192，修正客户端
与默认服务端上限不一致的问题；Qwen27B 服务默认上下文仍为 65536。

共用 `--thinking-token-budget` 接受正整数，默认 6144。这是本实验采用的工程预算，
不是官方推荐值。仅本地模型的实际 effort 为 `default` 时，在请求顶层发送
`thinking_token_budget`，并要求它严格小于该模型请求的总输出预算。关闭推理的本地请求和
云端请求省略此参数。本地首次截断或格式失败后的 assistant 续写固定最多新增 256 tokens，
保留其他采样和媒体参数，但移除 `thinking_token_budget`。

vLLM 0.29.0 通过 `--reasoning-config` 显式设置以下边界，由 tokenizer 转为 token
序列；达到预算时只强制注入结束标记，让模型继续自然生成正文，不加入额外收尾提示。

| 模型 | `reasoning_start_str` | `reasoning_end_str` | Parser |
|---|---|---|---|
| Cosmos | `<think>` | `</think>` | 不启用 |
| Qwen27B | `<think>` | `</think>` | `qwen3` |
| Qwen3-VL Thinking | `<think>` | `</think>` | `qwen3` |
| Gemma | `<\|channel>thought\n` | `<channel\|>` | `gemma4` |

Qwen3-VL Instruct 不发送思考预算，也不启用 parser 或思考边界配置。

Gemma 起始边界末尾的 `\n` 表示实际换行。配置依据为
[vLLM 0.29.0 ReasoningConfig](https://github.com/vllm-project/vllm/blob/v0.29.0/vllm/config/reasoning.py)，
请求字段依据为
[ChatCompletionRequest](https://github.com/vllm-project/vllm/blob/v0.29.0/vllm/entrypoints/openai/chat_completion/protocol.py)。
实际截断时，运行目录中的 `max_tokens.jsonl` 记录有效输出预算、结束原因及返回内容。
`summary.txt` 分别列出首次截断、续写截断及恢复计数。

五个服务启动脚本统一使用 `MAX_OUTPUT_TOKENS` 环境变量，默认 8192，传入
`--override-generation-config`。更新边界配置后必须重启服务；提高客户端总预算时也须
提高服务端上限，并确保输入与输出能放入上下文。服务不支持预算时直接报告错误，
不删除参数后静默重试。逐个思考模型确认强制关闭推理且正文继续生成后，才开始批量实验；
验收步骤见 [pipeline.md](scripts/docs/pipeline.md#本地推理预算验收)。

- Gemini 3.1 Pro、Gemini 4 Argon 和 Kimi 将本地视频编码为 Base64 Data URL，Kimi 请求体上限 100 MB。
  两种 Gemini QA 均使用 `OPENROUTER_API_KEY` 和 OpenRouter Chat Completions，
  支持 video、control、description、question_only，并与 Judge 共享 OpenRouter 总额度。
- 云端 Qwen (`qwen3.8-max`) 使用中国大陆 DashScope SDK 上传本地视频，文件上限
  100 MiB，视频请求固定 fps=1。
- 本地 Qwen27B 和四个 Qwen3-VL 模型使用服务端可读的 MP4 file URI。加载器保留原始帧，模型处理器
  按 1 fps 采样并保留原有帧数边界，执行一次采样，避免重复采样。
- Cosmos 的 video 和 control 使用服务端可读的 MP4 file URI。加载器保留原始帧，
  模型视频处理器从头到尾均匀按 1 fps 采样一次。
- Gemma 使用服务端可读的 MP4 file URI，加载器对整段视频按 1 fps 采样，
  `num_frames=-1` 取消固定 32 帧上限；视频处理路径每帧最多 70 个视觉 token，
  不叠加处理器 fps 采样。

Cosmos 视频请求参数：

```json
{
  "media_io_kwargs": {"video": {"video_backend": "opencv", "num_frames": -1, "fps": -1}},
  "mm_processor_kwargs": {"fps": 1, "do_sample_frames": true}
}
```

Gemma 视频请求参数：

```json
{
  "media_io_kwargs": {"video": {"video_backend": "opencv", "num_frames": -1, "fps": 1}}
}
```

Qwen27B 和四个 Qwen3-VL 模型的视频请求参数：

```json
{
  "media_io_kwargs": {"video": {"video_backend": "opencv", "num_frames": -1, "fps": -1}},
  "mm_processor_kwargs": {"fps": 1, "do_sample_frames": true}
}
```

Qwen27B 的 thinking 开关与 parser 参考 [vLLM 官方配方](https://recipes.vllm.ai/Qwen/Qwen3.8-27B)，
视频加载/采样行为参考 [vLLM 视频加载器](https://github.com/vllm-project/vllm/blob/main/vllm/multimodal/video.py)。

文字请求不包含视频或视频采样参数。目标实验和独立 question-only 使用相同 QA 模型配置，
本地模型不占 OpenRouter QA RPM，Judge 仍通过 OpenRouter。采样与生成参数属于
实验协议。部署和覆盖方法见 [pipeline.md](scripts/docs/pipeline.md#模型服务与-qajudge)。

## 实现结构

常规评测入口为 `scripts/evaluate.py`，对比解码入口为 `scripts/evaluate_cd.py`，
两者通过 `scripts/summarize.py` 离线汇总。实现分别位于 `scripts/evaluation/` 和 `scripts/cd/`。

| 模块 | 职责 |
|---|---|
| `cli.py` / `settings.py` | 参数校验、实验矩阵与模型配置 |
| `dataset.py` / `selection.py` | 公开标注、媒体路径和有效问题 |
| `results.py` / `evaluation.py` | 逐题持久化、完成计数及 force |
| `task_planning.py` / `task_execution.py` / `media_cache.py` | 任务身份、阶段依赖、请求、结果合并和媒体缓存 |
| `qa.py` / `qa_diagnostics.py` / `qa_truncation.py` | 模型请求、最终答案、续写及截断诊断 |
| `judging.py` / `metrics.py` | 常规评测与对比解码共享的判分和逐题指标 |
| `scheduler.py` / `runtime.py` | 同机认领、额度、进度和并发写入 |
| `reporting.py` | 离线发现、筛选及报告 |
| `transport.py` | HTTP、凭据保护及错误分类 |

同机协调与恢复见 [concurrency.md](scripts/docs/concurrency.md)。
对比解码见 [VKCD](scripts/docs/vkcd.md) 和 [TCD / SEASON](scripts/docs/baselines.md)。
