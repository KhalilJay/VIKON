# Pipeline 使用说明

本文说明当前 CLI 的运行方法；实验条件和指标定义见
[plan.md](../../plan.md)，并发协调和故障恢复见 [concurrency.md](concurrency.md)。

## 环境与凭据

从仓库根目录使用 Python 3.10 或更新版本运行。按所用服务安装依赖：

```bash
# 云端 Qwen QA（qwen3.8-max）
python -m pip install -U "dashscope>=1.24.6"
# Seedance 视频生成
python -m pip install volcengine-python-sdk[ark]
# 数学变体 authoring 的参考帧处理
python -m pip install av Pillow
```

Author、questions、生成式 description、Gemini 3.1 Pro / Gemini 4 Argon QA 和 Judge 使用 `OPENROUTER_API_KEY`；
Seedance 使用 `ARK_API_KEY`；云端 Qwen QA 使用 `DASHSCOPE_API_KEY`；Kimi QA 使用
`MOONSHOT_API_KEY`。本地 QA 不需要模型 API key，但 Judge 仍需 OpenRouter 凭据。
PowerShell 配置示例：

```powershell
$env:OPENROUTER_API_KEY = "<key>"
$env:ARK_API_KEY = "<key>"
$env:DASHSCOPE_API_KEY = "<key>"
$env:MOONSHOT_API_KEY = "<key>"
```

可选服务地址：

| 环境变量 | 默认值 |
|---|---|
| `ARK_BASE_URL` | `https://ark.cn-beijing.volces.com/api/v3` |
| `DASHSCOPE_BASE_HTTP_API_URL` | `https://dashscope.aliyuncs.com/api/v1` |
| `MOONSHOT_BASE_URL` | `https://api.moonshot.cn/v1` |
| `COSMOS_BASE_URL` | `http://127.0.0.1:8000/v1` |
| `GEMMA_BASE_URL` | `http://127.0.0.1:8001/v1` |
| `QWEN38_BASE_URL` | `http://127.0.0.1:8002/v1` |
| `QWEN3_VL_BASE_URL` | `http://127.0.0.1:8003/v1` |

云端 Qwen 地址须使用 HTTPS。下文命令采用 Bash 换行语法；PowerShell 中可写成单行。

## 评测与构造入口

```bash
python scripts/evaluate.py --model gemini-3.1-pro
python scripts/evaluate.py --model qwen3.8-max --input-condition normal_videos question_only --category commonsense science --reasoning off --stage qa
python scripts/evaluate.py --model qwen3.8-max --input-condition normal_videos question_only --category commonsense science --reasoning off --stage judge
python scripts/summarize.py --model qwen3.8-max --category commonsense science
python scripts/dataset_construction/run.py <stage> [参数]
```

构造入口提供 `author`、`generate`、`questions`、`description`、`audit` 和 `delete`。

| 评测参数 | 用法 |
|---|---|
| `--model` | 必填，选择一个模型 |
| `--input-condition` | 空格分隔多选，默认 `knowledge_conflicting_videos`，另外支持 `description`、`normal_videos`、`question_only` |
| `--category` | 空格分隔多选，默认 `algorithms`、`commonsense`、`science`、`stories` |
| `--stage` | 默认 `both`，也可选 `qa` 或 `judge` |
| `--reasoning` | `on` 或 `off`，省略时使用模型的默认设置 |
| `--force-qa` | 在 QA 或 both 阶段重新生成所选回答并清除原判分 |
| `--force-judge` | 在 Judge 或 both 阶段清除并重跑所选判分 |
| `--dataset-dir` | 默认 `VIKON/cases` |
| `--results-dir` | 默认 `results` |

`--case-id`、`--video-id` 和 `--question-id` 可以重复，用于进一步缩小单类运行范围。
`--video-id` 适用于视频和描述条件。视频 QA 检查媒体文件，描述和 question-only QA 读取普通标注。
`--stage judge` 用现有回答和标注判分，只在有待判回答时检查 OpenRouter 凭据。

## 数据组、目录与范围

| 内容 | 默认目录 |
|---|---|
| 公开 case JSON | `VIKON/cases/<category>/` |
| 公开 MP4 | `VIKON/videos/<category>/<case_id>/` |
| 常规评测结果 | `results/evaluation/<category>/<model>/cases/<case_id>.json` |
| 对比解码结果 | `results/cd/<method>/<model>/<configuration_id>/` |
| 运行摘要 | `results/runs/<run_id>/summary.txt` |
| 离线报告 | `results/summaries/evaluation/<selection>/` |
| 对比解码离线报告 | `results/summaries/cd/<method>/<selection>/` |
| 构造源 Markdown | `others/source_cases/<group>/` |
| 构造工作 case JSON | `artifacts/dataset_construction/cases/<group>/` |
| 构造生成的视频 | `artifacts/dataset_construction/videos/seedance/<group>/<case_id>/` |

视频 `local_path` 相对于 cases 目录的父目录。结果和运行日志写到数据集目录之外。

## 对比解码入口

```bash
python scripts/evaluate_cd.py --model cosmos3-nano --method VKCD
python scripts/summarize.py --method VKCD --model cosmos3-nano
```

VKCD、TCD、SEASON 固定在冲突视频上开启推理。每次运行一个模型和一种方法，支持
`--stage both|qa|judge` 和 `--category` 多选。Judge 从保存的回答和判分材料读取输入。
完整用法见 [对比解码评测](vkcd.md) 和 [TCD / SEASON](baselines.md)。

## 数据准备、生成、画面证据与删除

构造使用源稿目录全名，包括 `mathematics_algorithm_conflicts`、
`real_world_commonsense_conflicts`、`classic_physics_chemistry_experiments`、
`astronomy_conflicts` 和 `classic_fairy_tale_film_conflicts`。
`author --source-dir` 和 `--output-dir` 覆盖源稿与工作 case 根目录，其他阶段用
`--dataset-dir` 选择工作 case 根目录。指定 `--group` 时追加组目录。
工作 case 使用 schema 4.0，媒体路径相对于 `artifacts/dataset_construction/`。

源 case 需预先按每个 case 一份 Markdown 准备，文件名为合法 case ID，首行使用
`### 标题`。Author 默认跳过已有 JSON；`--force` 可覆盖可写 case，仍禁止覆盖
带 `canonical_case_path` 的历史来源快照。新增数学变体可使用独立 `--output-dir`。
数学参考视频要求 conflict、ready、文件存在，继续校验实际画面证据及原有排序。

```bash
python scripts/dataset_construction/run.py author --group classic_fairy_tale_film_conflicts \
  --case-workers 2 --openrouter-workers 2 --openrouter-rpm 20
python scripts/dataset_construction/run.py questions --group classic_fairy_tale_film_conflicts
python scripts/dataset_construction/run.py description --group classic_fairy_tale_film_conflicts
```

`questions` 默认补齐空的问题上下文；`--video-id` 选择视频实际使用的共享或私有
上下文。`--force` 重新生成选中上下文，问题发生变化时清除对应视频 QA 和被替换
共享问题的 question-only 历史。`description` 默认跳过来源仍有效的 context，
`--force` 重写选中的 conflict context 并清理其 description QA。有审核观察时直接
使用观察中的事实文本。

数学题只审不改或保留 ID 修复：

```bash
python scripts/dataset_construction/run.py questions --group mathematics_algorithm_conflicts \
  --case-id queue_removes_newest_item_first --video-id v008 --audit-only
python scripts/dataset_construction/run.py questions --group mathematics_algorithm_conflicts \
  --case-id queue_removes_newest_item_first --video-id v008 --repair-variant-context
```

`--audit-only` 调用 Luna 并保存审题回执，不与 `--force` 或
`--repair-variant-context` 组合。修复模式仅支持数学组，也不与 `--force` 组合。
两种模式都会保存操作前备份到工作目录的 `backups/math_question_context_<时间>/`。

生成或续跑视频：

```bash
python scripts/dataset_construction/run.py generate --group classic_fairy_tale_film_conflicts \
  --seedance-workers 3 --seedance-total-workers 6
python scripts/dataset_construction/run.py generate --group classic_fairy_tale_film_conflicts \
  --case-id alice_drink_makes_her_grow --video-id v001 --regenerate
```

默认 5 秒、720p、`--ratio adaptive`；可用 `--duration`、`--resolution`、`--ratio`
覆盖。`--model` 默认取 `SEEDANCE_MODEL` 环境变量或仓库配置，`--base-url` 可覆盖
Ark 地址。每 30 秒轮询，最多 120 次；用 `--poll-interval` 和 `--max-polls` 调整。
失败任务须加 `--retry-failed`；submitted 任务保留 task ID，重复命令可继续轮询或下载。

`--regenerate` 重置 ready 视频，清除其 description、审核观察和全部 QA。
新提交的生成任务也会清空旧 description 和观察；成功下载后标为 ready。
需要画面证据的视频（包括新生成的数学 conflict 视频）须补齐与当前文件 SHA-256
绑定的 `video_observation`。保留 `require_video_observation`、独立模型
`question_audit` 和来源新鲜度检查；人工状态登记及 `review` 子命令已移除。
视频文件存在不会自动将状态升级为 ready；默认跳过未就绪视频，显式选择时报错。

删除内容示例：

```bash
python scripts/dataset_construction/run.py delete --group classic_fairy_tale_film_conflicts \
  --case-id alice_drink_makes_her_grow --video-id v001 --question-id q001
python scripts/dataset_construction/run.py delete --group classic_fairy_tale_film_conflicts \
  --case-id aladdin_lamp_rubbing_draws_genie_back_inside --video-id control
python scripts/dataset_construction/run.py delete --group classic_fairy_tale_film_conflicts \
  --case-id alice_drink_makes_her_grow --case-id alice_eat_cake_makes_her_shrink --all
```

视频和问题 ID 可重复。可单独删除指定的 control 或 conflict，且至少保留一个
conflict；删除后可没有 control，并允许仅剩一个 conflict，无须新增筛选标记。
删除视频会移除其整个 JSON 条目，包括 prompt、description、全部 video/description
QA 及其中的 Judge 历史；保留其他视频的历史、共享问题及其 question-only 结果。
删除问题会清除该 ID 的共享/私有题目和 QA/Judge、question-only/filter 历史，
并同步清理视频 `question_ids` 关联。带人工裁剪备份的 case 保留 schema 例外。
任一指定 ID 不存在时
不会执行删除。`--all` 不与视频/问题选择混用：先预检全部选中 case 的 JSON 和视频
路径，再删除 JSON 及其中记录的视频文件，仅移除空父目录，保留目录内其他资产。
本地视频缺失不阻止删除 JSON。源 Markdown、远端任务和评测结果文件独立保存。

离线检查工作 case 可运行：

```bash
python scripts/dataset_construction/run.py audit --group classic_fairy_tale_film_conflicts \
  --output artifacts/dataset_construction/audit.json
```

## 模型服务与 QA/Judge

本地 vLLM 启动脚本默认允许访问 `VIKON/videos/`。数据存放在其他位置时，在启动服务前设
`VIKON_ROOT=/path/to/VIKON`，或用 Cosmos 的 `VIDEO_ROOT` 和其他脚本的 `MEDIA_ROOT`
直接指定媒体目录。评测客户端和服务端须能读取同一绝对 MP4 路径。
只运行文字条件时，可以用 `TEXT_ONLY=1` 启动本地服务。

| `--model` | 支持的 `--reasoning` | 输出上限参数 |
|---|---|---|
| `gemini-3.1-pro`、`gemini-4-argon`、`kimi-k3` | on | 服务配置 |
| `qwen3.8-max` | on、off | 服务配置 |
| `cosmos3-nano`、`cosmos3-super` | on、off | `--cosmos-max-tokens` |
| `gemma4-31b`、`gemma4-12b` | on、off | `--gemma-max-tokens` |
| `qwen3.8-27b` | on、off | `--qwen38-max-tokens` |
| `qwen3-vl-32b-instruct`、`qwen3-vl-8b-instruct` | off | `--qwen3-vl-max-tokens` |
| `qwen3-vl-32b-thinking`、`qwen3-vl-8b-thinking` | on | `--qwen3-vl-max-tokens` |

支持切换的模型默认为 on，固定模式使用表中的设置。九个本地模型默认输出预算为
8192 tokens。开启本地推理时，`--thinking-token-budget` 默认为 6144，须小于输出上限。
模型 ID、采样参数和请求协议见 [plan.md](../../plan.md#模型配置与采样协议)。

本地服务启动脚本在 Linux/Bash、Conda 和兼容的 vLLM 环境中运行：

```bash
bash scripts/vllm/start_cosmos_nano_vllm.sh
# 切换至 Super：先停止 Nano 服务，再启动以下脚本；二者默认均使用端口 8000
bash scripts/vllm/start_cosmos_super_vllm.sh
bash scripts/vllm/start_gemma4_vllm.sh --model google/gemma-4-31B-it
# 切换 12B 前先停止当前 Gemma 服务；两者默认共用端口 8001
bash scripts/vllm/start_gemma4_vllm.sh --model google/gemma-4-12B-it
bash scripts/vllm/start_qwen38_vllm.sh
# Qwen3-VL 默认 32B Instruct；8B/32B 共用端口 8003，切换前先停止当前服务
bash scripts/vllm/start_qwen3_vl_vllm.sh
QWEN_MODEL=Qwen/Qwen3-VL-32B-Thinking bash scripts/vllm/start_qwen3_vl_vllm.sh
QWEN_MODEL=Qwen/Qwen3-VL-8B-Instruct bash scripts/vllm/start_qwen3_vl_vllm.sh
QWEN_MODEL=Qwen/Qwen3-VL-8B-Thinking bash scripts/vllm/start_qwen3_vl_vllm.sh
# 本地路径必须指定 variant；QWEN_SIZE 省略时默认 32B，对外使用对应官方 ID
QWEN_MODEL=/实际模型目录 QWEN_VARIANT=thinking bash scripts/vllm/start_qwen3_vl_vllm.sh
QWEN_MODEL=/实际8B模型目录 QWEN_VARIANT=thinking QWEN_SIZE=8B bash scripts/vllm/start_qwen3_vl_vllm.sh
# Gemma 仅查看启动命令
DRY_RUN=1 bash scripts/vllm/start_gemma4_vllm.sh
# Qwen27B dry-run 无需激活 Conda 或安装 vLLM
DRY_RUN=1 bash scripts/vllm/start_qwen38_vllm.sh
DRY_RUN=1 QWEN_MODEL=Qwen/Qwen3-VL-32B-Thinking bash scripts/vllm/start_qwen3_vl_vllm.sh
# 提高客户端总预算时，同步提高对应服务的上限并重启
MAX_OUTPUT_TOKENS=16384 bash scripts/vllm/start_qwen38_vllm.sh
```

五个启动脚本均接受 `MAX_OUTPUT_TOKENS` 正整数，默认 8192，通过
`--override-generation-config` 设置服务端输出上限。提高客户端 `--*-max-tokens` 时，
也需提高此上限，并保证输入 token（含视频）与输出能放入服务端上下文。
本次更新增加 `--reasoning-config`，必须用更新后的脚本重启已有服务。
Cosmos、Qwen27B 和 Qwen3-VL Thinking 使用 `<think>` / `</think>`，Gemma 使用
`<|channel>thought\n` / `<channel|>`（`\n` 是实际换行）；达到推理预算时只注入结束
标记，继续自然生成正文。Cosmos 保留无 parser 模式，Gemma/Qwen 分别保留
`gemma4` / `qwen3` parser；具体配置和 vLLM 0.29.0 实现依据见
[plan.md](../../plan.md#模型配置与采样协议)。
Qwen3-VL Instruct 不启用 parser，不发送思考预算或思考边界配置。

Cosmos 默认激活 `vllm` 环境、GPU 0 单卡、BF16、端口 8000、`MAX_NUM_SEQS=4`。
`VIDEO_ROOT` 默认为 `VIKON/videos/`，`TENSOR_PARALLEL_SIZE`、`CUDA_VISIBLE_DEVICES`、
`MAX_NUM_SEQS`、`GPU_MEMORY_UTILIZATION`、`VLLM_HOST`、`VLLM_PORT` 可覆盖。
无需添加模型架构覆盖参数。

Gemma 默认 `vllm` 环境、GPU 1 单卡（`CUDA_VISIBLE_DEVICES=1`、`TENSOR_PARALLEL_SIZE=1`）、
BF16、32K 上下文、`MAX_NUM_SEQS=2`、
端口 8001，默认启动 31B。`--model MODEL` 或 `--model=MODEL` 优先于 `GEMMA_MODEL`，
其余参数透传给 vLLM；默认服务名随模型变化，可用 `GEMMA_SERVED_MODEL_NAME` 或
`--served-model-name` 显式覆盖。31B 默认保留固定 revision，12B 使用仓库默认版本，
均可用 `GEMMA_REVISION` 覆盖；`GEMMA_CONDA_ENV` 可覆盖环境。
其余部署参数与 Cosmos 同名，另支持 `MAX_MODEL_LEN`、`MEDIA_ROOT` 和 `TEXT_ONLY=1`。

Qwen27B 默认 `vllm` 环境、GPU 0 单卡、BF16、65536 上下文、`MAX_NUM_SEQS=1`、
端口 8002，加载视觉模块并启用 `qwen3` reasoning parser。`QWEN_MODEL` 可指定已下载
模型目录，`QWEN_CONDA_ENV` 覆盖 Conda 环境；`TENSOR_PARALLEL_SIZE`、
`CUDA_VISIBLE_DEVICES`、`MAX_MODEL_LEN`、`MAX_NUM_SEQS`、`GPU_MEMORY_UTILIZATION`、
`VLLM_HOST`、`VLLM_PORT`、`MEDIA_ROOT`、`ENFORCE_EAGER` 均可覆盖。
默认 `HF_HUB_OFFLINE=1`，也可覆盖 `HF_HOME` / `HF_HUB_CACHE`；默认只从已有缓存
加载。所有脚本默认 `HF_HOME=/cache/huggingface`，接受追加的 vLLM 参数。

Qwen3-VL 默认 `vllm` 环境、GPU 0 单卡、BF16、16384 上下文、`MAX_NUM_SEQS=32`、
输出上限 8192、端口 8003，沿用 Qwen27B 的部署覆盖项和 HF 缓存设置。
四个标准 `QWEN_MODEL` ID 自动识别 8B/32B 和 Instruct/Thinking；自定义路径必须设置
`QWEN_VARIANT=instruct|thinking`，用 `QWEN_SIZE=8B|32B` 指定尺寸，省略时默认 32B。
未知版本、无效尺寸或显式配置与标准 ID 冲突时直接报错。
对外服务名固定为对应官方 ID，不能通过追加 `--served-model-name` 覆盖。
Thinking 自动加入 `--reasoning-parser qwen3` 及 `<think>` / `</think>` 边界；
Instruct 不加入 parser，两者均不在服务端设置 thinking 模式开关。

视频须为客户端与服务端均可读取的 MP4，且位于允许的媒体目录内。
QA 预检从 `/v1/models` 获取服务模型 ID；Qwen3-VL 需要该列表包含选中的准确官方 ID。
Description 与 question-only 都可使用 `TEXT_ONLY=1` 启动本地服务。

Cosmos、Gemma、本地 Qwen27B、四个 Qwen3-VL 和云端 Qwen Max 的 video/control 均按 1 fps 采样。
Gemma 客户端与启动脚本设置 `media_io_kwargs.video.fps=1`、`num_frames=-1`，
由加载器采样一次，取消固定 32 帧上限。Cosmos、本地 Qwen27B 和四个 Qwen3-VL 加载器使用
`opencv/num_frames=-1/fps=-1` 保留原始帧，
客户端与启动脚本设置 `mm_processor_kwargs.fps=1`，由模型处理器采样一次，
并设置 `do_sample_frames=true`，保留原有帧数边界；Qwen Max 视频内容项设置 `fps=1`。
Description 和 question-only 请求不携带视频采样参数。完整参数见
[plan.md](../../plan.md#模型配置与采样协议)。更新服务端采样默认值需要重启对应服务；
如果要在相同选择中重新生成回答，使用 `--force-qa`。

## 进度、输出与汇总

每个配置启动时显示 `[i/N]`、模型、类别、输入、推理设置和阶段。QA 逐题保存，both 模式
在回答保存后即可判分。QA 的分母是所选题数，Judge 的分母是已有回答数。单独运行
Judge 时显示 `QA available` 和 `Missing QA`，缺答不影响已有回答全部判完后的退出状态。
单独运行 QA 时显示 `Judge: skipped`。

每个配置结束后更新运行摘要。批次结束时列出成功、失败、中断和未启动的配置数，写入 `results/runs/<run_id>/summary.txt`。
请求或写入错误返回 1，Ctrl+C 返回 130，成功返回 0。
中断后使用同一结果根目录和选择参数续跑。若已用 force 清理过，普通续跑即可补齐剩余题。

每个 case 保存一份 JSON，每条回答包含输入条件、推理开关、题目身份、原始回答、最终答案、
可选的独立 reasoning 和判分。Judge 只读取保存的 `final_answer`。每条 QA 初始
`verdict` 为 `null`，判分时更新原记录。另有 `judge_model` 标识已保存的判分。

`summarize.py` 读取新格式结果，按模型、类别、输入和推理设置逐题计数。两个 rate 的分母均
包含 `unjudgeable`，分母为零时返回 `null`。可以在无凭据或模型服务的机器上生成报告。

```bash
python scripts/summarize.py
python scripts/summarize.py --model gemma4-31b --category science stories --reasoning on
python scripts/summarize.py --model qwen3.8-max --input-condition normal_videos --filter passed
```

无筛选报告写入 `summaries/evaluation/all`。筛选报告的目录由选择参数生成，重复同一组参数
会更新同一目录中的 `summary.json` 和 `report.md`。可用 `--results-dir` 指定结果根目录。
`--filter passed` 要求同一模型、case、问题 scope、问题 ID 和推理设置的 question-only 已判为
`context-grounded`，适用于视频和描述条件。

### 本地推理预算验收

启动目标模型服务后，可在临时结果目录中用文字输入检查低推理预算下服务继续生成正文的行为。

```bash
python scripts/evaluate.py --model qwen3.8-27b --category algorithms --case-id bst_inserts_larger_value_on_left --input-condition question_only --reasoning on --stage qa --thinking-token-budget 128 --qwen38-max-tokens 1024 --results-dir artifacts/evaluation-budget-check
```

检查 `raw_answer` 的末行和独立的 `reasoning`，再用相同选样和推理设置执行
`--stage judge`。查看 `verdict` 是否更新在同一条回答上。

### 本地答案续写验收

本地模型首次输出截断或缺少有效末行时，调度器最多追加一次 256-token assistant 续写。
运行摘要显示格式恢复和截断计数。实际截断时在同一运行目录追加 `max_tokens.jsonl`，
可核对题目、阶段、预算、结束原因及当时的正文。成功的回答保存在 case JSON 中，独立返回的推理
保存在 `reasoning`，送判文本与 `final_answer` 相同。
