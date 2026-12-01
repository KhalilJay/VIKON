
# QA 与 Judge 的同机并发

常规评测使用 [evaluate.py](../evaluate.py)，VKCD、TCD 和 SEASON 的 Judge 也参与共享的
OpenRouter 限额。实验输入、部署及运行命令见 [脚本手册](pipeline.md)。

## 并发与额度

| 参数 | 默认值 |
|---|---:|
| `--qa-concurrency` | Cosmos3-Super 为 4，其余为 32 |
| `--qa-service-concurrency` | 32 |
| `--qa-rpm` | 本地模型为 0，云端模型为 60 |
| `--judge-concurrency` | 32 |
| `--judge-rpm` | 60 |
| `--openrouter-concurrency` | 32 |
| `--openrouter-rpm` | 60 |
| `--timeout` | 600 秒 |
| `--max-retries` | 3 次 |

RPM 为 0 表示取消相应频率限制。QA 服务并发按服务端点与凭据分组，QA RPM 进一步按模型分组。
Gemini QA 和 Judge 共用 OpenRouter 的并发与 RPM。并行命令共用同一限额时须采用相同的限额设置。
各阶段仅在有待执行任务时申请额度并检查服务。线程池并发可独立调整。

```bash
python scripts/evaluate.py --model gemini-3.1-pro --category stories --qa-concurrency 8 --judge-concurrency 8
python scripts/evaluate.py --model qwen3.8-max --category science --input-condition question_only --stage qa
python scripts/evaluate.py --model qwen3.8-max --category science --input-condition question_only --stage judge
```

## 任务认领与续跑

同一机器上，普通运行可以重叠选择范围。调度器按结果路径、题目、输入条件、推理设置和
阶段认领任务，Judge 认领额外包含最终答案。认领和写入时在文件锁内重新读取结果；写入时
只合并本题的新回答或判分，再原子替换 case JSON。模型请求、退避和媒体准备在 case 锁之外进行。
QA 结果一旦保存，both 模式即允许该题进入 Judge。两个阶段交替申请额度，积压较多时暂缓新 QA。

同机协调数据库和锁位于 `artifacts/pipeline_runtime/`。应在全部命令退出后再维护此目录。
Ctrl+C 停止派发并等待在途请求，仍会保存其成功结果。重复同一命令即可从已提交的 case 结果续跑。
网络退避与一次最终答案修复分别计数，重试期间保留任务所有权，并在重发前重新申请额度。

## Force 与离线汇总

Force 对所选 case 结果文件使用独占注册。申请阶段资源并完成预检后，
`--force-qa` 清理选中的 QA 及判分，`--force-judge` 只清理选中的判分。普通续跑可以
补齐 force 中断后的题。已有回答按题目身份续跑，更新数据或生成配置后可用 force 重跑受影响范围。

`summarize.py` 直接读取原子替换的结果文件，汇总时无需凭据、模型服务或协调数据库。
加入 `--method VKCD`、`--method TCD` 或 `--method SEASON` 可选择对比解码结果。
要获得同一时点的完整批次结果，等写入命令结束后再汇总。
