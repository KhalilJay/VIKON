"""Execute one QA or Judge request and merge its result under the case lock."""
from .common import PipelineError
from .judging import judge_answer
from .qa import TruncatedAnswerError, get_backend, local_qa_max_tokens, preflight_qa_backend, run_qa_once
from .qa_truncation import split_truncated_response
from .settings import AUTHOR_JUDGE_MODEL
from .task_planning import TaskPlanner
from .transport import require_openrouter_api_key


class TaskExecutor:
    def __init__(self, args, diagnostics, store, max_token_log=None):
        self.args, self.diagnostics, self.store = args, diagnostics, store
        self.max_token_log = max_token_log
        self.backend = get_backend(args.qa_model) if args.stage != "judge" else None
        self.api_key = self.judge_key = None
        self.served = None

    def ensure_backend(self):
        if self.api_key is None:
            api_key = self.backend.require_api_key()
            self.served = preflight_qa_backend(self.args)
            self.api_key = api_key

    def ensure_judge(self):
        if self.judge_key is None:
            self.judge_key = require_openrouter_api_key()

    def request(self, task, media):
        if task.kind == "judge":
            return judge_answer(
                question=task.question, facts=task.facts, role=task.role,
                final_answer=task.final_answer, api_key=self.judge_key, timeout=self.args.timeout,
            )
        try:
            return run_qa_once(
                input_mode=task.mode, video_path=task.video_path, context_text=task.context_text,
                work_title=task.work_title, question=task.question, thinking_effort=self.args.effort,
                qa_model=self.args.qa_model, api_key=self.api_key, timeout=self.args.timeout,
                local_served_model_id=self.served,
                local_max_tokens=local_qa_max_tokens(self.args),
                thinking_token_budget=self.args.thinking_token_budget,
                diagnostics=self.diagnostics, prepared_video_input=media,
                final_answer_continuation=task.final_answer_continuation,
                diagnostic_stage=task.diagnostic_stage,
            )
        except TruncatedAnswerError as exc:
            if self.max_token_log is not None:
                self.log_truncated_answer(task, exc)
            raise

    def log_truncated_answer(self, task, exc):
        response, parameters = exc.raw_response, exc.generation_parameters
        record = {
            "timestamp": exc.timestamp,
            "case_path": str(self.store.sources[task.path]), "case_id": task.path.stem,
            "category": self.args.category, "model": self.args.model,
            "video_id": task.video_id, "question_scope": task.target[1],
            "question_id": task.question_id, "question": task.question["text_en"],
            "input_condition": self.args.input_condition, "reasoning_enabled": task.target[4],
            "final_answer_retry_count": task.final_answer_retry_count,
            "max_tokens": parameters.get("max_tokens"),
            "thinking_token_budget": parameters.get("thinking_token_budget"),
            "finish_reason": response["choices"][0]["finish_reason"],
            **split_truncated_response(response, self.args.qa_model),
        }
        self.max_token_log.append(record)

    @staticmethod
    def merge(state, task, output):
        if not TaskPlanner.needed(state, task):
            raise PipelineError("Saved answer changed while the request was in flight")
        if task.kind == "qa":
            video_id, scope, question_id, condition, reasoning_enabled = task.target
            state.results[task.target] = {
                "video_id": video_id, "question_scope": scope, "question_id": question_id,
                "input_condition": condition, "reasoning_enabled": reasoning_enabled,
                **output, "verdict": None,
            }
        else:
            if state.judge_model not in (None, AUTHOR_JUDGE_MODEL) and any(
                record["verdict"] is not None for record in state.results.values()
            ):
                raise PipelineError("The case already contains verdicts from a different judge model")
            state.results[task.target]["verdict"] = output
            state.judge_model = AUTHOR_JUDGE_MODEL
