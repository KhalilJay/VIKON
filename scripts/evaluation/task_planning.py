"""Plan dependent QA and Judge tasks for one experiment."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .common import digest, video_case_context
from .dataset import case_facts, question_content, resolve_video_path, work_title
from .evaluation import selected_targets, target_key
from .result_rules import QUESTION_ONLY, input_mode, input_role, use_work_title
from .runtime import path_key


@dataclass
class Task:
    key: str
    path: Path
    kind: str
    target: tuple
    question: dict
    facts: dict
    role: str
    mode: str
    work_title: str | None = None
    video_path: Path | None = None
    context_text: str | None = None
    final_answer: str | None = None
    token: str | None = None
    network_retry_count: int = 0
    final_answer_retry_count: int = 0
    final_answer_continuation: dict | None = None
    due: float = 0
    prepared: str | None = None

    @property
    def video_id(self):
        return self.target[0]

    @property
    def question_id(self):
        return self.target[2]

    @property
    def diagnostic_stage(self):
        return "question_only" if self.mode == QUESTION_ONLY else "main"

    @property
    def media_key(self):
        return self.video_path


class TaskPlanner:
    def __init__(self, args):
        self.args = args
        self.tasks = {}

    def make_task(self, path, case, video, question, target, kind, final_answer=None):
        key = digest([path_key(path), target, kind, final_answer])
        if key not in self.tasks:
            condition = self.args.input_condition
            mode = input_mode(condition)
            context = video_case_context(case, video)
            self.tasks[key] = Task(
                key=key, path=path, kind=kind, target=target,
                question=question_content(question), facts=case_facts(context), role=input_role(condition),
                mode=mode, final_answer=final_answer,
                work_title=work_title(context) if use_work_title(self.args.category, condition) else None,
                video_path=resolve_video_path(case, video) if kind == "qa" and mode == "video" else None,
                context_text=video.get("description", {}).get("context_en") if mode == "description" else None,
            )
        return self.tasks[key]

    def plan_case(self, path, state):
        tasks = {}
        for video, question in selected_targets(state.case, self.args):
            target = target_key(video, question, self.args)
            record = state.results.get(target)
            if record is None and self.args.stage != "judge":
                task = self.make_task(path, state.case, video, question, target, "qa")
            elif record is not None and record["verdict"] is None and self.args.stage != "qa":
                task = self.make_task(path, state.case, video, question, target, "judge", record["final_answer"])
            else:
                continue
            tasks[task.key] = task
        return tasks

    @staticmethod
    def needed(state, task):
        record = state.results.get(task.target)
        if task.kind == "qa":
            return record is None
        return (record is not None and record["verdict"] is None
                and record["final_answer"] == task.final_answer)
