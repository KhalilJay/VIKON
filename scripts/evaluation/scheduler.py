"""Schedule QA and Judge independently using shared task and request admission."""
from __future__ import annotations

import random
import sys
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

from .common import PipelineError, digest
from .dataset import resolve_video_path
from .evaluation import completion_counts, preclear_force, selected_targets
from .media_cache import MediaCache
from .paths import require_outside_published_data
from .qa import (
    FINAL_ANSWER_CONTINUATION_MAX_TOKENS, LOCAL_QA_CONFIGS, MissingFinalAnswerError,
    TruncatedAnswerError, prepare_final_answer_continuation, qa_service_endpoint,
)
from .qa_diagnostics import QADiagnostics
from .results import ResultStore
from .result_rules import DESCRIPTION, VIDEO_CONDITIONS
from .runtime import RUNTIME_DIR, Runtime, case_lock, path_key
from .settings import AUTHOR_JUDGE_MODEL
from .task_execution import TaskExecutor
from .task_planning import TaskPlanner
from .transport import OPENROUTER_URL, TransportError, is_retryable


class Engine:
    def __init__(self, args, runtime, store, loaded, diagnostics, max_token_log):
        self.args, self.runtime, self.store = args, runtime, store
        self.diagnostics = diagnostics
        self.cases = dict(loaded)
        self.versions = runtime.versions()
        self.dirty = set(self.cases)
        self.case_plans = {}
        self.planner = TaskPlanner(args)
        self.execution = TaskExecutor(args, diagnostics, store, max_token_log)
        self.media_cache = MediaCache(args.qa_model, self.planner.tasks)
        self.failed = set()
        self.failed_cases = set()
        self.failed_stages = set()
        self.completed = Counter()
        self.attempts = Counter()
        self.reservations = set()
        self.last_case = {}
        self.resources = {}
        self.resource_keys = {}
        self.admission_roots = {}
        self.interrupted = False

    def ensure_resources(self, kind):
        if kind in self.resource_keys:
            return
        args = self.args
        if kind == "qa":
            self.execution.ensure_backend()
            endpoint = qa_service_endpoint(args.qa_model)
            secret = self.execution.api_key
            service_id = digest([endpoint, digest(secret)])
            service = "qa-service:" + service_id
            rate = "qa-rpm:" + digest([service_id, args.qa_model])
            limits = {service: (args.qa_service_concurrency, 0), rate: (0, args.qa_rpm)}
            root = service
        else:
            self.execution.ensure_judge()
            endpoint, secret = OPENROUTER_URL, self.execution.judge_key
            root = "openrouter:" + digest([endpoint, digest(secret)])
            rate = "judge-rpm:" + digest([root, AUTHOR_JUDGE_MODEL])
            limits = {rate: (0, args.judge_rpm)}
        if endpoint == OPENROUTER_URL:
            root = "openrouter:" + digest([endpoint, digest(secret)])
            limits[root] = (args.openrouter_concurrency, args.openrouter_rpm)
        self.runtime.configure({key: value for key, value in limits.items() if key not in self.resources})
        self.resources.update(limits)
        self.resource_keys[kind] = list(limits)
        self.admission_roots[kind] = root

    def plan(self):
        pending = {}
        for path, state in self.cases.items():
            if path in self.failed_cases:
                continue
            if path in self.dirty:
                self.case_plans[path] = self.planner.plan_case(path, state)
                self.dirty.discard(path)
            pending.update({key: task for key, task in self.case_plans[path].items()
                            if key not in self.failed and task.kind not in self.failed_stages})
        return pending

    def claim(self, task):
        if task.token:
            if not self.runtime.owns(task.key, task.token):
                raise PipelineError("Task ownership changed before request admission")
            return "owned"
        with case_lock(task.path):
            state = self.store.load(task.path)
            if not self.planner.needed(state, task):
                self.cases[task.path] = state
                self.dirty.add(task.path)
                return "cached"
            status, value = self.runtime.claim(task.key)
            if status == "failed":
                raise PipelineError(f"Shared task failed: {value}")
            if status == "owned":
                task.token = value
            return status

    def fail(self, task, exc, *, write=False):
        task.prepared = None
        self.media_cache.trim()
        if task.key not in self.failed:
            if task.kind == "qa" and task.final_answer_retry_count:
                self.diagnostics.record(task.diagnostic_stage, "final_answer_retry_failed")
            print(f"Error: {task.path.stem}/{task.video_id or 'case'}/{task.question_id}/{task.kind}: {exc}",
                  file=sys.stderr, flush=True)
        self.failed.add(task.key)
        if task.token and self.runtime.owns(task.key, task.token):
            self.runtime.finish(task.key, task.token, str(exc) or type(exc).__name__)
        self.reservations.discard((task.path, task.target))
        if write:
            self.failed_cases.add(task.path)

    def request_failed(self, task, permit, exc):
        local = self.args.qa_model in LOCAL_QA_CONFIGS
        if task.kind == "qa" and (isinstance(exc, MissingFinalAnswerError)
                                  or local and isinstance(exc, TruncatedAnswerError)):
            self.runtime.release(permit)
            if task.final_answer_retry_count:
                self.fail(task, exc)
                return
            if local:
                try:
                    task.final_answer_continuation = prepare_final_answer_continuation(
                        exc, self.execution.backend.service, qa_model=self.args.qa_model)
                except PipelineError as continuation_error:
                    self.fail(task, continuation_error)
                    return
            task.final_answer_retry_count = 1
            task.due = time.monotonic()
            self.diagnostics.record(task.diagnostic_stage, "final_answer_retries")
            action = (f"continuing the assistant answer (max_tokens={FINAL_ANSWER_CONTINUATION_MAX_TOKENS})"
                      if local else "repeating the original request")
            print(f"Final-answer retry {task.path.stem}/{task.question_id} (1/1), {action}", flush=True)
            return
        retryable = isinstance(exc, TransportError) and is_retryable(exc)
        delay = max(min(30, 2 ** task.network_retry_count) + random.uniform(0, .5),
                    getattr(exc, "retry_after", None) or 0)
        keys = self.resource_keys[task.kind] if "http 429" in str(exc).lower() else ()
        self.runtime.release(permit, cooldown_keys=keys, delay=delay)
        if retryable and task.network_retry_count < self.args.max_retries:
            task.network_retry_count += 1
            task.due = time.monotonic() + delay
            print(f"Retry {task.path.stem}/{task.question_id}/{task.kind} in {delay:.1f}s "
                  f"(network {task.network_retry_count}/{self.args.max_retries})", flush=True)
        else:
            self.fail(task, exc)

    def ordered(self, tasks, kind):
        cases = defaultdict(deque)
        for task in tasks:
            cases[task.path].append(task)
        last = self.last_case.get(kind)
        while cases:
            paths = sorted(cases, key=str)
            chosen = next((p for p in paths if last is None or str(p) > str(last)), paths[0])
            task = cases[chosen].popleft()
            if not cases[chosen]:
                del cases[chosen]
            yield task
            last = chosen

    def finish(self, future, task, permit, *, draining=False):
        self.media_cache.release(task)
        try:
            output = future.result()
        except Exception as exc:
            if draining:
                self.runtime.release(permit)
                self.fail(task, exc)
            else:
                self.request_failed(task, permit, exc)
            return
        self.runtime.release(permit)
        try:
            if task.path in self.failed_cases:
                raise PipelineError("Case was stopped after a prior write failure")
            self.cases[task.path] = self.runtime.commit(
                task.path, task.key, task.token,
                lambda state: self.execution.merge(state, task, output), store=self.store)
        except Exception as exc:
            self.fail(task, exc, write=True)
            return
        if task.kind == "qa" and task.final_answer_retry_count:
            self.diagnostics.record(task.diagnostic_stage, "final_answer_retry_recovered")
        self.completed[task.kind] += 1
        self.dirty.add(task.path)
        if task.kind == "judge":
            self.reservations.discard((task.path, task.target))
        print(f"{task.kind.upper()} {task.path.stem}/{task.video_id or 'case'}/{task.question_id} "
              f"saved ({self.completed[task.kind]} this run)", flush=True)

    def run(self):
        inflight = {}
        last_refresh = 0
        order = ("qa", "judge")
        with ThreadPoolExecutor(max_workers=self.args.qa_concurrency) as qa_pool, \
             ThreadPoolExecutor(max_workers=self.args.judge_concurrency) as judge_pool, \
             ThreadPoolExecutor(max_workers=2) as media_pool:
            pools = {"qa": qa_pool, "judge": judge_pool}
            try:
                while True:
                    self.runtime.check()
                    finished = [(future, value) for future, value in inflight.items() if future.done()]
                    for future, (task, permit) in finished:
                        self.finish(future, task, permit)
                        inflight.pop(future)
                    now = time.monotonic()
                    if now - last_refresh >= 1:
                        versions = self.runtime.versions()
                        for path in self.cases:
                            key = path_key(path)
                            if versions[key] != self.versions[key]:
                                with case_lock(path):
                                    self.cases[path] = self.store.load(path)
                                self.dirty.add(path)
                        self.versions = versions
                        last_refresh = now
                    pending = self.plan()
                    if not pending and not inflight:
                        break
                    active = {task.key: task.kind for task, _ in inflight.values()}
                    counts = Counter(active.values())
                    waiting_resources = set()
                    progressed = False
                    judge_targets = {(t.path, t.target) for t in pending.values() if t.kind == "judge"}
                    for kind in order:
                        if counts[kind] >= getattr(self.args, kind + "_concurrency"):
                            continue
                        candidates = [task for key, task in pending.items()
                                      if task.kind == kind and key not in active and task.due <= now]
                        for task in self.ordered(candidates, kind):
                            slot = (task.path, task.target)
                            if (kind == "qa" and self.args.stage == "both"
                                    and "judge" not in self.failed_stages and slot not in self.reservations
                                    and len(judge_targets | self.reservations) >= max(64, 4 * self.args.judge_concurrency)):
                                continue
                            try:
                                state = self.claim(task)
                            except Exception as exc:
                                self.fail(task, exc)
                                continue
                            if state != "owned":
                                progressed |= state == "cached"
                                continue
                            try:
                                self.ensure_resources(kind)
                            except (PipelineError, OSError) as exc:
                                self.fail(task, exc)
                                self.failed_stages.add(kind)
                                break
                            try:
                                if not self.media_cache.prepare(task, media_pool):
                                    continue
                                waiting_resources.update(self.resource_keys[kind])
                                permit = self.runtime.reserve(self.resource_keys[kind], self.args.timeout,
                                                              lane=kind, fairness_key=self.admission_roots[kind])
                                if permit is None:
                                    break
                                self.attempts[kind] += 1
                                try:
                                    future = pools[kind].submit(self.execution.request, task, task.prepared)
                                except BaseException:
                                    self.runtime.release(permit)
                                    raise
                                task.prepared = None
                                self.media_cache.pin(task)
                                inflight[future] = (task, permit)
                                if kind == "qa" and self.args.stage == "both":
                                    self.reservations.add(slot)
                                self.last_case[kind] = task.path
                                progressed = True
                                break
                            except Exception as exc:
                                self.fail(task, exc)
                    order = order[::-1]
                    self.runtime.withdraw(set(self.resources) - waiting_resources)
                    if not progressed:
                        time.sleep(.1)
            except KeyboardInterrupt:
                self.interrupted = True
                print("Interrupted: stopping admission and saving in-flight responses.", file=sys.stderr, flush=True)
            finally:
                for future, (task, permit) in inflight.items():
                    self.finish(future, task, permit, draining=True)
                self.runtime.withdraw(self.resources)
                self.media_cache.clear_preparing()


def run_experiment(args, emit, max_token_log):
    store = ResultStore(args)
    require_outside_published_data(RUNTIME_DIR, store.dataset_dir)
    paths = list(store.sources)
    diagnostics = QADiagnostics(include_truncation=args.qa_model in LOCAL_QA_CONFIGS)
    with Runtime(paths, exclusive=args.force_qa or args.force_judge) as runtime:
        loaded = runtime.snapshot(paths, store.load)
        counts = completion_counts(loaded, args)
        engine = Engine(args, runtime, store, loaded, diagnostics, max_token_log)
        try:
            if args.force_qa and counts.targets:
                if args.stage == "both":
                    engine.ensure_resources("judge")
                engine.ensure_resources("qa")
                for _, state in loaded:
                    for video, _ in selected_targets(state.case, args):
                        if args.input_condition in VIDEO_CONDITIONS:
                            resolve_video_path(state.case, video, must_exist=True)
                        elif args.input_condition == DESCRIPTION and "description" not in video:
                            raise PipelineError(f"Missing published description for {state.case['case_id']}/{video['video_id']}")
            elif args.force_judge and counts.answers:
                engine.ensure_resources("judge")
            if args.force_qa or args.force_judge:
                with ExitStack() as stack:
                    for path in sorted(paths, key=path_key):
                        stack.enter_context(case_lock(path))
                    preclear_force(loaded, args, store, runtime)
            engine.run()
        finally:
            counts = completion_counts(runtime.snapshot(paths, store.load), args)
            qa_label = "QA available" if args.stage == "judge" else "QA"
            emit(f"{qa_label}: {counts.answers}/{counts.targets}")
            emit("Judge: skipped" if args.stage == "qa" else f"Judge: {counts.judged}/{counts.answers}")
            if args.stage == "judge":
                emit(f"Missing QA: {counts.targets - counts.answers}")
            if engine.attempts:
                emit(f"This run: requests={dict(engine.attempts)}, saved={dict(engine.completed)}")
            if args.stage != "judge":
                for line in diagnostics.summary_lines():
                    emit(line)
    if engine.interrupted:
        return "interrupted"
    incomplete = ((args.stage != "judge" and counts.answers != counts.targets)
                  or (args.stage != "qa" and counts.judged != counts.answers))
    return "failed" if engine.failed or incomplete else "successful"
