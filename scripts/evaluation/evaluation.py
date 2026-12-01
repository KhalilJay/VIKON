"""Select question targets and count saved answers for one experiment."""
from dataclasses import dataclass

from .common import conflict_question_scopes, question_scope
from .result_rules import QUESTION_ONLY, input_role
from .selection import eligible_videos, filter_questions, video_questions


def selected_targets(case, args):
    question_ids = set(args.question_id or [])
    if args.input_condition == QUESTION_ONLY:
        return filter_questions(case, conflict_question_scopes(case), question_ids)
    videos = eligible_videos(case, role=input_role(args.input_condition),
                             selected_video_ids=set(args.video_id or []))
    return video_questions(case, videos, question_ids)


def target_key(video, question, args):
    scope = question_scope(video)
    video_id = None if args.input_condition == QUESTION_ONLY and scope == "case" else video["video_id"]
    return (video_id, scope, question["question_id"], args.input_condition, args.effort is not None)


@dataclass
class Completion:
    targets: int = 0
    answers: int = 0
    judged: int = 0


def completion_counts(loaded, args):
    counts = Completion()
    for _, state in loaded:
        for video, question in selected_targets(state.case, args):
            counts.targets += 1
            record = state.results.get(target_key(video, question, args))
            if record is not None:
                counts.answers += 1
                counts.judged += record["verdict"] is not None
    return counts


def preclear_force(loaded, args, store, runtime):
    for path, state in loaded:
        changed = False
        for video, question in selected_targets(state.case, args):
            key = target_key(video, question, args)
            record = state.results.get(key)
            if record is None:
                continue
            if args.force_qa:
                del state.results[key]
                changed = True
            elif record["verdict"] is not None:
                record["verdict"] = None
                changed = True
        if changed:
            store.save(path, state)
            runtime.changed(path)
