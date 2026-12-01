"""Role-specific execution targets and effective question selection."""
from .common import PipelineError, video_case_context


def filter_questions(case, targets, question_ids):
    selected = [(video, question) for video, question in targets
                if not question_ids or question["question_id"] in question_ids]
    missing = question_ids - {question["question_id"] for _, question in selected}
    if missing:
        raise PipelineError(
            f"Question IDs not found in {case['case_id']}: "
            f"{', '.join(sorted(missing))}"
        )
    return selected


def video_questions(case, videos, question_ids):
    targets = ((video, question) for video in videos
               for question in video_case_context(case, video)["questions"])
    return filter_questions(case, targets, question_ids)


def eligible_videos(case, *, role, selected_video_ids):
    candidates = [video for video in case["videos"] if video["role"] == role]
    missing = selected_video_ids - {video["video_id"] for video in candidates}
    if missing:
        raise PipelineError(
            f"{role.title()} video IDs not found in {case['case_id']}: "
            f"{', '.join(sorted(missing))}"
        )
    return [video for video in candidates
            if not selected_video_ids or video["video_id"] in selected_video_ids]
