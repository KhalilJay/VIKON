"""Legacy QA metadata embedded in construction work files."""

from typing import Any


FILTER_RESULT_FIELDS = ("filter_results", "baseline_results")


def filter_field(record: dict[str, Any], name: str) -> Any:
    """Read current metadata first, without rewriting historical records."""
    key = f"filter_{name}"
    return record[key] if key in record else record.get(f"baseline_{name}")


def set_filter_field(record: dict[str, Any], name: str, value: Any) -> None:
    """New records use filter names; resumed records retain their field spelling."""
    key = f"filter_{name}"
    legacy_key = f"baseline_{name}"
    if key not in record and legacy_key in record:
        key = legacy_key
    record[key] = value



def qa_result_input_mode(result: dict[str, Any]) -> str:
    value = result.get("input_mode", "video")
    return value if isinstance(value, str) else ""
