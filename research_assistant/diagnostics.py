"""Describe failures without including credentials, prompts or provider bodies."""

import traceback

from research_assistant.policy import ExecutionStopped


def failure_details(error: BaseException, *, depth: int = 0) -> dict[str, object]:
    """Retain exception identity and code locations, excluding arbitrary messages."""
    details: dict[str, object] = {
        "type": type(error).__name__,
        "frames": [
            {"file": frame.filename, "line": frame.lineno, "function": frame.name}
            for frame in traceback.extract_tb(error.__traceback__)
        ],
    }
    if isinstance(error, ExecutionStopped):
        details["reason"] = error.reason
    for name in ("sqlite_errorname", "status_code"):
        value = getattr(error, name, None)
        if isinstance(value, (str, int)):
            details[name] = value
    cause = error.__cause__ or error.__context__
    if cause is not None and cause is not error and depth < 3:
        details["cause"] = failure_details(cause, depth=depth + 1)
    return details
