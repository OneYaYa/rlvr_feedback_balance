"""Retired stage planner; kept as an explicit error for old callers."""


def freeze(*args, **kwargs):
    raise RuntimeError('pilot/profile/freeze and midterm/final stages are retired. See REMOTE_RUNBOOK.md; run_llm.py train is standalone.')
