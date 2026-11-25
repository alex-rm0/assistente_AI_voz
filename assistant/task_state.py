"""Active and paused task transitions for a work session."""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from assistant.conversation import ActiveTaskContext, WorkSession


_FINISHED = {"completed", "cancelled"}


def find_task_by_id(session: WorkSession, task_id: str) -> ActiveTaskContext | None:
    active = session.active_task
    if active is not None and active.id == task_id:
        return active
    return next((task for task in session.paused_task_stack if task.id == task_id), None)


def pause_active_task(session: WorkSession, touch: Callable[[ActiveTaskContext], None]) -> bool:
    task = session.active_task
    if task is None or task.status in _FINISHED:
        return False
    task.status = "paused"
    touch(task)
    session.paused_task_stack = [paused for paused in session.paused_task_stack if paused.id != task.id]
    session.paused_task_stack.append(task)
    session.active_task = None
    return True


def resume_task(
    session: WorkSession,
    task: ActiveTaskContext,
    *,
    touch: Callable[[ActiveTaskContext], None],
    missing_fields: Callable[[ActiveTaskContext], list[str]],
) -> None:
    current = session.active_task
    if current is not None and current.id != task.id:
        pause_active_task(session, touch)
    session.paused_task_stack = [paused for paused in session.paused_task_stack if paused.id != task.id]
    task.status = "collecting" if missing_fields(task) else "ready"
    touch(task)
    session.active_task = task
