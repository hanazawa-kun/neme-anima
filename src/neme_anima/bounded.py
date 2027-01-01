"""Bounded task submission: never queue thousands of futures at once."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Executor, Future, wait
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


def iter_bounded(
    pool: Executor, fn: Callable[[T], R], items: Iterable[T], *,
    window: int, ordered: bool = True,
) -> Iterator[R]:
    """Yield ``fn(item)`` results while keeping at most ``window`` tasks submitted.

    ``ordered=True`` yields in input order (deterministic logs); otherwise in
    completion order. If a task raises, or the consumer stops iterating, every
    task that has not started is cancelled instead of being run to the end.
    """
    window = max(1, window)
    it = iter(items)
    pending: deque[Future] = deque()
    try:
        while True:
            while len(pending) < window:
                try:
                    item = next(it)
                except StopIteration:
                    break
                pending.append(pool.submit(fn, item))
            if not pending:
                return
            if ordered:
                yield pending.popleft().result()
            else:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for fut in done:
                    pending.remove(fut)
                    yield fut.result()
    finally:
        for fut in pending:
            fut.cancel()
