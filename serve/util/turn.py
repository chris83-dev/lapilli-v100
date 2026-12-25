"""(Lapilli, v0.14) The turn of an engine that runs one request at a time: a lock whose waiters keep their place.

A request that waits for a threading.Lock asks for it again every ten seconds, to tell its client that it is still there, and goes
to the end of the line each time: eight requests behind an answer of 21 seconds ran as 4 5 6 7 1 2 3. Here it asks with the place it took
when it came. A request's `priority` (a lower value first, default 0) comes before the arrival, as in the line of an engine of
several slots (serve/engine/slots.py)."""
from __future__ import annotations

import itertools
import threading


class Turn:
    """threading.Lock's methods, and place()."""

    def __init__(self):
        self._cv, self._held = threading.Condition(), False
        self._line: list[tuple[int, int]] = []               # who waits at this moment, by place
        self._arrivals = itertools.count()

    def place(self, priority: int = 0) -> tuple[int, int]:
        """A place in the line, for acquire: the same one each time a request asks again."""
        return priority, next(self._arrivals)

    def acquire(self, blocking: bool = True, timeout: float = -1, place: tuple[int, int] | None = None) -> bool:
        """The turn, when nobody who waits now is ahead. Who has left the line between two calls holds nobody up."""
        with self._cv:
            place = place or self.place()
            self._line.append(place)
            try:
                mine = self._cv.wait_for(lambda: not self._held and min(self._line) == place,
                                         0 if not blocking else None if timeout is None or timeout < 0 else timeout)
                self._held = self._held or mine
                return mine
            finally:
                self._line.remove(place)
                if not self._held:                           # the next one may have been waiting for this one to go
                    self._cv.notify_all()

    def release(self) -> None:
        with self._cv:
            if not self._held:
                raise RuntimeError("release unlocked turn")
            self._held = False
            self._cv.notify_all()

    def wanted(self) -> bool:
        """Whether someone waits for the turn at this moment."""
        with self._cv:
            return bool(self._line)

    def locked(self) -> bool:
        return self._held

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()
