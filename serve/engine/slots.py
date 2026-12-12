"""Admission to the batch slots by request priority, then first come (vLLM's priority policy): no request passes an older
one of the same priority, so with every request at the default priority it is vLLM's FCFS."""
from __future__ import annotations

import itertools

class Waiter:
    __slots__ = ("ticket", "priority")

    def __init__(self, ticket: int, priority: int = 0):
        self.ticket, self.priority = ticket, priority


class RoomWaiter:
    """A request's place in the line for KV room: `priority` then `arrival` order it, `ends` is the slot-end count when it
    last asked."""
    __slots__ = ("arrival", "ends", "priority")

    def __init__(self, arrival: int, priority: int = 0):
        self.arrival, self.ends, self.priority = arrival, None, priority


class AdmissionQueue:
    """Requests waiting for a free slot, lowest priority value first and oldest first within one: that one takes the next
    free slot. All calls are made under the caller's lock."""

    def __init__(self):
        self.waiters, self._tickets = [], itertools.count()
        self.room, self._arrivals = [], itertools.count()

    def join(self, priority: int = 0) -> Waiter:
        w = Waiter(next(self._tickets), priority)
        self.waiters.append(w)
        return w

    def leave(self, w: Waiter) -> None:
        if w in self.waiters:
            self.waiters.remove(w)

    def may_go(self, w: Waiter) -> bool:
        """Whether `w` may take a free slot now: no waiter is ahead of it."""
        return not self.waiters or min(self.waiters, key=lambda x: (x.priority, x.ticket)) is w

    def arrive(self, priority: int = 0) -> RoomWaiter:
        """A request's place for KV room, fixed for its life: by priority, then older requests first."""
        return RoomWaiter(next(self._arrivals), priority)

    def _room_enter(self, w: RoomWaiter) -> None:
        if w not in self.room:
            self.room.append(w)
            self.room.sort(key=lambda x: (x.priority, x.arrival))

    def room_may_ask(self, w: RoomWaiter, ends: int, idle: bool) -> bool:
        """Whether `w` may ask the engine for room now. With nobody waiting for room any request may; once one waits,
        only the first in line asks, and only after a slot ended since its last ask (or when no slot runs)."""
        if not self.room:
            return True
        self._room_enter(w)
        return self.room[0] is w and (w.ends is None or w.ends != ends or idle)

    def room_refused(self, w: RoomWaiter, ends: int) -> None:
        """The engine had no room for `w`: it keeps its place and asks again after the next slot end."""
        self._room_enter(w)
        w.ends = ends

    def room_leave(self, w: RoomWaiter) -> None:
        """`w` was admitted, or gave up; the next in line asks at once."""
        if w not in self.room:
            return
        head = self.room[0] is w
        self.room.remove(w)
        if head and self.room:
            self.room[0].ends = None

    def __len__(self) -> int:
        return len(self.waiters)
