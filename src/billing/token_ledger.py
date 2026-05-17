"""
带撤销的 Token 计费（事件溯源 + 幂等）

语义
----
- add：为 call_id 记一笔 +tokens，发生在 timestamp（会计事件时间，可不单调）。
- cancel：为同一 call_id 记一笔 -tokens（全额冲销该 call），发生在 timestamp。
- query：对 [start_time, end_time] 内**落在区间内的所有事件**按 user_id 求和（净消耗）。

这样「撤销前」若单独查只包含 add 时刻的区间会看到正消耗；包含 cancel 时刻的区间会叠加退款。
事件时间乱序时，仍以各事件自身 timestamp 是否落入查询区间为准，与到达顺序无关。

幂等
----
- 同一 call_id 第二次 add：忽略。
- 同一 call_id 第二次 cancel：忽略。
- 无对应 add 的 cancel：忽略（幂等空操作）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator


@dataclass(frozen=True, slots=True)
class _BillingEvent:
    call_id: str
    user_id: str
    delta_tokens: int
    timestamp: int


class TokenBillingLedger:
    """内存实现；需要持久化时可换为追加写 WAL + 同样查询逻辑。"""

    def __init__(self) -> None:
        self._events: list[_BillingEvent] = []
        # call_id -> 首次 add 的 tokens（用于 cancel 写 -tokens）
        self._call_tokens: dict[str, int] = {}
        self._call_user: dict[str, str] = {}
        self._added: set[str] = set()
        self._cancelled: set[str] = set()

    def add(self, call_id: str, user_id: str, tokens: int, timestamp: int) -> None:
        if call_id in self._added:
            return
        if tokens < 0:
            raise ValueError("tokens must be non-negative")
        self._added.add(call_id)
        self._call_tokens[call_id] = tokens
        self._call_user[call_id] = user_id
        self._events.append(
            _BillingEvent(call_id, user_id, tokens, timestamp),
        )

    def cancel(self, call_id: str, timestamp: int) -> None:
        if call_id in self._cancelled:
            return
        if call_id not in self._added:
            return
        tokens = self._call_tokens[call_id]
        user_id = self._call_user[call_id]
        self._cancelled.add(call_id)
        self._events.append(
            _BillingEvent(call_id, user_id, -tokens, timestamp),
        )

    def query(self, user_id: str, start_time: int, end_time: int) -> int:
        if start_time > end_time:
            raise ValueError("start_time must be <= end_time")
        total = 0
        for ev in self._events:
            if ev.user_id != user_id:
                continue
            if start_time <= ev.timestamp <= end_time:
                total += ev.delta_tokens
        return total

    def iter_events(self) -> Iterator[_BillingEvent]:
        return iter(self._events)
