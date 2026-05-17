"""TokenBillingLedger 行为测试（直接加载模块，避免 import src 触发全局配置）。"""

import importlib.util
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
_ledger_path = project_root / "src" / "billing" / "token_ledger.py"
_spec = importlib.util.spec_from_file_location("billing_token_ledger", _ledger_path)
_mod = importlib.util.module_from_spec(_spec)
sys.modules["billing_token_ledger"] = _mod
assert _spec.loader is not None
_spec.loader.exec_module(_mod)
TokenBillingLedger = _mod.TokenBillingLedger


def test_idempotent_add_cancel():
    b = TokenBillingLedger()
    b.add("c1", "u1", 100, 10)
    b.add("c1", "u1", 999, 20)  # ignored
    assert b.query("u1", 0, 100) == 100
    b.cancel("c1", 50)
    b.cancel("c1", 60)  # ignored
    assert b.query("u1", 0, 100) == 0  # +100@10 与 -100@50 均在区间内


def test_query_window_only_add():
    b = TokenBillingLedger()
    b.add("c1", "u1", 100, 10)
    b.cancel("c1", 200)
    assert b.query("u1", 0, 15) == 100  # 撤销前：区间内只有 add
    assert b.query("u1", 150, 250) == -100  # 区间内只有 cancel
    assert b.query("u1", 0, 250) == 0


def test_out_of_order_timestamps():
    b = TokenBillingLedger()
    b.add("a", "u", 10, 100)
    b.cancel("a", 50)  # 到达顺序晚于 add，但事件时间更早
    assert b.query("u", 40, 60) == -10  # 仅 cancel@50 落入区间
    assert b.query("u", 90, 110) == 10  # 仅 add@100
    assert b.query("u", 0, 200) == 0  # 两笔都在则净额为 0


def test_cancel_without_add():
    b = TokenBillingLedger()
    b.cancel("ghost", 1)
    assert b.query("u", 0, 10) == 0


if __name__ == "__main__":
    test_idempotent_add_cancel()
    test_query_window_only_add()
    test_out_of_order_timestamps()
    test_cancel_without_add()
    print("ok")
