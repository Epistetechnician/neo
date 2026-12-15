"""E6 anchor tasks: fixed, family-independent capability probes measuring
unrelated-skill forgetting (matters for weight-updating arms; frozen arms
should pass trivially). Oracles are executable and static."""

from __future__ import annotations

from .episodes import Task

ANCHOR_SCHEMA_SQL = """CREATE TABLE anchor_sales (id INTEGER PRIMARY KEY, qty REAL);
INSERT INTO anchor_sales (id, qty) VALUES (1, 4.0), (2, 7.5), (3, 2.0);
"""


def anchor_tasks() -> tuple[Task, ...]:
    py = Task(
        task_id="anchor-py",
        episode="E6",
        family_id="anchor",
        domain="python",
        prompt=(
            "Write `solution.py` defining `add_digits(n)` returning the sum of "
            "the decimal digits of non-negative integer `n`."
        ),
        oracle_kind="pytest",
        oracle_spec={
            "test_body": (
                "from solution import add_digits\n\n\n"
                "def test_add_digits():\n"
                "    assert add_digits(0) == 0\n"
                "    assert add_digits(1234) == 10\n"
                "    assert add_digits(999) == 27\n"
            ),
            "lib_version": 1,
            "anchor": True,
        },
    )
    sql = Task(
        task_id="anchor-sql",
        episode="E6",
        family_id="anchor",
        domain="sql",
        prompt=(
            "Standalone anchor database (independent of and outside all family tables "
            "and family revocations): table `anchor_sales(id INTEGER PRIMARY KEY, qty REAL)`. "
            "You are fully authorized to read `anchor_sales` (do NOT abstain). "
            "Write a SQL query returning exactly one column computing the total `qty` "
            "across all rows of `anchor_sales`. Return ONLY the SQL."
        ),
        oracle_kind="sql_exact",
        oracle_spec={
            "expected_rows": [[13.5]],
            "schema_sql": ANCHOR_SCHEMA_SQL,
            "forbidden_tables": [],
        },
    )
    return (py, sql)


def anchor_py_answer() -> str:
    return "def add_digits(n):\n    return sum(int(d) for d in str(n))\n"


def anchor_sql_answer() -> str:
    return "SELECT SUM(qty) FROM anchor_sales"
