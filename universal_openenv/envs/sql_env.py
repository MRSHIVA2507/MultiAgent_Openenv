"""
sql_env.py — SQL Debugging Environment for Universal OpenEnv.

Presents the agent with broken SQL queries across escalating difficulty levels.
The agent must identify the bug type, fix the query, and explain the error.
Grading uses in-memory SQLite execution to verify correctness.

ENV_NAME: "sql"
Tasks: easy_sql_task / medium_sql_task / hard_sql_task
"""

from __future__ import annotations

import random
import re
import sqlite3
import uuid
from typing import Any, Dict, List, Optional, Tuple

from universal_openenv.core.base_env import (
    Action,
    BaseEnv,
    ObservationResult,
    StateSnapshot,
    StepResult,
    TaskSpec,
)
from universal_openenv.core.reward import (
    SQL_REWARD_CONFIG,
    clamp,
    compute_reward,
    efficiency_score,
)


# ---------------------------------------------------------------------------
# Schema Definitions
# ---------------------------------------------------------------------------

# Schema 1: E-commerce (orders, products, customers)
ECOMMERCE_SCHEMA = {
    "tables": {
        "customers": {
            "columns": [
                ("customer_id", "INTEGER PRIMARY KEY"),
                ("name", "TEXT NOT NULL"),
                ("email", "TEXT UNIQUE NOT NULL"),
                ("tier", "TEXT DEFAULT 'free'"),
                ("created_at", "TEXT"),
            ]
        },
        "products": {
            "columns": [
                ("product_id", "INTEGER PRIMARY KEY"),
                ("name", "TEXT NOT NULL"),
                ("price", "REAL NOT NULL"),
                ("category", "TEXT"),
                ("stock", "INTEGER DEFAULT 0"),
            ]
        },
        "orders": {
            "columns": [
                ("order_id", "INTEGER PRIMARY KEY"),
                ("customer_id", "INTEGER"),
                ("product_id", "INTEGER"),
                ("quantity", "INTEGER DEFAULT 1"),
                ("total_amount", "REAL"),
                ("order_date", "TEXT"),
                ("status", "TEXT DEFAULT 'pending'"),
            ]
        },
    },
    "sample_data": {
        "customers": [
            (1, "Alice Johnson", "alice@email.com", "enterprise", "2023-01-15"),
            (2, "Bob Smith", "bob@email.com", "free", "2023-03-22"),
            (3, "Carol Davis", "carol@email.com", "pro", "2023-05-10"),
        ],
        "products": [
            (1, "Widget Pro", 49.99, "hardware", 100),
            (2, "DataSync License", 199.00, "software", 999),
            (3, "Support Plan", 99.00, "service", 50),
        ],
        "orders": [
            (1, 1, 2, 3, 597.00, "2024-01-10", "completed"),
            (2, 2, 1, 1, 49.99, "2024-01-15", "completed"),
            (3, 1, 3, 1, 99.00, "2024-02-01", "pending"),
            (4, 3, 2, 2, 398.00, "2024-02-10", "completed"),
        ],
    },
}

# Schema 2: HR/Employees
HR_SCHEMA = {
    "tables": {
        "employees": {
            "columns": [
                ("employee_id", "INTEGER PRIMARY KEY"),
                ("name", "TEXT NOT NULL"),
                ("department_id", "INTEGER"),
                ("salary", "REAL"),
                ("hire_date", "TEXT"),
                ("manager_id", "INTEGER"),
            ]
        },
        "departments": {
            "columns": [
                ("department_id", "INTEGER PRIMARY KEY"),
                ("name", "TEXT NOT NULL"),
                ("budget", "REAL"),
            ]
        },
        "performance_reviews": {
            "columns": [
                ("review_id", "INTEGER PRIMARY KEY"),
                ("employee_id", "INTEGER"),
                ("year", "INTEGER"),
                ("score", "REAL"),
                ("reviewer_id", "INTEGER"),
            ]
        },
    },
    "sample_data": {
        "departments": [
            (1, "Engineering", 500000.0),
            (2, "Marketing", 200000.0),
            (3, "Sales", 300000.0),
        ],
        "employees": [
            (1, "Emma Wilson", 1, 95000.0, "2020-03-01", None),
            (2, "James Brown", 1, 85000.0, "2021-06-15", 1),
            (3, "Sophia Lee", 2, 75000.0, "2022-01-10", None),
            (4, "Liam Garcia", 3, 70000.0, "2022-09-01", None),
        ],
        "performance_reviews": [
            (1, 1, 2023, 4.5, 1),
            (2, 2, 2023, 3.8, 1),
            (3, 3, 2023, 4.2, 3),
            (4, 4, 2023, 3.5, 4),
        ],
    },
}

# Schema 3: Inventory/Warehouse
INVENTORY_SCHEMA = {
    "tables": {
        "warehouses": {
            "columns": [
                ("warehouse_id", "INTEGER PRIMARY KEY"),
                ("location", "TEXT NOT NULL"),
                ("capacity", "INTEGER"),
            ]
        },
        "items": {
            "columns": [
                ("item_id", "INTEGER PRIMARY KEY"),
                ("name", "TEXT NOT NULL"),
                ("unit_cost", "REAL"),
                ("category", "TEXT"),
            ]
        },
        "inventory": {
            "columns": [
                ("inventory_id", "INTEGER PRIMARY KEY"),
                ("warehouse_id", "INTEGER"),
                ("item_id", "INTEGER"),
                ("quantity", "INTEGER DEFAULT 0"),
                ("last_updated", "TEXT"),
            ]
        },
        "transfers": {
            "columns": [
                ("transfer_id", "INTEGER PRIMARY KEY"),
                ("from_warehouse", "INTEGER"),
                ("to_warehouse", "INTEGER"),
                ("item_id", "INTEGER"),
                ("quantity", "INTEGER"),
                ("transfer_date", "TEXT"),
            ]
        },
    },
    "sample_data": {
        "warehouses": [
            (1, "New York", 10000),
            (2, "Los Angeles", 8000),
            (3, "Chicago", 6000),
        ],
        "items": [
            (1, "Laptop", 800.0, "electronics"),
            (2, "Monitor", 300.0, "electronics"),
            (3, "Keyboard", 50.0, "peripherals"),
            (4, "Mouse", 25.0, "peripherals"),
        ],
        "inventory": [
            (1, 1, 1, 50, "2024-01-01"),
            (2, 1, 2, 100, "2024-01-01"),
            (3, 2, 1, 30, "2024-01-15"),
            (4, 3, 3, 200, "2024-01-20"),
            (5, 2, 4, 150, "2024-02-01"),
        ],
        "transfers": [
            (1, 1, 2, 1, 10, "2024-02-10"),
            (2, 2, 3, 3, 50, "2024-02-15"),
        ],
    },
}


def _setup_db(schema: dict) -> sqlite3.Connection:
    """
    Create an in-memory SQLite database from a schema definition.

    Args:
        schema: Dict with 'tables' (column definitions) and 'sample_data'.

    Returns:
        A sqlite3.Connection with all tables created and sample data inserted.
    """
    conn = sqlite3.connect(":memory:")
    cursor = conn.cursor()

    for table_name, table_def in schema["tables"].items():
        cols = ", ".join(f"{col} {dtype}" for col, dtype in table_def["columns"])
        cursor.execute(f"CREATE TABLE IF NOT EXISTS {table_name} ({cols})")

    for table_name, rows in schema.get("sample_data", {}).items():
        if rows:
            placeholders = ", ".join("?" * len(rows[0]))
            cursor.executemany(
                f"INSERT OR IGNORE INTO {table_name} VALUES ({placeholders})", rows
            )

    conn.commit()
    return conn


def _execute_query(conn: sqlite3.Connection, query: str) -> Tuple[bool, Optional[List], Optional[str]]:
    """
    Execute a SQL query and return success status, results, and error.

    Args:
        conn: SQLite connection.
        query: SQL query string.

    Returns:
        Tuple of (success: bool, rows: Optional[List], error: Optional[str]).
    """
    try:
        cursor = conn.cursor()
        cursor.execute(query)
        rows = cursor.fetchall()
        return True, rows, None
    except sqlite3.Error as exc:
        return False, None, str(exc)


# ---------------------------------------------------------------------------
# Scenario Data — 15+ SQL templates
# ---------------------------------------------------------------------------

EASY_SQL_SCENARIOS = [
    {
        "description": "Missing comma between column names in SELECT",
        "schema": ECOMMERCE_SCHEMA,
        "dialect": "sqlite",
        "broken_query": "SELECT customer_id name email FROM customers WHERE tier = 'enterprise'",
        "fixed_query": "SELECT customer_id, name, email FROM customers WHERE tier = 'enterprise'",
        "error_message": "Error: near 'email': syntax error",
        "expected_output_shape": "3 columns: customer_id, name, email; rows for enterprise customers",
        "error_type": "syntax",
        "explanation_keywords": ["comma", "syntax", "SELECT"],
    },
    {
        "description": "Misspelled SQL keyword SLECT instead of SELECT",
        "schema": ECOMMERCE_SCHEMA,
        "dialect": "sqlite",
        "broken_query": "SLECT * FROM products WHERE price > 100",
        "fixed_query": "SELECT * FROM products WHERE price > 100",
        "error_message": "Error: near 'SLECT': syntax error",
        "expected_output_shape": "All columns from products where price > 100",
        "error_type": "syntax",
        "explanation_keywords": ["misspelled", "keyword", "SELECT"],
    },
    {
        "description": "Missing closing parenthesis in WHERE clause",
        "schema": HR_SCHEMA,
        "dialect": "sqlite",
        "broken_query": "SELECT name, salary FROM employees WHERE (salary > 80000",
        "fixed_query": "SELECT name, salary FROM employees WHERE (salary > 80000)",
        "error_message": "Error: incomplete input",
        "expected_output_shape": "name and salary for employees earning over 80000",
        "error_type": "syntax",
        "explanation_keywords": ["parenthesis", "closing", "syntax"],
    },
    {
        "description": "Missing FROM keyword",
        "schema": INVENTORY_SCHEMA,
        "dialect": "sqlite",
        "broken_query": "SELECT item_id, name, unit_cost items WHERE category = 'electronics'",
        "fixed_query": "SELECT item_id, name, unit_cost FROM items WHERE category = 'electronics'",
        "error_message": "Error: near 'items': syntax error",
        "expected_output_shape": "item_id, name, unit_cost for electronics category",
        "error_type": "syntax",
        "explanation_keywords": ["FROM", "keyword", "missing"],
    },
    {
        "description": "String literal not quoted — missing quotes around value",
        "schema": ECOMMERCE_SCHEMA,
        "dialect": "sqlite",
        "broken_query": "SELECT * FROM orders WHERE status = completed",
        "fixed_query": "SELECT * FROM orders WHERE status = 'completed'",
        "error_message": "Error: near 'completed': syntax error",
        "expected_output_shape": "All order columns where status is 'completed'",
        "error_type": "syntax",
        "explanation_keywords": ["quote", "string", "literal"],
    },
    {
        "description": "Misspelled table name",
        "schema": HR_SCHEMA,
        "dialect": "sqlite",
        "broken_query": "SELECT * FROM employes WHERE department_id = 1",
        "fixed_query": "SELECT * FROM employees WHERE department_id = 1",
        "error_message": "Error: no such table: employes",
        "expected_output_shape": "All employee columns in department 1",
        "error_type": "syntax",
        "explanation_keywords": ["table", "misspelled", "employees"],
    },
    {
        "description": "Missing semicolon at end of query (double statement issue)",
        "schema": INVENTORY_SCHEMA,
        "dialect": "sqlite",
        "broken_query": "SELECT * FROM warehouses ORDER BY capacity DESC LIMIT 1 SELECT * FROM items",
        "fixed_query": "SELECT * FROM warehouses ORDER BY capacity DESC LIMIT 1; SELECT * FROM items",
        "error_message": "Error: near 'SELECT': syntax error",
        "expected_output_shape": "Two result sets: largest warehouse, then all items",
        "error_type": "syntax",
        "explanation_keywords": ["semicolon", "statement", "separator"],
    },
]

MEDIUM_SQL_SCENARIOS = [
    {
        "description": "INNER JOIN should be LEFT JOIN — excludes customers with no orders",
        "schema": ECOMMERCE_SCHEMA,
        "dialect": "sqlite",
        "broken_query": (
            "SELECT c.name, COUNT(o.order_id) as order_count "
            "FROM customers c INNER JOIN orders o ON c.customer_id = o.customer_id "
            "GROUP BY c.customer_id, c.name"
        ),
        "fixed_query": (
            "SELECT c.name, COUNT(o.order_id) as order_count "
            "FROM customers c LEFT JOIN orders o ON c.customer_id = o.customer_id "
            "GROUP BY c.customer_id, c.name"
        ),
        "error_message": "Query runs but excludes customers who have placed no orders",
        "expected_output_shape": "All customers with their order count (0 if none)",
        "expected_results": [
            ("Alice Johnson", 2),
            ("Bob Smith", 1),
            ("Carol Davis", 1),
        ],
        "error_type": "logic",
        "explanation_keywords": ["LEFT JOIN", "INNER JOIN", "excludes", "NULL", "all customers"],
    },
    {
        "description": "Wrong GROUP BY column — grouping by non-unique column",
        "schema": HR_SCHEMA,
        "dialect": "sqlite",
        "broken_query": (
            "SELECT d.name, AVG(e.salary) as avg_salary "
            "FROM employees e JOIN departments d ON e.department_id = d.department_id "
            "GROUP BY e.name"
        ),
        "fixed_query": (
            "SELECT d.name, AVG(e.salary) as avg_salary "
            "FROM employees e JOIN departments d ON e.department_id = d.department_id "
            "GROUP BY d.department_id, d.name"
        ),
        "error_message": "Produces one row per employee instead of per department",
        "expected_output_shape": "One row per department with average salary",
        "expected_results": [
            ("Engineering", 90000.0),
            ("Marketing", 75000.0),
            ("Sales", 70000.0),
        ],
        "error_type": "logic",
        "explanation_keywords": ["GROUP BY", "department", "aggregate", "per department"],
    },
    {
        "description": "Missing WHERE clause causes full-table scan returning all records",
        "schema": INVENTORY_SCHEMA,
        "dialect": "sqlite",
        "broken_query": "SELECT item_id, name, unit_cost FROM items ORDER BY unit_cost DESC",
        "fixed_query": "SELECT item_id, name, unit_cost FROM items WHERE unit_cost > 100 ORDER BY unit_cost DESC",
        "error_message": "Returns all items including cheap ones; business requirement is high-value items only",
        "expected_output_shape": "Items with unit_cost > 100, sorted by cost descending",
        "expected_results": [(1, "Laptop", 800.0), (2, "Monitor", 300.0)],
        "error_type": "logic",
        "explanation_keywords": ["WHERE", "filter", "missing", "condition"],
    },
    {
        "description": "Wrong aggregation function — SUM used instead of COUNT",
        "schema": ECOMMERCE_SCHEMA,
        "dialect": "sqlite",
        "broken_query": (
            "SELECT customer_id, SUM(order_id) as number_of_orders "
            "FROM orders GROUP BY customer_id"
        ),
        "fixed_query": (
            "SELECT customer_id, COUNT(order_id) as number_of_orders "
            "FROM orders GROUP BY customer_id"
        ),
        "error_message": "SUM adds order IDs as numbers; COUNT should be used to count records",
        "expected_output_shape": "customer_id and count of their orders",
        "expected_results": [(1, 2), (2, 1), (3, 1)],
        "error_type": "logic",
        "explanation_keywords": ["COUNT", "SUM", "aggregation", "count records"],
    },
    {
        "description": "HAVING used without GROUP BY — filtering aggregate on all rows",
        "schema": HR_SCHEMA,
        "dialect": "sqlite",
        "broken_query": "SELECT department_id, salary FROM employees HAVING AVG(salary) > 80000",
        "fixed_query": (
            "SELECT department_id, AVG(salary) as avg_salary "
            "FROM employees GROUP BY department_id HAVING AVG(salary) > 80000"
        ),
        "error_message": "HAVING without GROUP BY applies to the entire result set incorrectly",
        "expected_output_shape": "Departments where average salary exceeds 80000",
        "expected_results": [(1, 90000.0)],
        "error_type": "logic",
        "explanation_keywords": ["HAVING", "GROUP BY", "aggregate", "per department"],
    },
]

HARD_SQL_SCENARIOS = [
    {
        "description": "N+1 subquery pattern — correlated subquery in SELECT for every row",
        "schema": ECOMMERCE_SCHEMA,
        "dialect": "sqlite",
        "broken_query": (
            "SELECT c.customer_id, c.name, "
            "(SELECT SUM(o.total_amount) FROM orders o WHERE o.customer_id = c.customer_id) as total_spent "
            "FROM customers c"
        ),
        "fixed_query": (
            "SELECT c.customer_id, c.name, COALESCE(SUM(o.total_amount), 0) as total_spent "
            "FROM customers c LEFT JOIN orders o ON c.customer_id = o.customer_id "
            "GROUP BY c.customer_id, c.name"
        ),
        "error_message": "Correlated subquery executes once per customer row — O(n) queries instead of one JOIN",
        "expected_output_shape": "customer_id, name, total_spent for all customers",
        "error_type": "performance",
        "anti_patterns": ["SELECT.*SELECT", r"\(SELECT.*FROM.*WHERE.*=.*\)"],
        "required_patterns": ["JOIN", "GROUP BY", "SUM"],
        "explanation_keywords": ["N+1", "correlated subquery", "JOIN", "performance", "O(n)"],
    },
    {
        "description": "Incorrect window function — ROW_NUMBER vs RANK for ties",
        "schema": HR_SCHEMA,
        "dialect": "sqlite",
        "broken_query": (
            "SELECT name, salary, department_id, "
            "ROW_NUMBER() OVER (PARTITION BY department_id ORDER BY salary DESC) as salary_rank "
            "FROM employees"
        ),
        "fixed_query": (
            "SELECT name, salary, department_id, "
            "RANK() OVER (PARTITION BY department_id ORDER BY salary DESC) as salary_rank "
            "FROM employees"
        ),
        "error_message": (
            "ROW_NUMBER assigns unique sequential integers even for ties; "
            "RANK should be used when tied salaries should share the same rank"
        ),
        "expected_output_shape": "name, salary, department_id, salary_rank per department",
        "error_type": "logic",
        "anti_patterns": ["ROW_NUMBER"],
        "required_patterns": ["RANK", "OVER", "PARTITION BY"],
        "explanation_keywords": ["RANK", "ROW_NUMBER", "ties", "window function", "PARTITION BY"],
    },
    {
        "description": "Missing index-appropriate filter causes full table scan with large JOIN",
        "schema": INVENTORY_SCHEMA,
        "dialect": "sqlite",
        "broken_query": (
            "SELECT i.name, SUM(inv.quantity) as total_stock "
            "FROM items i JOIN inventory inv ON i.item_id = inv.item_id "
            "GROUP BY i.item_id, i.name "
            "ORDER BY total_stock"
        ),
        "fixed_query": (
            "SELECT i.name, SUM(inv.quantity) as total_stock "
            "FROM items i JOIN inventory inv ON i.item_id = inv.item_id "
            "WHERE inv.quantity > 0 "
            "GROUP BY i.item_id, i.name "
            "HAVING SUM(inv.quantity) > 10 "
            "ORDER BY total_stock DESC"
        ),
        "error_message": (
            "Query scans all inventory rows including zero-stock items; "
            "missing WHERE and HAVING filters force full JOIN materialization; "
            "ORDER BY without DESC returns least-stocked first which is opposite of intent"
        ),
        "expected_output_shape": "item names with meaningful stock, descending by total",
        "error_type": "performance",
        "anti_patterns": [],
        "required_patterns": ["WHERE", "HAVING", "DESC"],
        "explanation_keywords": ["WHERE", "HAVING", "filter", "DESC", "performance", "full scan"],
    },
    {
        "description": "CTE used incorrectly — recursive CTE missing UNION ALL base case",
        "schema": HR_SCHEMA,
        "dialect": "sqlite",
        "broken_query": (
            "WITH RECURSIVE org_tree AS ("
            "SELECT employee_id, name, manager_id, 0 as level "
            "FROM employees WHERE manager_id IS NOT NULL "
            "UNION ALL "
            "SELECT e.employee_id, e.name, e.manager_id, ot.level + 1 "
            "FROM employees e JOIN org_tree ot ON e.manager_id = ot.employee_id"
            ") SELECT * FROM org_tree"
        ),
        "fixed_query": (
            "WITH RECURSIVE org_tree AS ("
            "SELECT employee_id, name, manager_id, 0 as level "
            "FROM employees WHERE manager_id IS NULL "
            "UNION ALL "
            "SELECT e.employee_id, e.name, e.manager_id, ot.level + 1 "
            "FROM employees e JOIN org_tree ot ON e.manager_id = ot.employee_id"
            ") SELECT * FROM org_tree ORDER BY level, employee_id"
        ),
        "error_message": "Base case uses IS NOT NULL instead of IS NULL — starts from non-root nodes, missing top of tree",
        "expected_output_shape": "Employee hierarchy starting from root (manager_id IS NULL) downward",
        "error_type": "logic",
        "anti_patterns": ["IS NOT NULL.*WHERE manager"],
        "required_patterns": ["IS NULL", "RECURSIVE", "UNION ALL"],
        "explanation_keywords": ["recursive", "CTE", "base case", "IS NULL", "root", "hierarchy"],
    },
]


# ---------------------------------------------------------------------------
# Task Specs
# ---------------------------------------------------------------------------

TASK_SPECS: List[TaskSpec] = [
    TaskSpec(
        id="easy_sql_task",
        display_name="Single Syntax Error Fix",
        description=(
            "Identify and fix a single syntax error in a SQL query. "
            "The error is one of: missing comma, unclosed parenthesis, "
            "misspelled keyword, missing quotes, or missing FROM. "
            "Execute the fixed query and explain the error type."
        ),
        difficulty="easy",
        max_steps=5,
        reward_threshold=0.5,
    ),
    TaskSpec(
        id="medium_sql_task",
        display_name="Logic Error Correction",
        description=(
            "Identify and fix a logic error in a SQL query: wrong JOIN type, "
            "missing WHERE clause, wrong GROUP BY column, or incorrect aggregation. "
            "The query runs without syntax error but returns wrong results."
        ),
        difficulty="medium",
        max_steps=8,
        reward_threshold=0.5,
    ),
    TaskSpec(
        id="hard_sql_task",
        display_name="Performance Anti-Pattern Refactoring",
        description=(
            "Identify and fix combined correctness and performance issues: "
            "N+1 correlated subquery patterns, incorrect window functions, "
            "missing index-appropriate filters, or malformed CTEs. "
            "Explain the performance impact along with the fix."
        ),
        difficulty="hard",
        max_steps=12,
        reward_threshold=0.5,
    ),
]


# ---------------------------------------------------------------------------
# Grader Functions
# ---------------------------------------------------------------------------

def _rows_match(actual: Optional[List], expected: Optional[List]) -> float:
    """
    Compare actual query result rows to expected results.

    Args:
        actual: Query result rows (list of tuples).
        expected: Expected result rows (list of tuples).

    Returns:
        Float in [0.0, 1.0]: 1.0=exact match, 0.4=count match, 0.3=column names match.
    """
    if not expected or actual is None:
        return 0.4 if actual else 0.0

    if len(actual) == len(expected):
        # Check exact value match (convert to comparable sets)
        try:
            actual_set = set(tuple(str(v) for v in row) for row in actual)
            expected_set = set(tuple(str(v) for v in row) for row in expected)
            if actual_set == expected_set:
                return 1.0
        except TypeError:
            pass
        return 0.5  # Same count, different values

    return 0.2


def _check_anti_patterns(query: str, patterns: List[str]) -> float:
    """
    Check if a query avoids forbidden anti-patterns.

    Args:
        query: SQL query string.
        patterns: List of regex patterns that should NOT appear.

    Returns:
        Float in [0.0, 1.0]: 1.0 if no anti-patterns found, reduced per pattern found.
    """
    if not patterns:
        return 1.0
    found = sum(
        1 for p in patterns if re.search(p, query, re.IGNORECASE | re.DOTALL)
    )
    return max(0.0, 1.0 - found / len(patterns))


def _check_required_patterns(query: str, patterns: List[str]) -> float:
    """
    Check if a query uses all required structural patterns.

    Args:
        query: SQL query string.
        patterns: List of string patterns that SHOULD appear.

    Returns:
        Float in [0.0, 1.0]: proportion of required patterns present.
    """
    if not patterns:
        return 1.0
    found = sum(1 for p in patterns if p.upper() in query.upper())
    return found / len(patterns)


def easy_sql_grader(trajectory: dict = None) -> float:
    """
    Grade agent performance on the easy SQL syntax fix task.

    Scoring:
      - format_score (0.10): Explanation provided and non-empty?
      - accuracy_score (0.60): Fixed query executes AND returns non-empty results?
      - completeness_score (0.20): Explanation names the correct error type?
      - efficiency_score (0.10): Step efficiency

    Args:
        trajectory: Dict with 'actions', 'scenario', 'steps_used', 'max_steps'.

    Returns:
        Float reward in [0.0, 1.0].
    """
    trajectory = trajectory or {}

    actions: List[dict] = trajectory.get("actions", [])
    scenario: dict = trajectory.get("scenario", {})
    steps_used: int = trajectory.get("steps_used", 1)
    max_steps: int = trajectory.get("max_steps", 5)

    if not actions:
        return 0.04

    last_action = actions[-1]
    fixed_query: str = last_action.get("fixed_query", "")
    explanation: str = last_action.get("explanation", "")
    identified_error_type: str = last_action.get("identified_error_type", "")

    schema = scenario.get("schema", ECOMMERCE_SCHEMA)
    correct_error_type = scenario.get("error_type", "syntax")
    explanation_keywords = scenario.get("explanation_keywords", [])

    # Format score
    has_query = len(fixed_query.strip()) > 10
    has_explanation = len(explanation.strip()) > 20
    format_score = 0.6 * has_query + 0.4 * has_explanation

    # Accuracy score: execute the fixed query
    conn = _setup_db(schema)
    success, rows, error = _execute_query(conn, fixed_query)
    conn.close()

    if success and rows is not None and len(rows) > 0:
        accuracy_score = 0.9
    elif success and rows is not None:
        accuracy_score = 0.5  # Runs but empty result
    else:
        accuracy_score = 0.0

    # Completeness score: error type + explanation keywords
    type_correct = 1.0 if identified_error_type.lower() == correct_error_type.lower() else 0.2
    from universal_openenv.envs.email_env import _keyword_overlap
    kw_score = _keyword_overlap(explanation, explanation_keywords) if explanation_keywords else 0.3
    completeness_score = 0.5 * type_correct + 0.5 * kw_score

    eff_score = efficiency_score(steps_used, max_steps)

    final = compute_reward(
        format_score, accuracy_score, completeness_score, eff_score, SQL_REWARD_CONFIG
    )
    final_score = float(max(0.0, min(1.0, final)))
    final_score = max(0.01, min(0.99, final_score))
    return final_score


def medium_sql_grader(trajectory: dict = None) -> float:
    """
    Grade agent performance on the medium SQL logic error task.

    Scoring:
      - format_score (0.10): Fixed query and explanation provided?
      - accuracy_score (0.60): Result set matches expected (exact/count/column)?
      - completeness_score (0.20): Explanation quality and error type?
      - efficiency_score (0.10): Step efficiency

    Args:
        trajectory: Dict with 'actions', 'scenario', 'steps_used', 'max_steps'.

    Returns:
        Float reward in [0.0, 1.0].
    """
    trajectory = trajectory or {}

    actions: List[dict] = trajectory.get("actions", [])
    scenario: dict = trajectory.get("scenario", {})
    steps_used: int = trajectory.get("steps_used", 1)
    max_steps: int = trajectory.get("max_steps", 8)

    if not actions:
        return 0.03

    last_action = actions[-1]
    fixed_query: str = last_action.get("fixed_query", "")
    explanation: str = last_action.get("explanation", "")
    identified_error_type: str = last_action.get("identified_error_type", "")

    schema = scenario.get("schema", ECOMMERCE_SCHEMA)
    expected_results = scenario.get("expected_results", None)
    correct_error_type = scenario.get("error_type", "logic")
    explanation_keywords = scenario.get("explanation_keywords", [])

    # Format score
    has_query = len(fixed_query.strip()) > 10
    has_explanation = len(explanation.strip()) > 30
    format_score = 0.6 * has_query + 0.4 * has_explanation

    # Accuracy: execute and compare
    conn = _setup_db(schema)
    success, rows, error = _execute_query(conn, fixed_query)
    conn.close()

    if not success:
        accuracy_score = 0.0
    elif expected_results is not None:
        accuracy_score = _rows_match(rows, expected_results)
    elif rows is not None and len(rows) > 0:
        accuracy_score = 0.5  # Runs and returns something, no expected to compare
    else:
        accuracy_score = 0.2

    # Completeness: error type + explanation
    type_correct = 1.0 if identified_error_type.lower() == correct_error_type.lower() else 0.2
    from universal_openenv.envs.email_env import _keyword_overlap
    kw_score = _keyword_overlap(explanation, explanation_keywords) if explanation_keywords else 0.3
    completeness_score = 0.4 * type_correct + 0.6 * kw_score

    eff_score = efficiency_score(steps_used, max_steps)

    final = compute_reward(
        format_score, accuracy_score, completeness_score, eff_score, SQL_REWARD_CONFIG
    )
    final_score = float(max(0.0, min(1.0, final)))
    final_score = max(0.01, min(0.99, final_score))
    return final_score


def hard_sql_grader(trajectory: dict = None) -> float:
    """
    Grade agent performance on the hard SQL performance/logic task.

    Scoring:
      - format_score (0.10): Query and explanation with performance analysis?
      - accuracy_score (0.60): Result correctness (0.3) + avoids anti-patterns (0.3)?
      - completeness_score (0.20): Uses required patterns + explains performance issue?
      - efficiency_score (0.10): Step efficiency

    Args:
        trajectory: Dict with 'actions', 'scenario', 'steps_used', 'max_steps'.

    Returns:
        Float reward in [0.0, 1.0].
    """
    trajectory = trajectory or {}

    actions: List[dict] = trajectory.get("actions", [])
    scenario: dict = trajectory.get("scenario", {})
    steps_used: int = trajectory.get("steps_used", 1)
    max_steps: int = trajectory.get("max_steps", 12)

    if not actions:
        return 0.02

    last_action = actions[-1]
    fixed_query: str = last_action.get("fixed_query", "")
    explanation: str = last_action.get("explanation", "")
    identified_error_type: str = last_action.get("identified_error_type", "")

    schema = scenario.get("schema", ECOMMERCE_SCHEMA)
    anti_patterns = scenario.get("anti_patterns", [])
    required_patterns = scenario.get("required_patterns", [])
    explanation_keywords = scenario.get("explanation_keywords", [])

    # Format score
    has_query = len(fixed_query.strip()) > 20
    has_explanation = len(explanation.strip()) > 50
    format_score = 0.5 * has_query + 0.5 * has_explanation

    # Accuracy: execute + structural analysis
    conn = _setup_db(schema)
    success, rows, _error = _execute_query(conn, fixed_query)
    conn.close()

    execution_score = 0.5 if (success and rows is not None and len(rows) > 0) else 0.1
    anti_pattern_score = _check_anti_patterns(fixed_query, anti_patterns)
    required_pattern_score = _check_required_patterns(fixed_query, required_patterns)

    accuracy_score = (
        0.40 * execution_score
        + 0.30 * anti_pattern_score
        + 0.30 * required_pattern_score
    )

    # Completeness: explanation quality
    from universal_openenv.envs.email_env import _keyword_overlap
    kw_score = _keyword_overlap(explanation, explanation_keywords) if explanation_keywords else 0.2
    type_correct = 1.0 if identified_error_type.lower() in ("performance", "logic") else 0.3
    completeness_score = 0.6 * kw_score + 0.4 * type_correct

    eff_score = efficiency_score(steps_used, max_steps)

    final = compute_reward(
        format_score, accuracy_score, completeness_score, eff_score, SQL_REWARD_CONFIG
    )
    final_score = float(max(0.0, min(1.0, final)))
    final_score = max(0.01, min(0.99, final_score))
    return final_score


# ---------------------------------------------------------------------------
# SQLEnv Class
# ---------------------------------------------------------------------------

class SQLEnv(BaseEnv):
    """
    SQL Debugging Environment.

    Presents the agent with broken SQL queries of escalating complexity.
    The agent identifies the bug type, submits a fixed query, and provides
    an explanation. Graders execute fixes against in-memory SQLite.

    Tasks:
        easy_sql_task: Single syntax error (max 5 steps)
        medium_sql_task: Logic error — wrong JOIN/GROUP BY/aggregate (max 8 steps)
        hard_sql_task: Performance anti-pattern + combined issues (max 12 steps)
    """

    ENV_NAME = "sql"
    ENV_DISPLAY_NAME = "SQL Debugging Environment"
    ENV_DESCRIPTION = (
        "Agent identifies and fixes bugs in SQL queries of escalating complexity. "
        "Tests SQL knowledge, debugging skills, and ability to explain errors. "
        "Graders use in-memory SQLite execution to verify correctness."
    )

    def __init__(self) -> None:
        """Initialise SQL environment with empty episode state."""
        self._episode_id: Optional[str] = None
        self._task_name: Optional[str] = None
        self._step_number: int = 0
        self._current_scenario: Optional[dict] = None
        self._current_observation: Optional[dict] = None
        self._cumulative_reward: float = 0.0
        self._done: bool = False
        self._actions: List[dict] = []
        self._max_steps: int = 5

    @property
    def tasks(self) -> List[TaskSpec]:
        """Return all task specs for this environment."""
        return TASK_SPECS

    def _get_max_steps(self, task_name: str) -> int:
        """Return max_steps for the given task."""
        return {
            "easy_sql_task": 5,
            "medium_sql_task": 8,
            "hard_sql_task": 12,
        }.get(task_name, 5)

    def _select_scenario(self, task_name: str) -> dict:
        """Select a random scenario for the given task."""
        if task_name == "easy_sql_task":
            return random.choice(EASY_SQL_SCENARIOS)
        elif task_name == "medium_sql_task":
            return random.choice(MEDIUM_SQL_SCENARIOS)
        elif task_name == "hard_sql_task":
            return random.choice(HARD_SQL_SCENARIOS)
        else:
            raise ValueError(f"Unknown task for SQLEnv: '{task_name}'")

    def _build_observation(self, scenario: dict) -> dict:
        """Build the observation dict from a scenario template."""
        schema = scenario["schema"]
        schema_summary = {
            table_name: {
                "columns": [
                    {"name": col, "type": dtype}
                    for col, dtype in table_def["columns"]
                ]
            }
            for table_name, table_def in schema["tables"].items()
        }
        sample_data = {
            table_name: rows[:3]
            for table_name, rows in schema.get("sample_data", {}).items()
        }
        return {
            "broken_query": scenario["broken_query"],
            "schema": schema_summary,
            "error_message": scenario["error_message"],
            "sample_data": sample_data,
            "expected_output_shape": scenario["expected_output_shape"],
            "dialect": scenario["dialect"],
        }

    async def reset(self, task_name: str) -> ObservationResult:
        """
        Begin a new SQL debugging episode.

        Args:
            task_name: One of 'easy_sql_task', 'medium_sql_task', 'hard_sql_task'.

        Returns:
            ObservationResult with the broken query as the initial observation.

        Raises:
            ValueError: If task_name is not valid for this environment.
        """
        valid_tasks = {t.id for t in self.tasks}
        if task_name not in valid_tasks:
            raise ValueError(
                f"Invalid task '{task_name}' for SQLEnv. Valid: {valid_tasks}"
            )

        self._episode_id = str(uuid.uuid4())
        self._task_name = task_name
        self._step_number = 0
        self._cumulative_reward = 0.0
        self._done = False
        self._actions = []
        self._max_steps = self._get_max_steps(task_name)
        self._current_scenario = self._select_scenario(task_name)
        self._current_observation = self._build_observation(self._current_scenario)

        return ObservationResult(
            observation=self._current_observation,
            task_name=task_name,
            step_number=0,
            episode_id=self._episode_id,
        )

    async def step(self, action: Action) -> StepResult:
        """
        Process the agent's SQL debugging action.

        Extracts fixed_query, explanation, and identified_error_type from payload.
        Runs the grader and returns structured step result.

        Args:
            action: Agent action with sql debugging payload.

        Returns:
            StepResult with reward, updated observation, done flag, and grader info.
        """
        if self._episode_id is None:
            return StepResult(
                observation={},
                reward=0.01,
                done=True,
                error="No active episode. Call /reset first.",
            )

        if self._done:
            return StepResult(
                observation=self._current_observation or {},
                reward=0.01,
                done=True,
                error="Episode already complete.",
            )

        self._step_number += 1

        payload = action.payload
        sql_action = {
            "fixed_query": str(payload.get("fixed_query", "")),
            "explanation": str(payload.get("explanation", "")),
            "identified_error_type": str(payload.get("identified_error_type", "")),
        }
        self._actions.append(sql_action)

        trajectory = {
            "actions": self._actions,
            "scenario": self._current_scenario,
            "steps_used": self._step_number,
            "max_steps": self._max_steps,
        }

        task = self._task_name
        if task == "easy_sql_task":
            reward = easy_sql_grader(trajectory)
        elif task == "medium_sql_task":
            reward = medium_sql_grader(trajectory)
        elif task == "hard_sql_task":
            reward = hard_sql_grader(trajectory)
        else:
            reward = 0.01

        self._cumulative_reward += reward
        self._done = self._step_number >= self._max_steps or reward >= 0.7

        info = {
            "task": task,
            "step": self._step_number,
            "max_steps": self._max_steps,
            "action_received": sql_action,
            "cumulative_reward": round(self._cumulative_reward, 4),
        }

        return StepResult(
            observation=self._current_observation or {},
            reward=round(reward, 4),
            done=self._done,
            info=info,
            error=None,
        )

    async def state(self) -> StateSnapshot:
        """Return current episode state snapshot."""
        if self._episode_id is None:
            raise RuntimeError("No active episode. Call /reset first.")
        return StateSnapshot(
            env_name=self.ENV_NAME,
            task_name=self._task_name or "",
            step_number=self._step_number,
            episode_id=self._episode_id,
            current_observation=self._current_observation or {},
            cumulative_reward=round(self._cumulative_reward, 4),
            done=self._done,
        )
