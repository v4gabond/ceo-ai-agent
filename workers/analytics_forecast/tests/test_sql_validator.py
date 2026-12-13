from __future__ import annotations

import pytest
from sqlalchemy import text
from sqlalchemy.dialects.postgresql import psycopg

from app.analytics import _check_params
from app.sql_validator import SQLValidationError, ValidationPolicy, validate_and_rewrite_sql

# =====================================================================
# 1. SQLGlot Read-Only AST Validation Tests
# =====================================================================

POLICY = ValidationPolicy(
    dialect="postgres",
    allowed_relations=frozenset({"public.vw_daily_revenue"}),
    max_limit=100,
)


def test_sql_validator_allows_and_clamps_select_on_approved_view():
    policy = ValidationPolicy(
        dialect="postgres",
        allowed_relations=frozenset({"public.vw_daily_revenue"}),
        max_limit=250,
    )
    res = validate_and_rewrite_sql(
        "SELECT metric_date, revenue_amount FROM public.vw_daily_revenue ORDER BY metric_date DESC LIMIT 10000;",
        policy=policy,
    )
    assert res.enforced_limit == 250
    assert res.capped_by_policy is True
    # One extra row is fetched so truncation can be detected
    assert "LIMIT 251" in res.sql.upper()
    assert res.referenced_relations == ("public.vw_daily_revenue",)
    assert len(res.sql_hash) == 64


def test_smaller_caller_limit_is_kept():
    res = validate_and_rewrite_sql("SELECT * FROM public.vw_daily_revenue LIMIT 7", policy=POLICY)
    assert res.enforced_limit == 7
    assert res.capped_by_policy is False
    assert res.sql.upper().endswith("LIMIT 7")


@pytest.mark.parametrize(
    "malicious_sql",
    [
        "DROP TABLE public.vw_daily_revenue",
        "UPDATE public.vw_daily_revenue SET revenue_amount = 0",
        "DELETE FROM public.vw_daily_revenue WHERE order_count = 0",
        "SELECT * FROM public.vw_daily_revenue; SELECT * FROM public.vw_daily_revenue",
        "SELECT * INTO temp_copy FROM public.vw_daily_revenue",
        "SELECT pg_sleep(5) FROM public.vw_daily_revenue",
        "SELECT * FROM public.secret_payroll_table",
        # Bypasses found in review: unknown functions used to pass the old blocklist
        "SELECT current_setting('data_directory') FROM public.vw_daily_revenue",
        "SELECT query_to_xml('select * from payroll', true, true, '') FROM public.vw_daily_revenue",
        "SELECT set_config('statement_timeout', '0', false) FROM public.vw_daily_revenue",
        "SELECT dblink('host=x', 'select 1') FROM public.vw_daily_revenue",
        "SELECT pg_read_file('/etc/passwd') FROM public.vw_daily_revenue",
        "SELECT version() FROM public.vw_daily_revenue",
        "SELECT * FROM query_to_xml('select 1', true, true, '')",
        # CTE scope bypass: the CTE inside the subquery must not hide the real table outside it
        "SELECT * FROM (WITH payroll AS (SELECT 1 AS a) SELECT * FROM payroll) s, payroll",
        "WITH a AS (SELECT * FROM payroll), payroll AS (SELECT 1) SELECT * FROM a",
        # System catalogs
        "SELECT * FROM pg_catalog.pg_authid",
        "SELECT * FROM pg_user",
        "SELECT * FROM public.vw_daily_revenue FOR UPDATE",
        # Positional parameters
        "SELECT * FROM public.vw_daily_revenue WHERE metric_date > $1",
    ],
)
def test_sql_validator_rejects_disallowed_queries(malicious_sql: str):
    with pytest.raises(SQLValidationError):
        validate_and_rewrite_sql(malicious_sql, policy=POLICY)


def test_ctes_over_approved_views_are_allowed():
    res = validate_and_rewrite_sql(
        "WITH recent AS (SELECT * FROM public.vw_daily_revenue WHERE metric_date > CURRENT_DATE - 7) "
        "SELECT date_trunc('week', metric_date) AS wk, sum(revenue_amount) FROM recent GROUP BY 1",
        policy=POLICY,
    )
    assert res.referenced_relations == ("public.vw_daily_revenue",)


def test_semicolon_inside_string_literal_is_allowed():
    res = validate_and_rewrite_sql(
        "SELECT * FROM public.vw_daily_revenue WHERE 'a;b' <> 'c';",
        policy=POLICY,
    )
    assert "'a;b'" in res.sql


def test_comments_are_dropped_from_executed_sql():
    res = validate_and_rewrite_sql(
        "SELECT * FROM public.vw_daily_revenue -- note */ ; DROP TABLE x",
        policy=POLICY,
    )
    assert "DROP" not in res.sql.upper()
    assert "/*" not in res.sql


def test_named_params_bind_through_sqlalchemy():
    res = validate_and_rewrite_sql(
        "SELECT * FROM public.vw_daily_revenue WHERE metric_date >= :start AND note <> '10:30' AND x LIKE 'a%'",
        policy=POLICY,
    )
    assert res.param_names == ("start",)
    compiled = text(res.sql).compile(dialect=psycopg.dialect())
    assert list(compiled.params) == ["start"]
    assert "'10:30'" in compiled.string
    assert "%(start)s" in compiled.string


def test_param_checks():
    res = validate_and_rewrite_sql(
        "SELECT * FROM public.vw_daily_revenue WHERE metric_date >= :start", policy=POLICY
    )
    assert _check_params(res, {"start": "2025-01-01"}) == {"start": "2025-01-01"}
    with pytest.raises(SQLValidationError):
        _check_params(res, {})
    with pytest.raises(SQLValidationError):
        _check_params(res, {"start": "2025-01-01", "extra": 1})
