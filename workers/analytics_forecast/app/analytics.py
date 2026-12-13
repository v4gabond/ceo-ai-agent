# Read-only SQLAlchemy + pandas

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, asdict
import json
import threading
import time
from typing import Any, Iterator

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.pool import NullPool

from .sql_validator import (
    SQLValidationError,
    ValidatedQuery,
    ValidationPolicy,
    allowed_views_from_env,
    validate_and_rewrite_sql,
)


class ReportingGrantsError(RuntimeError):
    """Raised when the reporting DB login has more privileges than the read-only policy allows."""


# Relations outside the system schemas that the login can read, or write.
_PRIVILEGE_CHECK_SQL = """
SELECT
    r.rolsuper,
    r.rolbypassrls,
    ARRAY(
        SELECT lower(n.nspname || '.' || c.relname)
        FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE c.relkind IN ('r', 'v', 'm', 'p', 'f')
          AND n.nspname NOT IN ('pg_catalog', 'information_schema')
          AND n.nspname NOT LIKE 'pg_toast%'
          AND has_table_privilege(c.oid, 'SELECT')
    ) AS readable,
    ARRAY(
        SELECT lower(n.nspname || '.' || c.relname)
        FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE c.relkind IN ('r', 'v', 'm', 'p', 'f')
          AND n.nspname NOT IN ('pg_catalog', 'information_schema')
          AND (
              has_table_privilege(c.oid, 'INSERT')
              OR has_table_privilege(c.oid, 'UPDATE')
              OR has_table_privilege(c.oid, 'DELETE')
              OR has_table_privilege(c.oid, 'TRUNCATE')
          )
    ) AS writable
FROM pg_roles r
WHERE r.rolname = current_user
"""


@dataclass(frozen=True)
class AnalyticsConfig:
    reporting_db_dsn: str
    statement_timeout_ms: int = 15_000
    max_rows: int = 5000
    dialect: str = "postgres"
    allowed_relations: frozenset[str] = allowed_views_from_env(None)
    # Refuse to run queries until the DB login is proven to be least-privilege
    verify_grants: bool = True


@dataclass
class QueryExecutionResult:
    sql_hash: str
    executed_sql: str
    referenced_relations: list[str]
    enforced_limit: int
    row_count: int
    truncated: bool
    duration_ms: int
    columns: list[str]
    rows: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_params(validated: ValidatedQuery, params: dict[str, Any] | None) -> dict[str, Any]:
    supplied = dict(params or {})
    missing = [n for n in validated.param_names if n not in supplied]
    if missing:
        raise SQLValidationError(f"Missing values for SQL parameters: {', '.join(missing)}.")
    unused = sorted(set(supplied) - set(validated.param_names))
    if unused:
        raise SQLValidationError(f"Parameters not used by the query: {', '.join(unused)}.")
    return supplied


class ReadOnlyAnalyticsRunner:
    """Executes SQLGlot-validated SELECT queries inside a read-only DB transaction."""

    def __init__(self, config: AnalyticsConfig, engine: Engine | None = None) -> None:
        self.config = config
        self.policy = ValidationPolicy(
            dialect=config.dialect,
            allowed_relations=config.allowed_relations,
            max_limit=config.max_rows,
        )
        self._owns_engine = engine is None
        self.engine: Engine = engine or create_engine(
            config.reporting_db_dsn,
            poolclass=NullPool,
            future=True,
        )
        self._grants_verified = not config.verify_grants
        self._grants_lock = threading.Lock()

    def close(self) -> None:
        if self._owns_engine:
            self.engine.dispose()

    def verify_grants(self) -> None:
        """Confirm the DB login is not a superuser, cannot write, and can only read approved views.

        The SQL validator is the first line of defence; these grants are the second. Queries are
        refused until this check passes once.
        """
        if self._grants_verified:
            return
        with self._grants_lock:
            if self._grants_verified:
                return
            with self.engine.connect() as conn:
                row = conn.execute(text(_PRIVILEGE_CHECK_SQL)).mappings().first()
            if row is None:
                raise ReportingGrantsError("Could not read the reporting DB login's role.")
            if row["rolsuper"] or row["rolbypassrls"]:
                raise ReportingGrantsError(
                    "Reporting DB login is a superuser or bypasses row security; use the read-only role."
                )
            writable = sorted(row["writable"] or [])
            if writable:
                raise ReportingGrantsError(
                    "Reporting DB login can write to: " + ", ".join(writable[:10])
                )
            allowed = {r.lower() for r in self.config.allowed_relations}
            extra = sorted(set(row["readable"] or []) - allowed)
            if extra:
                raise ReportingGrantsError(
                    "Reporting DB login can read relations outside ALLOWED_ANALYTICS_VIEWS: "
                    + ", ".join(extra[:10])
                    + ". Apply db/reporting/reporting_views_and_grants.sql."
                )
            self._grants_verified = True

    @contextmanager
    def _read_only_connection(self) -> Iterator[Connection]:
        self.verify_grants()
        with self.engine.connect() as conn:
            # Start an explicit read-only transaction with a per-statement timeout
            with conn.begin():
                conn.execute(text("SET TRANSACTION READ ONLY"))
                timeout_ms = max(100, int(self.config.statement_timeout_ms))
                conn.execute(text(f"SET LOCAL statement_timeout = {timeout_ms}"))
                yield conn

    def run_query(
        self,
        raw_sql: str,
        params: dict[str, Any] | None = None,
    ) -> QueryExecutionResult:
        validated: ValidatedQuery = validate_and_rewrite_sql(raw_sql, self.policy)
        bind_params = _check_params(validated, params)
        started = time.perf_counter()

        with self._read_only_connection() as conn:
            result = conn.execute(text(validated.sql), bind_params)
            columns = list(result.keys())
            raw_rows = result.fetchmany(validated.enforced_limit + 1)

        truncated = len(raw_rows) > validated.enforced_limit
        if truncated:
            raw_rows = raw_rows[: validated.enforced_limit]

        # Normalize types into JSON-safe records
        df = pd.DataFrame([dict(zip(columns, r)) for r in raw_rows], columns=columns)
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                df[col] = df[col].dt.strftime("%Y-%m-%dT%H:%M:%S")
        records = json.loads(df.to_json(orient="records", date_format="iso")) if not df.empty else []

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return QueryExecutionResult(
            sql_hash=validated.sql_hash,
            executed_sql=validated.sql,
            referenced_relations=list(validated.referenced_relations),
            enforced_limit=validated.enforced_limit,
            row_count=len(records),
            truncated=truncated,
            duration_ms=elapsed_ms,
            columns=columns,
            rows=records,
        )

    def run_query_to_dataframe(
        self,
        raw_sql: str,
        params: dict[str, Any] | None = None,
    ) -> tuple[pd.DataFrame, ValidatedQuery, bool]:
        """Return (DataFrame, validated query, truncated) for downstream forecasting."""
        validated = validate_and_rewrite_sql(raw_sql, self.policy)
        bind_params = _check_params(validated, params)

        with self._read_only_connection() as conn:
            df = pd.read_sql_query(text(validated.sql), conn, params=bind_params)

        truncated = len(df) > validated.enforced_limit
        if truncated:
            df = df.iloc[: validated.enforced_limit].copy()
        return df, validated, truncated
