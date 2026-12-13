# SQLGlot AST SELECT-only enforcement

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, SqlglotError
from sqlglot.optimizer.scope import traverse_scope


class SQLValidationError(ValueError):
    """Raised when a SQL query violates read-only or policy rules."""


DEFAULT_ALLOWED_VIEWS: frozenset[str] = frozenset({
    "public.vw_daily_revenue",
    "public.vw_ar_aging",
    "public.vw_inventory_turns",
    "public.vw_branch_kpis",
    "public.vw_cash_runway",
})

BLOCKED_EXPRESSIONS: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Alter,
    exp.Create,
    exp.TruncateTable,
    exp.Merge,
    exp.Grant,
    exp.Revoke,
    exp.Command,
    exp.Copy,
    exp.Set,
    exp.Use,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Lock,
)

# sqlglot parses functions it does not model (pg_sleep, current_setting, query_to_xml, dblink,
# pg_read_file, lo_import, nextval, ...) as exp.Anonymous. Those are denied unless listed here.
ALLOWED_UNTYPED_FUNCTIONS: frozenset[str] = frozenset({
    "age",
    "timezone",
    "make_interval",
    "justify_hours",
    "justify_interval",
    "date_part",
    "to_char",
    "percent_rank",
    "cume_dist",
    "nth_value",
    "last_value",
    "regr_intercept",
    "regr_r2",
    "covar_pop",
    "covar_samp",
    "var_pop",
    "var_samp",
    "stddev_pop",
    "bool_or",
    "every",
    "json_build_object",
    "jsonb_build_object",
})

# Functions sqlglot does model, but that reveal server details and have no analytics use.
BLOCKED_TYPED_FUNCTIONS: tuple[type[exp.Expression], ...] = (
    exp.CurrentVersion,
    exp.CurrentUser,
    exp.SessionUser,
)

_PARAM_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")


@dataclass(frozen=True)
class ValidationPolicy:
    dialect: str = "postgres"
    allowed_relations: frozenset[str] = DEFAULT_ALLOWED_VIEWS
    default_schema: str = "public"
    max_limit: int = 5000
    allow_ctes: bool = True
    allow_subqueries: bool = True


@dataclass(frozen=True)
class ValidatedQuery:
    sql: str
    sql_hash: str
    referenced_relations: tuple[str, ...]
    # Maximum rows returned to the caller
    enforced_limit: int
    # True when the policy cap (not the caller's own LIMIT) bounds the result. The rewritten SQL
    # then fetches enforced_limit + 1 rows so the runner can tell whether rows were cut off.
    capped_by_policy: bool
    param_names: tuple[str, ...] = ()


def _normalize_relation_name(table: exp.Table, default_schema: str) -> str:
    schema = (table.db or default_schema).strip().strip('"').lower()
    name = (table.name or "").strip().strip('"').lower()
    if not name:
        raise SQLValidationError("Encountered an unnamed table or view reference.")
    return f"{schema}.{name}"


def _check_functions(root: exp.Expression) -> None:
    for func in root.find_all(exp.Func):
        if isinstance(func, exp.Anonymous):
            name = (func.name or "").strip().strip('"').lower()
            if name not in ALLOWED_UNTYPED_FUNCTIONS:
                raise SQLValidationError(f"Function '{name}' is not on the approved function list.")
        elif isinstance(func, BLOCKED_TYPED_FUNCTIONS):
            raise SQLValidationError(f"Function '{func.sql_name().lower()}' is blocked by security policy.")


def _cte_reference_ids(root: exp.Expression) -> set[int]:
    """Return ids of Table nodes that resolve to a CTE visible in their own scope.

    sqlglot's scope analysis applies SQL visibility rules, so a CTE defined inside a subquery
    does not hide a real table of the same name referenced outside that subquery.
    """
    try:
        scopes = traverse_scope(root)
    except SqlglotError as exc:
        raise SQLValidationError(f"Could not analyse query scopes: {exc}") from exc

    ids: set[int] = set()
    for scope in scopes:
        for table in scope.tables:
            if table.db or table.catalog:
                continue
            if table.name in scope.cte_sources:
                ids.add(id(table))
    return ids


def _rewrite_placeholders(root: exp.Expression) -> tuple[exp.Expression, tuple[str, ...]]:
    """Prepare the AST for SQLAlchemy text(): named binds become ':name', positional binds are
    rejected, and colons inside string literals / quoted identifiers are escaped as '\\:' so
    text() does not mistake e.g. '10:30' for a bind parameter (text() removes the backslash)."""
    if root.find(exp.Parameter) is not None:
        raise SQLValidationError("Positional parameters ($1) are not supported; use :name binds.")

    names: list[str] = []

    def _swap(node: exp.Expression) -> exp.Expression:
        if isinstance(node, exp.Literal) and node.is_string and ":" in node.this:
            return exp.Literal.string(node.this.replace(":", "\\:"))
        if isinstance(node, exp.Identifier) and ":" in node.this:
            return exp.Identifier(this=node.this.replace(":", "\\:"), quoted=node.quoted)
        if isinstance(node, exp.Placeholder):
            name = node.name or ""
            if not _PARAM_NAME_RE.match(name):
                raise SQLValidationError("Only named bind parameters like :start_date are supported.")
            if name not in names:
                names.append(name)
            return exp.Var(this=f":{name}")
        return node

    return root.transform(_swap), tuple(names)


def validate_and_rewrite_sql(
    raw_sql: str,
    policy: ValidationPolicy | None = None,
) -> ValidatedQuery:
    """Parse SQL into an AST, enforce read-only + allowlist policy, and cap LIMIT."""
    cfg = policy or ValidationPolicy()
    if not isinstance(raw_sql, str) or not raw_sql.strip():
        raise SQLValidationError("SQL query must be a non-empty string.")

    try:
        statements = sqlglot.parse(raw_sql.strip(), read=cfg.dialect)
    except ParseError as exc:
        raise SQLValidationError(f"SQL syntax parse error: {exc}") from exc

    # A ';' inside a string literal is fine; a second statement is not. Only the SQL regenerated
    # from this single AST is ever sent to the database.
    non_empty = [s for s in statements if s is not None]
    if len(non_empty) != 1:
        raise SQLValidationError("Exactly one SELECT statement is allowed.")

    root = non_empty[0]

    # Reject any DML/DDL/utility statement anywhere in AST
    for blocked_type in BLOCKED_EXPRESSIONS:
        if root.find(blocked_type) is not None:
            raise SQLValidationError(f"Disallowed SQL construct: {blocked_type.__name__}.")

    # Root must be SELECT or UNION/INTERSECT/EXCEPT over SELECTs
    if not isinstance(root, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise SQLValidationError(f"Only SELECT queries are permitted; got {type(root).__name__}.")

    if not cfg.allow_ctes and root.find(exp.CTE) is not None:
        raise SQLValidationError("Common Table Expressions (WITH) are disabled by policy.")

    if not cfg.allow_subqueries and root.find(exp.Subquery) is not None:
        raise SQLValidationError("Subqueries are disabled by policy.")

    # Reject SELECT INTO / locking reads
    for select_node in root.find_all(exp.Select):
        if select_node.args.get("into") is not None:
            raise SQLValidationError("SELECT INTO is not permitted.")
        if select_node.args.get("locks"):
            raise SQLValidationError("Locking clauses (FOR UPDATE / FOR SHARE) are not permitted.")

    _check_functions(root)

    # Validate all referenced tables/views against allowlist
    allowed_set = {rel.strip().lower() for rel in cfg.allowed_relations}
    cte_refs = _cte_reference_ids(root)
    referenced: list[str] = []

    for table in root.find_all(exp.Table):
        if id(table) in cte_refs:
            continue
        fq_name = _normalize_relation_name(table, cfg.default_schema)
        if fq_name not in allowed_set:
            raise SQLValidationError(f"Access to relation '{fq_name}' is not permitted.")
        if fq_name not in referenced:
            referenced.append(fq_name)

    if not referenced:
        raise SQLValidationError("Query must reference at least one approved view or table.")

    # Respect a smaller caller LIMIT; otherwise cap at the policy limit and fetch one extra row
    # so truncation can be detected.
    requested: int | None = None
    existing_limit = root.args.get("limit")
    if isinstance(existing_limit, exp.Limit) and isinstance(existing_limit.expression, exp.Literal):
        try:
            requested = int(existing_limit.expression.this)
        except ValueError as exc:
            raise SQLValidationError("Invalid LIMIT literal.") from exc
        if requested <= 0:
            raise SQLValidationError("LIMIT must be positive.")

    if requested is not None and requested <= cfg.max_limit:
        enforced_limit = requested
        capped = False
        sql_limit = requested
    else:
        enforced_limit = cfg.max_limit
        capped = True
        sql_limit = cfg.max_limit + 1

    root, param_names = _rewrite_placeholders(root)
    root = root.limit(sql_limit)
    # comments=False: sqlglot re-emits comments as /* ... */ and a crafted comment could
    # otherwise smuggle text past the validated AST.
    final_sql = root.sql(dialect=cfg.dialect, pretty=False, comments=False)
    sql_hash = hashlib.sha256(final_sql.encode("utf-8")).hexdigest()

    return ValidatedQuery(
        sql=final_sql,
        sql_hash=sql_hash,
        referenced_relations=tuple(referenced),
        enforced_limit=enforced_limit,
        capped_by_policy=capped,
        param_names=param_names,
    )


def allowed_views_from_env(raw_csv: str | None) -> frozenset[str]:
    if not raw_csv:
        return DEFAULT_ALLOWED_VIEWS
    items = {item.strip().lower() for item in raw_csv.split(",") if item.strip()}
    return frozenset(items) if items else DEFAULT_ALLOWED_VIEWS
