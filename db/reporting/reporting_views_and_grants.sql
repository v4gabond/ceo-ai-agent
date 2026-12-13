-- Read-only analytical views and least-privilege grants for analytics-worker
--
-- Run this on the REPORTING database (not the app database), as an owner of the source tables,
-- with psql so the password stays out of this file:
--
--   psql "<reporting-db-admin-dsn>" -v ON_ERROR_STOP=1 -v ro_password='<strong password>' \
--        -f db/reporting/reporting_views_and_grants.sql
--
-- Put the same password in REPORTING_DB_DSN in .env. The analytics worker checks these grants
-- before its first query and refuses to run if the login can read anything else or write at all.

BEGIN;

-- 1. Daily Revenue & Order Volume View
CREATE OR REPLACE VIEW public.vw_daily_revenue AS
SELECT
    CAST(so.order_date AS DATE)                          AS metric_date,
    COALESCE(SUM(so.net_amount), 0)::NUMERIC(18, 2)       AS revenue_amount,
    COUNT(DISTINCT so.order_id)::BIGINT                   AS order_count,
    CASE
        WHEN COUNT(DISTINCT so.order_id) > 0
            THEN (COALESCE(SUM(so.net_amount), 0) / COUNT(DISTINCT so.order_id))::NUMERIC(18, 2)
        ELSE 0::NUMERIC(18, 2)
    END                                                   AS avg_order_value
FROM public.sales_orders so
WHERE so.status NOT IN ('cancelled', 'void')
GROUP BY CAST(so.order_date AS DATE);


-- 2. Accounts Receivable (AR) Aging Summary View
CREATE OR REPLACE VIEW public.vw_ar_aging AS
SELECT
    CASE
        WHEN inv.due_date >= CURRENT_DATE                THEN '00_current'
        WHEN CURRENT_DATE - inv.due_date BETWEEN 1 AND 30  THEN '01_1_to_30_days'
        WHEN CURRENT_DATE - inv.due_date BETWEEN 31 AND 60 THEN '02_31_to_60_days'
        WHEN CURRENT_DATE - inv.due_date BETWEEN 61 AND 90 THEN '03_61_to_90_days'
        ELSE '04_over_90_days'
    END                                                   AS aging_bucket,
    COUNT(inv.invoice_id)::BIGINT                         AS invoice_count,
    COALESCE(SUM(inv.balance_due), 0)::NUMERIC(18, 2)     AS outstanding_amount
FROM public.invoices inv
WHERE inv.status IN ('open', 'partially_paid', 'overdue')
  AND inv.balance_due > 0
GROUP BY 1;


-- 3. Branch KPIs View (Gross Margin & Fulfillment SLA)
CREATE OR REPLACE VIEW public.vw_branch_kpis AS
SELECT
    b.branch_code,
    b.branch_name,
    COALESCE(SUM(op.revenue_amount), 0)::NUMERIC(18, 2)   AS period_revenue,
    COALESCE(SUM(op.gross_profit_amount), 0)::NUMERIC(18, 2) AS period_gross_profit,
    CASE
        WHEN COALESCE(SUM(op.revenue_amount), 0) > 0
            THEN ((COALESCE(SUM(op.gross_profit_amount), 0) / SUM(op.revenue_amount)) * 100.0)::NUMERIC(8, 2)
        ELSE 0::NUMERIC(8, 2)
    END                                                   AS gross_margin_pct,
    CASE
        WHEN COALESCE(SUM(op.orders_total), 0) > 0
            THEN ((COALESCE(SUM(op.orders_on_time), 0)::NUMERIC / SUM(op.orders_total)) * 100.0)::NUMERIC(8, 2)
        ELSE 0::NUMERIC(8, 2)
    END                                                   AS fulfillment_sla_pct
FROM public.branches b
LEFT JOIN public.branch_daily_ops op
    ON op.branch_id = b.branch_id
   AND op.metric_date >= (CURRENT_DATE - INTERVAL '30 days')
WHERE b.is_active = TRUE
GROUP BY b.branch_code, b.branch_name;


-- 4. Least-Privilege Role Setup for Read-Only Analytics Worker
SELECT format(
    'CREATE ROLE ro_ceo_agent LOGIN PASSWORD %L NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS',
    :'ro_password'
)
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'ro_ceo_agent')
\gexec

-- Re-running the script rotates the password to the one passed in
SELECT format('ALTER ROLE ro_ceo_agent PASSWORD %L', :'ro_password')
\gexec

-- Lock down database & schema access to explicit grants only.
-- NOTE: the PUBLIC revokes also apply to every other login that relied on PUBLIC rights in this
-- database. Grant those logins what they need explicitly before running this on a shared warehouse.
SELECT format('REVOKE ALL ON DATABASE %I FROM PUBLIC', current_database())
\gexec
REVOKE ALL ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC;

SELECT format('GRANT CONNECT ON DATABASE %I TO ro_ceo_agent', current_database())
\gexec
GRANT USAGE ON SCHEMA public TO ro_ceo_agent;

-- Revoke any broad table privileges, then grant SELECT strictly on approved views
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM ro_ceo_agent;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM ro_ceo_agent;
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA public FROM ro_ceo_agent;

GRANT SELECT ON public.vw_daily_revenue TO ro_ceo_agent;
GRANT SELECT ON public.vw_ar_aging TO ro_ceo_agent;
GRANT SELECT ON public.vw_branch_kpis TO ro_ceo_agent;

-- Enforce statement timeout and read-only session defaults at the role level
ALTER ROLE ro_ceo_agent SET default_transaction_read_only = on;
ALTER ROLE ro_ceo_agent SET statement_timeout = '15s';
ALTER ROLE ro_ceo_agent SET lock_timeout = '3s';

COMMIT;
