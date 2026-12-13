
-- Audit logs, forecast history, and human-in-the-loop approval state for CEO AI Agent

BEGIN;

CREATE TABLE IF NOT EXISTS public.agent_runs (
    run_id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    requested_by        TEXT NOT NULL,
    workflow_type       TEXT NOT NULL CHECK (
                            workflow_type IN (
                                'morning_brief',
                                'analytics_query',
                                'forecast',
                                'strategy_synthesis',
                                'email_draft'
                            )
                        ),
    status              TEXT NOT NULL DEFAULT 'running' CHECK (
                            status IN (
                                'running',
                                'awaiting_approval',
                                'completed',
                                'failed',
                                'rejected'
                            )
                        ),
    prompt_summary      TEXT,
    orchestrator_model  TEXT,
    policy_version      TEXT NOT NULL DEFAULT 'v1',
    metadata_json       JSONB NOT NULL DEFAULT '{}'::jsonb,
    error_message       TEXT,
    started_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at        TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_agent_runs_started_at
    ON public.agent_runs (started_at DESC);

CREATE INDEX IF NOT EXISTS idx_agent_runs_status
    ON public.agent_runs (status, started_at DESC);

CREATE INDEX IF NOT EXISTS idx_agent_runs_workflow
    ON public.agent_runs (workflow_type, started_at DESC);


CREATE TABLE IF NOT EXISTS public.sql_audit_logs (
    sql_log_id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id                  UUID REFERENCES public.agent_runs (run_id) ON DELETE SET NULL,
    sql_hash                CHAR(64) NOT NULL,
    executed_sql            TEXT NOT NULL,
    referenced_relations    TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    enforced_limit          INTEGER NOT NULL CHECK (enforced_limit > 0),
    row_count               INTEGER CHECK (row_count >= 0),
    truncated               BOOLEAN NOT NULL DEFAULT FALSE,
    duration_ms             INTEGER CHECK (duration_ms >= 0),
    validation_passed       BOOLEAN NOT NULL,
    rejection_reason        TEXT,
    executed_at             TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_sql_audit_logs_run_id
    ON public.sql_audit_logs (run_id);

CREATE INDEX IF NOT EXISTS idx_sql_audit_logs_sql_hash
    ON public.sql_audit_logs (sql_hash, executed_at DESC);

CREATE INDEX IF NOT EXISTS idx_sql_audit_logs_executed_at
    ON public.sql_audit_logs (executed_at DESC);


CREATE TABLE IF NOT EXISTS public.forecast_runs (
    forecast_run_id     UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id              UUID REFERENCES public.agent_runs (run_id) ON DELETE SET NULL,
    unique_id           TEXT NOT NULL,
    selected_model      TEXT NOT NULL,
    freq                TEXT NOT NULL CHECK (freq IN ('D', 'W', 'MS')),
    horizon             INTEGER NOT NULL CHECK (horizon > 0),
    source_sql_hash     CHAR(64),
    backtests_json      JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_forecast_runs_series
    ON public.forecast_runs (unique_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_forecast_runs_run_id
    ON public.forecast_runs (run_id);


CREATE TABLE IF NOT EXISTS public.forecast_points (
    forecast_point_id   BIGSERIAL PRIMARY KEY,
    forecast_run_id     UUID NOT NULL REFERENCES public.forecast_runs (forecast_run_id) ON DELETE CASCADE,
    step_index          INTEGER NOT NULL CHECK (step_index >= 1),
    ds                  TIMESTAMPTZ NOT NULL,
    p10                 NUMERIC(18, 4),
    p50                 NUMERIC(18, 4) NOT NULL,
    p90                 NUMERIC(18, 4),
    UNIQUE (forecast_run_id, step_index)
);

CREATE INDEX IF NOT EXISTS idx_forecast_points_run_ds
    ON public.forecast_points (forecast_run_id, ds);


CREATE TABLE IF NOT EXISTS public.hitl_approvals (
    approval_id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id              UUID REFERENCES public.agent_runs (run_id) ON DELETE SET NULL,
    action_type         TEXT NOT NULL CHECK (
                            action_type IN (
                                'create_gmail_draft',
                                'approve_strategy_action',
                                'run_adhoc_export',
                                'other_guarded_action'
                            )
                        ),
    status              TEXT NOT NULL DEFAULT 'pending' CHECK (
                            status IN (
                                'pending',
                                'approved',
                                'rejected',
                                'executed',
                                'execution_failed',
                                'expired'
                            )
                        ),
    proposed_by         TEXT NOT NULL DEFAULT 'ceo_orchestrator',
    action_payload      JSONB NOT NULL,
    rationale           TEXT,
    decided_by          TEXT,
    decision_notes      TEXT,
    decided_at          TIMESTAMPTZ,
    executed_at         TIMESTAMPTZ,
    execution_result    JSONB,
    expires_at          TIMESTAMPTZ,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_hitl_approvals_pending
    ON public.hitl_approvals (status, created_at ASC)
    WHERE status = 'pending';

CREATE INDEX IF NOT EXISTS idx_hitl_approvals_run_id
    ON public.hitl_approvals (run_id);

COMMIT;
