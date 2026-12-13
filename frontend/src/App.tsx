import React, { useCallback, useEffect, useState } from "react";

interface BriefPayload {
  headline: string;
  executive_summary: string[];
  schedule_highlights: string[];
  kpi_highlights: string[];
  priority_threads_summary: string[];
  risks_and_watchouts: string[];
}

interface MorningBriefResponse {
  run_id: string;
  brief: {
    generated_at_utc: string;
    target_date: string;
    timezone: string;
    brief: BriefPayload;
    errors: string[];
  };
  queued_approvals: PendingApproval[];
}

interface ForecastPoint {
  ds: string;
  p10: number;
  p50: number;
  p90: number;
}

interface BacktestSummary {
  model_name: string;
  windows_evaluated: number;
  mae: number;
  rmse: number;
  mape: number | null;
  empirical_p10_p90_coverage: number | null;
}

interface SeriesForecast {
  unique_id: string;
  selected_model: string;
  horizon: number;
  freq: string;
  backtests: BacktestSummary[];
  forecast: ForecastPoint[];
}

interface PendingApproval {
  approval_id: string;
  run_id: string | null;
  action_type: string;
  status: string;
  proposed_by: string;
  action_payload: {
    to?: string[];
    cc?: string[];
    subject?: string;
    body_text?: string;
    thread_id?: string;
  };
  rationale: string | null;
  created_at: string | null;
}

interface MeResponse {
  authenticated_actor: string;
}

interface DecisionResponse {
  approval: { status: string };
  execution_succeeded: boolean | null;
  resumed_result: { status?: string; errors?: string[] };
}

// Identity comes only from the SSO session (oauth2-proxy via Caddy); the UI never sends one.
function redirectToSignIn() {
  const back = window.location.pathname + window.location.search;
  window.location.assign(`/oauth2/sign_in?rd=${encodeURIComponent(back)}`);
}

async function apiFetch(input: string, init?: RequestInit): Promise<Response> {
  const res = await fetch(input, { credentials: "same-origin", ...init });
  if (res.status === 401) {
    redirectToSignIn();
    throw new Error("Your session has expired. Redirecting to sign-in...");
  }
  return res;
}

export default function App() {
  const [ceoEmail, setCeoEmail] = useState<string>("");
  const [identityLoading, setIdentityLoading] = useState<boolean>(true);
  const [identityError, setIdentityError] = useState<string | null>(null);

  const [activeTab, setActiveTab] = useState<"brief" | "forecast" | "approvals">("brief");

  // Morning Brief state
  const [briefData, setBriefData] = useState<MorningBriefResponse | null>(null);
  const [briefLoading, setBriefLoading] = useState<boolean>(false);

  // Forecast state
  const [forecastSql, setForecastSql] = useState<string>(
    "SELECT 'daily_revenue' AS unique_id, metric_date AS ds, revenue_amount AS y FROM public.vw_daily_revenue ORDER BY metric_date ASC LIMIT 365"
  );
  const [horizon, setHorizon] = useState<number>(14);
  const [seriesForecasts, setSeriesForecasts] = useState<SeriesForecast[]>([]);
  const [forecastLoading, setForecastLoading] = useState<boolean>(false);

  // HITL Approvals state
  const [approvals, setApprovals] = useState<PendingApproval[]>([]);
  const [decisionNotes, setDecisionNotes] = useState<Record<string, string>>({});
  const [approvalsLoading, setApprovalsLoading] = useState<boolean>(false);

  const [bannerError, setBannerError] = useState<string | null>(null);
  const [bannerInfo, setBannerInfo] = useState<string | null>(null);

  // Resolve verified identity from /api/me on initial load
  useEffect(() => {
    let cancelled = false;

    async function loadIdentity() {
      setIdentityLoading(true);
      setIdentityError(null);
      try {
        const res = await apiFetch("/api/me");
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(
            res.status === 403
              ? err.detail || "This account is not authorized to use the CEO console."
              : err.detail || `Identity verification failed (${res.status})`
          );
        }
        const data: MeResponse = await res.json();
        if (!cancelled) {
          setCeoEmail(data.authenticated_actor);
        }
      } catch (err: unknown) {
        if (!cancelled) {
          setCeoEmail("");
          setIdentityError(
            err instanceof Error ? err.message : "Could not verify executive identity."
          );
        }
      } finally {
        if (!cancelled) {
          setIdentityLoading(false);
        }
      }
    }

    void loadIdentity();
    return () => {
      cancelled = true;
    };
  }, []);

  const loadPendingApprovals = useCallback(async () => {
    if (!ceoEmail.trim()) return;
    setApprovalsLoading(true);
    try {
      const res = await apiFetch("/api/approvals/pending");
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Failed loading approvals (${res.status})`);
      }
      const data = await res.json();
      setApprovals(data.approvals || []);
    } catch (err: unknown) {
      setBannerError(err instanceof Error ? err.message : "Failed to load pending approvals.");
    } finally {
      setApprovalsLoading(false);
    }
  }, [ceoEmail]);

  useEffect(() => {
    if (!identityLoading && ceoEmail.trim()) {
      void loadPendingApprovals();
    }
  }, [identityLoading, ceoEmail, loadPendingApprovals]);

  const handleGenerateBrief = async () => {
    setBannerError(null);
    setBannerInfo(null);
    setBriefLoading(true);
    try {
      const res = await apiFetch("/api/briefs/morning", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          tz_name: "Asia/Dubai",
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Morning brief failed (${res.status})`);
      }
      const data: MorningBriefResponse = await res.json();
      setBriefData(data);
      if (data.queued_approvals?.length) {
        await loadPendingApprovals();
      }
    } catch (err: unknown) {
      setBannerError(err instanceof Error ? err.message : "Failed generating morning brief.");
    } finally {
      setBriefLoading(false);
    }
  };

  const handleRunForecast = async () => {
    setBannerError(null);
    setBannerInfo(null);
    setForecastLoading(true);
    try {
      const res = await apiFetch("/api/workflows/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          workflow_type: "forecast",
          prompt: `Run ${horizon}-step backtested forecast`,
          forecast_request: {
            sql: forecastSql,
            horizon,
            freq: "D",
            n_windows: 4,
            step_size: 7,
            model_choice: "auto",
          },
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Forecast workflow failed (${res.status})`);
      }
      const data = await res.json();
      if (data?.status === "failed") {
        const errs: string[] = data?.result?.errors || [];
        throw new Error(errs.join("; ") || "Forecast workflow failed.");
      }
      const fcList: SeriesForecast[] = data?.result?.forecast_result?.series_forecasts || [];
      setSeriesForecasts(fcList);
      if (!fcList.length) {
        setBannerInfo("Forecast completed with zero series returned.");
      }
    } catch (err: unknown) {
      setBannerError(err instanceof Error ? err.message : "Failed running forecast.");
    } finally {
      setForecastLoading(false);
    }
  };

  const handleApprovalDecision = async (approvalId: string, decision: "approved" | "rejected") => {
    setBannerError(null);
    setBannerInfo(null);
    try {
      const res = await apiFetch(`/api/approvals/${encodeURIComponent(approvalId)}/decide`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          decision,
          decision_notes: decisionNotes[approvalId] || null,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Decision failed (${res.status})`);
      }
      const data: DecisionResponse = await res.json();
      await loadPendingApprovals();
      if (decision === "rejected") {
        setBannerInfo("Rejected: Draft action cancelled.");
      } else if (data.execution_succeeded) {
        setBannerInfo("Approved: Gmail draft created (draft-only; never auto-sent).");
      } else {
        const errs = data.resumed_result?.errors || [];
        setBannerError(
          `Approved, but the Gmail draft was not created${errs.length ? `: ${errs.join("; ")}` : "."}`
        );
      }
    } catch (err: unknown) {
      setBannerError(err instanceof Error ? err.message : "Failed recording approval decision.");
    }
  };

  const fmtNum = (val: number) =>
    Number.isFinite(val) ? val.toLocaleString(undefined, { maximumFractionDigits: 2 }) : "—";

  return (
    <div style={styles.page}>
      <header style={styles.header}>
        <div>
          <h1 style={styles.title}>Executive Operations Console</h1>
          <p style={styles.subtitle}>
            Read-only analytics, backtested forecasts, and draft-only human-in-the-loop approvals
          </p>
        </div>

        <div style={styles.identityBox}>
          <div style={styles.identityLabelRow}>
            <label style={styles.label}>Executive Identity</label>
            {!identityLoading && ceoEmail && (
              <span style={styles.verifiedPill}>Signed in via SSO</span>
            )}
          </div>

          <div style={styles.identityReadonly} title="Verified by the single sign-on proxy">
            {identityLoading ? "Verifying session..." : ceoEmail || "Not authorized"}
          </div>
        </div>
      </header>

      <nav style={styles.nav}>
        <button
          style={activeTab === "brief" ? styles.tabActive : styles.tab}
          onClick={() => setActiveTab("brief")}
        >
          Morning Brief
        </button>
        <button
          style={activeTab === "forecast" ? styles.tabActive : styles.tab}
          onClick={() => setActiveTab("forecast")}
        >
          Forecasts (p10 / p50 / p90)
        </button>
        <button
          style={activeTab === "approvals" ? styles.tabActive : styles.tab}
          onClick={() => setActiveTab("approvals")}
        >
          Draft Approvals ({approvals.length})
        </button>
      </nav>

      {identityError && <div style={styles.errorBanner}>{identityError}</div>}
      {bannerError && <div style={styles.errorBanner}>{bannerError}</div>}
      {bannerInfo && <div style={styles.infoBanner}>{bannerInfo}</div>}

      {activeTab === "brief" && (
        <section style={styles.card}>
          <div style={styles.cardHeader}>
            <h2 style={styles.sectionTitle}>Daily Morning Brief</h2>
            <button
              style={styles.primaryBtn}
              onClick={handleGenerateBrief}
              disabled={briefLoading || identityLoading || !ceoEmail}
            >
              {briefLoading ? "Building Brief..." : "Generate Morning Brief"}
            </button>
          </div>

          {!briefData ? (
            <p style={styles.muted}>
              Click &ldquo;Generate Morning Brief&rdquo; to combine today&rsquo;s calendar,
              read-only KPIs, and priority inbox threads.
            </p>
          ) : (
            <div>
              <h3 style={styles.headline}>{briefData.brief.brief.headline}</h3>
              <p style={styles.meta}>
                Date: {briefData.brief.target_date} ({briefData.brief.timezone}) &middot; Run ID:{" "}
                <code>{briefData.run_id}</code>
              </p>

              {briefData.brief.errors.length > 0 && (
                <div style={styles.warnBox}>
                  <strong>Some parts of this brief are incomplete:</strong>
                  <ul style={styles.list}>
                    {briefData.brief.errors.map((e, i) => (
                      <li key={i}>{e}</li>
                    ))}
                  </ul>
                </div>
              )}

              <div style={styles.gridTwo}>
                <div style={styles.subCard}>
                  <h4 style={styles.subTitle}>Executive Summary</h4>
                  <ul style={styles.list}>
                    {briefData.brief.brief.executive_summary.map((item, i) => (
                      <li key={i}>{item}</li>
                    ))}
                  </ul>
                </div>

                <div style={styles.subCard}>
                  <h4 style={styles.subTitle}>Today&rsquo;s Schedule</h4>
                  <ul style={styles.list}>
                    {briefData.brief.brief.schedule_highlights.map((item, i) => (
                      <li key={i}>{item}</li>
                    ))}
                  </ul>
                </div>

                <div style={styles.subCard}>
                  <h4 style={styles.subTitle}>Read-Only KPI Highlights</h4>
                  <ul style={styles.list}>
                    {briefData.brief.brief.kpi_highlights.map((item, i) => (
                      <li key={i}>{item}</li>
                    ))}
                  </ul>
                </div>

                <div style={styles.subCard}>
                  <h4 style={styles.subTitle}>Priority Threads &amp; Watchouts</h4>
                  <ul style={styles.list}>
                    {briefData.brief.brief.priority_threads_summary.map((item, i) => (
                      <li key={`t-${i}`}>{item}</li>
                    ))}
                    {briefData.brief.brief.risks_and_watchouts.map((item, i) => (
                      <li key={`r-${i}`}>
                        <strong>Watchout:</strong> {item}
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            </div>
          )}
        </section>
      )}

      {activeTab === "forecast" && (
        <section style={styles.card}>
          <div style={styles.cardHeader}>
            <h2 style={styles.sectionTitle}>Backtested Time-Series Forecast</h2>
            <div style={styles.inlineControls}>
              <label style={styles.label}>Horizon (days)</label>
              <input
                type="number"
                min={1}
                max={90}
                value={horizon}
                onChange={(e) => setHorizon(Number(e.target.value) || 14)}
                style={{ ...styles.input, width: 80 }}
              />
              <button
                style={styles.primaryBtn}
                onClick={handleRunForecast}
                disabled={forecastLoading || identityLoading || !ceoEmail}
              >
                {forecastLoading ? "Running Backtest..." : "Run Forecast"}
              </button>
            </div>
          </div>

          <label style={styles.label}>Read-Only Source SQL (unique_id, ds, y)</label>
          <textarea
            rows={3}
            value={forecastSql}
            onChange={(e) => setForecastSql(e.target.value)}
            style={styles.textarea}
          />

          {seriesForecasts.map((sf) => (
            <div key={sf.unique_id} style={{ marginTop: 20 }}>
              <div style={styles.cardHeader}>
                <h3 style={styles.headline}>
                  Series: {sf.unique_id} &mdash; Selected Model:{" "}
                  <code>{sf.selected_model}</code>
                </h3>
                <span style={styles.meta}>
                  Horizon: {sf.horizon} ({sf.freq})
                </span>
              </div>

              {sf.backtests.length > 0 && (
                <table style={styles.table}>
                  <thead>
                    <tr>
                      <th style={styles.th}>Model</th>
                      <th style={styles.th}>Windows</th>
                      <th style={styles.th}>MAE</th>
                      <th style={styles.th}>RMSE</th>
                      <th style={styles.th}>MAPE (%)</th>
                      <th style={styles.th}>p10–p90 Coverage (%)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sf.backtests.map((bt) => (
                      <tr key={bt.model_name}>
                        <td style={styles.td}>
                          <code>{bt.model_name}</code>
                        </td>
                        <td style={styles.td}>{bt.windows_evaluated}</td>
                        <td style={styles.td}>{fmtNum(bt.mae)}</td>
                        <td style={styles.td}>{fmtNum(bt.rmse)}</td>
                        <td style={styles.td}>{bt.mape !== null ? fmtNum(bt.mape) : "—"}</td>
                        <td style={styles.td}>
                          {bt.empirical_p10_p90_coverage !== null
                            ? `${fmtNum(bt.empirical_p10_p90_coverage)}%`
                            : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}

              <table style={{ ...styles.table, marginTop: 14 }}>
                <thead>
                  <tr>
                    <th style={styles.th}>Date (ds)</th>
                    <th style={styles.th}>Downside (p10)</th>
                    <th style={styles.th}>Base Forecast (p50)</th>
                    <th style={styles.th}>Upside (p90)</th>
                  </tr>
                </thead>
                <tbody>
                  {sf.forecast.map((pt) => (
                    <tr key={pt.ds}>
                      <td style={styles.td}>{pt.ds.slice(0, 10)}</td>
                      <td style={styles.td}>{fmtNum(pt.p10)}</td>
                      <td style={{ ...styles.td, fontWeight: 600 }}>{fmtNum(pt.p50)}</td>
                      <td style={styles.td}>{fmtNum(pt.p90)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ))}
        </section>
      )}

      {activeTab === "approvals" && (
        <section style={styles.card}>
          <div style={styles.cardHeader}>
            <h2 style={styles.sectionTitle}>Pending Human-in-the-Loop Approvals</h2>
            <button
              style={styles.secondaryBtn}
              onClick={() => void loadPendingApprovals()}
              disabled={approvalsLoading || identityLoading || !ceoEmail}
            >
              {approvalsLoading ? "Refreshing..." : "Refresh Queue"}
            </button>
          </div>

          {approvals.length === 0 ? (
            <p style={styles.muted}>No pending draft or strategy approvals in queue.</p>
          ) : (
            <div style={styles.stack}>
              {approvals.map((item) => (
                <div key={item.approval_id} style={styles.subCard}>
                  <div style={styles.cardHeader}>
                    <div>
                      <span style={styles.badge}>{item.action_type}</span>
                      <strong style={{ marginLeft: 10 }}>
                        {item.action_payload?.subject || "Proposed Action"}
                      </strong>
                    </div>
                    <span style={styles.meta}>ID: {item.approval_id.slice(0, 8)}</span>
                  </div>

                  {item.rationale && <p style={styles.meta}>{item.rationale}</p>}

                  {item.action_payload?.to && (
                    <p style={styles.meta}>
                      <strong>To:</strong> {item.action_payload.to.join(", ")}
                    </p>
                  )}

                  {item.action_payload?.body_text && (
                    <pre style={styles.previewBox}>{item.action_payload.body_text}</pre>
                  )}

                  <div style={styles.decisionRow}>
                    <input
                      type="text"
                      placeholder="Optional approval or rejection note..."
                      value={decisionNotes[item.approval_id] || ""}
                      onChange={(e) =>
                        setDecisionNotes((prev) => ({
                          ...prev,
                          [item.approval_id]: e.target.value,
                        }))
                      }
                      style={{ ...styles.input, flex: 1 }}
                    />
                    <button
                      style={styles.approveBtn}
                      onClick={() => void handleApprovalDecision(item.approval_id, "approved")}
                    >
                      Approve &amp; Create Draft
                    </button>
                    <button
                      style={styles.rejectBtn}
                      onClick={() => void handleApprovalDecision(item.approval_id, "rejected")}
                    >
                      Reject
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      )}
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  page: {
    fontFamily: "Helvetica, Arial, sans-serif",
    maxWidth: 1120,
    margin: "0 auto",
    padding: "24px 20px 48px",
    color: "#1e293b",
    backgroundColor: "#f8fafc",
    minHeight: "100vh",
  },
  header: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "flex-end",
    flexWrap: "wrap",
    gap: 16,
    paddingBottom: 16,
    borderBottom: "1px solid #cbd5e1",
  },
  title: { margin: 0, fontSize: 24, fontWeight: 700, color: "#0f172a" },
  subtitle: { margin: "4px 0 0", fontSize: 13, color: "#475569" },
  identityBox: { display: "flex", flexDirection: "column", gap: 6, minWidth: 280 },
  identityLabelRow: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    gap: 8,
  },
  verifiedPill: {
    padding: "2px 8px",
    borderRadius: 999,
    backgroundColor: "#dcfce7",
    color: "#166534",
    fontSize: 11,
    fontWeight: 700,
  },
  warnBox: {
    padding: "10px 14px",
    borderRadius: 6,
    backgroundColor: "#fffbeb",
    border: "1px solid #fde68a",
    color: "#92400e",
    fontSize: 13,
    margin: "10px 0",
  },
  identityReadonly: {
    padding: "8px 10px",
    borderRadius: 6,
    border: "1px solid #cbd5e1",
    fontSize: 13,
    fontWeight: 600,
    backgroundColor: "#f1f5f9",
    color: "#0f172a",
  },
  label: { fontSize: 12, fontWeight: 600, color: "#334155" },
  input: {
    padding: "8px 10px",
    borderRadius: 6,
    border: "1px solid #cbd5e1",
    fontSize: 13,
    backgroundColor: "#ffffff",
    color: "#0f172a",
  },
  textarea: {
    width: "100%",
    boxSizing: "border-box",
    padding: "10px",
    borderRadius: 6,
    border: "1px solid #cbd5e1",
    fontFamily: "monospace",
    fontSize: 12,
    marginTop: 6,
    backgroundColor: "#ffffff",
  },
  nav: { display: "flex", gap: 8, marginTop: 18, marginBottom: 18 },
  tab: {
    padding: "8px 14px",
    borderRadius: 6,
    border: "1px solid #cbd5e1",
    backgroundColor: "#ffffff",
    color: "#334155",
    fontSize: 13,
    fontWeight: 600,
    cursor: "pointer",
  },
  tabActive: {
    padding: "8px 14px",
    borderRadius: 6,
    border: "1px solid #0f172a",
    backgroundColor: "#0f172a",
    color: "#ffffff",
    fontSize: 13,
    fontWeight: 600,
    cursor: "pointer",
  },
  card: {
    backgroundColor: "#ffffff",
    border: "1px solid #e2e8f0",
    borderRadius: 8,
    padding: 20,
  },
  cardHeader: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    flexWrap: "wrap",
    gap: 12,
    marginBottom: 12,
  },
  sectionTitle: { margin: 0, fontSize: 18, fontWeight: 700, color: "#0f172a" },
  headline: { margin: "0 0 6px", fontSize: 16, fontWeight: 700, color: "#0f172a" },
  meta: { margin: "4px 0", fontSize: 12, color: "#475569" },
  muted: { fontSize: 13, color: "#64748b" },
  gridTwo: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))",
    gap: 14,
    marginTop: 14,
  },
  subCard: {
    border: "1px solid #e2e8f0",
    borderRadius: 6,
    padding: 14,
    backgroundColor: "#f8fafc",
  },
  subTitle: { margin: "0 0 8px", fontSize: 14, fontWeight: 700, color: "#1e293b" },
  list: { margin: 0, paddingLeft: 18, fontSize: 13, lineHeight: 1.5 },
  inlineControls: { display: "flex", alignItems: "center", gap: 8 },
  table: { width: "100%", borderCollapse: "collapse", fontSize: 13 },
  th: {
    textAlign: "left",
    padding: "8px 10px",
    borderBottom: "2px solid #cbd5e1",
    backgroundColor: "#f1f5f9",
    color: "#0f172a",
  },
  td: { padding: "8px 10px", borderBottom: "1px solid #e2e8f0" },
  stack: { display: "flex", flexDirection: "column", gap: 12 },
  badge: {
    display: "inline-block",
    padding: "2px 8px",
    borderRadius: 4,
    backgroundColor: "#e2e8f0",
    color: "#0f172a",
    fontSize: 11,
    fontWeight: 700,
    textTransform: "uppercase",
  },
  previewBox: {
    backgroundColor: "#ffffff",
    border: "1px solid #cbd5e1",
    borderRadius: 6,
    padding: 10,
    fontSize: 12,
    whiteSpace: "pre-wrap",
    margin: "8px 0",
  },
  decisionRow: { display: "flex", gap: 8, marginTop: 10, flexWrap: "wrap" },
  primaryBtn: {
    padding: "8px 14px",
    borderRadius: 6,
    border: "none",
    backgroundColor: "#0f172a",
    color: "#ffffff",
    fontSize: 13,
    fontWeight: 600,
    cursor: "pointer",
  },
  secondaryBtn: {
    padding: "8px 14px",
    borderRadius: 6,
    border: "1px solid #cbd5e1",
    backgroundColor: "#ffffff",
    color: "#0f172a",
    fontSize: 13,
    fontWeight: 600,
    cursor: "pointer",
  },
  approveBtn: {
    padding: "8px 14px",
    borderRadius: 6,
    border: "none",
    backgroundColor: "#15803d",
    color: "#ffffff",
    fontSize: 13,
    fontWeight: 600,
    cursor: "pointer",
  },
  rejectBtn: {
    padding: "8px 14px",
    borderRadius: 6,
    border: "none",
    backgroundColor: "#b91c1c",
    color: "#ffffff",
    fontSize: 13,
    fontWeight: 600,
    cursor: "pointer",
  },
  errorBanner: {
    padding: "10px 14px",
    borderRadius: 6,
    backgroundColor: "#fef2f2",
    border: "1px solid #fecaca",
    color: "#991b1b",
    fontSize: 13,
    marginBottom: 14,
  },
  infoBanner: {
    padding: "10px 14px",
    borderRadius: 6,
    backgroundColor: "#f0fdf4",
    border: "1px solid #bbf7d0",
    color: "#166534",
    fontSize: 13,
    marginBottom: 14,
  },
};
