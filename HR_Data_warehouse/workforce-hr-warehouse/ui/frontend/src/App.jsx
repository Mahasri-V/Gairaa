import "./App.css";
import { lazy, Suspense, useEffect, useState } from "react";
import {
  Activity,
  Building2,
  CalendarCheck,
  CheckCircle2,
  ChevronRight,
  CircleHelp,
  Database,
  GitBranch,
  LayoutDashboard,
  Menu,
  RefreshCw,
  ShieldCheck,
  UploadCloud,
  Users,
  Wallet,
  X,
} from "lucide-react";
import FileUpload from "./pages/FileUpload";

const API_BASE_URL = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");
const AnalyticsCharts = lazy(() => import("./pages/AnalyticsCharts"));

const navigation = [
  { name: "Upload data", icon: UploadCloud },
  { name: "Dashboard", icon: LayoutDashboard },
];

async function getJson(url, options) {
  const response = await fetch(url, options);
  const result = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(result.detail || `Request failed (${response.status}).`);
  return result;
}

function formatNumber(value, maximumFractionDigits = 0) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return new Intl.NumberFormat(undefined, { maximumFractionDigits }).format(Number(value));
}

function formatDate(value) {
  if (!value) return "—";
  const date = new Date(`${value}T00:00:00`);
  return Number.isNaN(date.getTime()) ? value : new Intl.DateTimeFormat(undefined, { dateStyle: "medium" }).format(date);
}

function MetricCard({ title, value, detail, icon: Icon, accent }) {
  return (
    <article className={`metric-card ${accent || ""}`}>
      <div className="metric-label-row">
        <span>{title}</span>
        <span className="metric-icon"><Icon size={18} strokeWidth={1.8} /></span>
      </div>
      <strong className="metric-value">{value}</strong>
      <span className="metric-detail">{detail}</span>
    </article>
  );
}

function SectionTitle({ eyebrow, title, detail, action }) {
  return (
    <div className="section-title">
      <div>
        {eyebrow && <span className="section-eyebrow">{eyebrow}</span>}
        <h2>{title}</h2>
        {detail && <p>{detail}</p>}
      </div>
      {action}
    </div>
  );
}

function EmptyState({ title, detail }) {
  return (
    <div className="empty-state">
      <span><Database size={20} /></span>
      <strong>{title}</strong>
      <p>{detail}</p>
    </div>
  );
}

function ChartPanel({ title, detail, type, data, emptyText }) {
  return (
    <section className="content-card chart-panel">
      <SectionTitle title={title} detail={detail} />
      {data?.length ? (
        <div className="dashboard-chart">
          <Suspense fallback={<div className="chart-loading">Loading chart…</div>}>
            <AnalyticsCharts type={type} data={data} />
          </Suspense>
        </div>
      ) : <EmptyState title="No processed data yet" detail={emptyText} />}
    </section>
  );
}

function Dashboard({ refreshKey, completedRun, previewUpload, onUpload }) {
  const [analytics, setAnalytics] = useState(null);
  const [analyticsError, setAnalyticsError] = useState("");
  const [loading, setLoading] = useState(true);
  const [refreshCount, setRefreshCount] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    getJson(`${API_BASE_URL}/api/analytics`, { signal: controller.signal }).then((result) => {
      if (controller.signal.aborted) return;
      setAnalytics(result);
      setAnalyticsError("");
    }).catch((error) => {
      if (controller.signal.aborted) return;
      setAnalytics(null);
      setAnalyticsError(error?.message || "Warehouse results are unavailable.");
    }).finally(() => {
      if (!controller.signal.aborted) setLoading(false);
    });

    return () => controller.abort();
  }, [refreshKey, refreshCount]);

  const previewMode = Boolean(previewUpload && !completedRun);
  const shownAnalytics = previewMode ? previewUpload.analytics : analytics;
  const metrics = shownAnalytics?.metrics;
  const quality = shownAnalytics?.data_quality;
  const scd = shownAnalytics?.scd;
  const warehouseTables = shownAnalytics?.warehouse_tables || [];

  return (
    <div className="dashboard-page">
      <section className="dashboard-heading">
        <div>
          <div className="eyebrow"><span className="eyebrow-dot" /> {previewMode ? "WORKFORCE HR DATA" : "WORKFORCE WAREHOUSE"}</div>
          <h1>Your HR data, in focus.</h1>
          <p>{previewMode ? "Explore employee, compensation and attendance results." : "Explore the latest employee, compensation and attendance results from your warehouse."}</p>
        </div>
        <div className="heading-actions">
          <button
            className="button button-secondary"
            type="button"
            onClick={() => { setLoading(true); setRefreshCount((count) => count + 1); }}
            disabled={loading}
          >
            <RefreshCw size={16} className={loading ? "spin" : ""} /> Refresh results
          </button>
          <button className="button button-primary" type="button" onClick={onUpload}>
            <UploadCloud size={16} /> Upload CSV
          </button>
        </div>
      </section>

      {completedRun && (
        <div className="run-success-banner" role="status">
          <span className="success-mark"><CheckCircle2 size={19} /></span>
          <div>
            <strong>Pipeline completed successfully</strong>
            <p>{completedRun.filename} · {completedRun.run_id}</p>
          </div>
          <span className="live-badge">WAREHOUSE RESULTS</span>
        </div>
      )}

      {analyticsError && !shownAnalytics ? (
        <div className="dashboard-error" role="alert">
          <div className="error-symbol"><CircleHelp size={20} /></div>
          <div><strong>Couldn’t load warehouse results</strong><p>{analyticsError}</p></div>
          <button className="button button-secondary" type="button" onClick={() => setRefreshCount((count) => count + 1)}>Try again</button>
        </div>
      ) : (
        <>
          {!previewMode && <div className="snapshot-line">
            <span className={`connection-indicator ${shownAnalytics && !previewMode ? "connected" : ""}`} />
            <span>{loading ? "Loading warehouse results" : shownAnalytics ? `Latest employee snapshot · ${formatDate(metrics?.snapshot_date)}` : "Waiting for warehouse data"}</span>
            {shownAnalytics && <span className="live-badge">LIVE DATA</span>}
          </div>}

          <section className="metrics-grid" aria-label="HR summary metrics">
            <MetricCard title="Employees" value={formatNumber(metrics?.employees)} detail={previewMode ? "Employee records" : "Latest employee snapshot"} icon={Users} accent="accent-blue" />
            <MetricCard title="Departments" value={formatNumber(metrics?.departments)} detail={previewMode ? "Employee groups" : "In the latest snapshot"} icon={Building2} accent="accent-teal" />
            <MetricCard title="Average monthly income" value={formatNumber(metrics?.average_monthly_income)} detail={previewMode ? "Across employees" : "Across snapshot employees"} icon={Wallet} accent="accent-violet" />
            <MetricCard title="Attrition rate" value={metrics?.attrition_rate == null ? "—" : `${formatNumber(metrics.attrition_rate, 1)}%`} detail={metrics ? `${formatNumber(metrics.attrition_count)} employees marked for attrition` : "Not present in this file"} icon={Activity} accent="accent-amber" />
            <MetricCard title="Attendance rate" value={metrics?.attendance_rate == null ? "—" : `${formatNumber(metrics.attendance_rate, 1)}%`} detail={metrics?.attendance_records ? `${formatNumber(metrics.attendance_records)} records in this file` : "No attendance data in this file"} icon={CalendarCheck} accent="accent-green" />
          </section>

          {!shownAnalytics && !loading ? (
            <section className="content-card first-data-card">
              <EmptyState title="Your results will appear here" detail="Upload an HR CSV to preview its results and start the warehouse pipeline." />
              <button className="button button-primary" type="button" onClick={onUpload}><UploadCloud size={16} /> Upload your first CSV</button>
            </section>
          ) : shownAnalytics && (
            <>
              <section className="charts-grid charts-grid-primary">
                <ChartPanel title={previewMode ? "Employee count" : "Headcount over time"} detail={previewMode ? "Employee snapshot" : "Observed employee snapshots from the warehouse"} type="workforce" data={shownAnalytics.workforce_trend} emptyText="No employee snapshot history is available." />
                <ChartPanel title="Department distribution" detail={previewMode ? "Employees grouped by department in this CSV" : "Employees by department in the latest snapshot"} type="departments" data={shownAnalytics.departments} emptyText="Department results are not available yet." />
              </section>

              <section className="charts-grid">
                <ChartPanel title="Compensation" detail="Employees grouped by monthly income" type="salary" data={shownAnalytics.salary_bands} emptyText="Compensation results are not available yet." />
                <ChartPanel
                  title="Attendance" detail="Attendance records by status" type="attendance"
                  data={shownAnalytics.attendance?.records ? [
                    { status: "Present", records: shownAnalytics.attendance.present },
                    { status: "Absent", records: shownAnalytics.attendance.absent },
                    { status: "Leave", records: shownAnalytics.attendance.leave },
                  ] : []}
                  emptyText="No attendance records are available in the warehouse."
                />
              </section>

              {!previewMode && <>
              <SectionTitle eyebrow="WAREHOUSE DETAILS" title="Data quality and dimensional model" detail="Checks and structures reported by the connected warehouse." />
              <section className="detail-grid">
                <article className="content-card detail-card">
                  <div className="detail-icon detail-icon-teal"><ShieldCheck size={19} /></div>
                  <div className="detail-card-heading"><h3>Data quality</h3><span>{previewMode ? "Local CSV checks" : "Latest Silver batch"}</span></div>
                  {quality ? (
                    <div className="detail-stats">
                      <div><strong>{formatNumber(quality.latest_employee_batch_rows)}</strong><span>Rows processed</span></div>
                      <div><strong>{formatNumber(quality.unique_employees)}</strong><span>Unique employees</span></div>
                      <div><strong>{formatNumber((quality.missing_employee_numbers || 0) + (quality.negative_income_rows || 0))}</strong><span>Flagged checks</span></div>
                    </div>
                  ) : <p className="muted-copy">Quality results are not available yet.</p>}
                </article>

                <article className="content-card detail-card">
                  <div className="detail-icon detail-icon-violet"><GitBranch size={19} /></div>
                  <div className="detail-card-heading"><h3>SCD Type 1 / Type 2</h3><span>Employee dimension history</span></div>
                  {scd ? (
                    <div className="detail-stats">
                      <div><strong>{formatNumber(scd.current_employees)}</strong><span>Current records</span></div>
                      <div><strong>{formatNumber(scd.historical_versions)}</strong><span>Historical versions</span></div>
                      <div><strong>{formatNumber(scd.employees_with_history)}</strong><span>Employees tracked</span></div>
                    </div>
                  ) : <p className="muted-copy">SCD results are not available yet.</p>}
                </article>
              </section>

              <section className="content-card warehouse-card">
                  <SectionTitle eyebrow="BRONZE · SILVER · GOLD" title="Warehouse tables" detail="Tables discovered in PostgreSQL metadata." />
                  {warehouseTables.length ? (
                    <div className="table-pills">
                      {warehouseTables.map((table) => (
                        <span className="table-pill" key={`${table.layer}.${table.name}`}>
                          <span>{table.layer}</span>{table.name}
                        </span>
                      ))}
                    </div>
                  ) : <EmptyState title="No warehouse tables found" detail="The API did not report tables for these warehouse layers." />}
              </section>
              </>}
            </>
          )}
        </>
      )}
    </div>
  );
}

export default function App() {
  const [activePage, setActivePage] = useState("Upload data");
  const [mobileMenu, setMobileMenu] = useState(false);
  const [dashboardRefresh, setDashboardRefresh] = useState(0);
  const [completedRun, setCompletedRun] = useState(null);
  const [previewUpload, setPreviewUpload] = useState(null);

  const openPage = (page) => {
    setActivePage(page);
    setMobileMenu(false);
  };

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileMenu ? "sidebar-open" : ""}`}>
        <div className="brand">
          <div className="brand-mark"><Database size={21} strokeWidth={1.8} /></div>
          <div className="brand-copy"><strong>Workforce</strong><span>HR DATA WAREHOUSE</span></div>
          <button className="mobile-close" type="button" onClick={() => setMobileMenu(false)} aria-label="Close menu"><X size={19} /></button>
        </div>

        <div className="sidebar-label">WORKSPACE</div>
        <nav className="navigation" aria-label="Main navigation">
          {navigation.map((item) => {
            const Icon = item.icon;
            return (
              <button key={item.name} type="button" className={`nav-item ${activePage === item.name ? "active" : ""}`} onClick={() => openPage(item.name)}>
                <Icon size={18} strokeWidth={1.9} /><span>{item.name}</span>
                {activePage === item.name && <ChevronRight className="nav-chevron" size={16} />}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-bottom">
          <span className="sidebar-bottom-icon"><Database size={17} /></span>
          <div><strong>Warehouse connected</strong><span>PostgreSQL analytics</span></div>
        </div>
      </aside>

      {mobileMenu && <button type="button" className="mobile-overlay" aria-label="Close menu" onClick={() => setMobileMenu(false)} />}

      <main className="main-content">
        <header className="topbar">
          <div className="topbar-left">
            <button className="menu-toggle" type="button" onClick={() => setMobileMenu(true)} aria-label="Open menu"><Menu size={20} /></button>
            <div className="breadcrumb"><span>Workforce</span><ChevronRight size={14} /><strong>{activePage}</strong></div>
          </div>
          <div className="topbar-right"><span className="topbar-tag"><span /> DATA PLATFORM</span></div>
        </header>

        <div className="page-content">
          {activePage === "Upload data" ? (
            <FileUpload
              onProcessed={(runInfo) => {
                setCompletedRun(runInfo);
                setPreviewUpload(null);
                setActivePage("Dashboard");
                setDashboardRefresh((refresh) => refresh + 1);
              }}
              onPipelineIssue={(uploadPreview) => {
                setCompletedRun(null);
                setPreviewUpload(uploadPreview);
                setActivePage("Dashboard");
                setDashboardRefresh((refresh) => refresh + 1);
              }}
            />
          ) : (
            <Dashboard
              refreshKey={dashboardRefresh}
              completedRun={completedRun}
              previewUpload={previewUpload}
              onUpload={() => openPage("Upload data")}
            />
          )}
          <footer className="footer"><span>Workforce HR Data Warehouse</span><span>CSV → Airflow → Gold → Analytics</span></footer>
        </div>
      </main>
    </div>
  );
}
