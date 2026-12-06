import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, Pie, PieChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import './styles.css'

const API = String(import.meta.env.VITE_API_URL || `http://${window.location.hostname}:8000`).replace(/\/+$/, '')
const navigation = [
  ['Overview Dashboard', '◫'], ['File Upload', '⇧'], ['Data Pipeline Monitor', '⌁'],
  ['Bronze Layer', '◈'], ['Silver Layer', '◉'], ['Gold Layer', '◆'],
  ['Data Quality', '✓'], ['Business Analytics', '▥'], ['Upload History', '◷'],
]
const colors = ['#4f46e5', '#0f9f8f', '#f59e0b', '#ef6b5d', '#7c6ee6', '#56a6c5']

async function request(path, options) {
  let response
  try {
    response = await fetch(`${API}${path}`, options)
  } catch (cause) {
    const error = new Error(`Cannot reach FastAPI at ${API}. Check that the backend is running and that CORS allows this page (${window.location.origin}).`)
    error.cause = cause
    error.networkError = true
    throw error
  }
  const payload = await response.json().catch(() => ({}))
  if (!response.ok) {
    const error = new Error(payload.detail || `Request failed (${response.status})`)
    error.status = response.status
    throw error
  }
  return payload
}

function Metric({ label, value, hint }) {
  if (value === null || value === undefined) return null
  return <article className="metric-card"><span className="metric-label">{label}</span><strong>{value}</strong><small>{hint}</small></article>
}

function Empty({ children }) { return <div className="empty-state">{children}</div> }

function InsufficientData({ detail = 'This upload does not contain the fields required for this chart.' }) {
  return <Empty>Insufficient data for this chart. {detail}</Empty>
}

function Overview({ analytics, batches }) {
  const metrics = analytics?.kpis || {}
  const ready = batches.filter((batch) => batch.status === 'SUCCEEDED').length
  return <>
    <section className="welcome-card"><div><div className="eyebrow">WORKFORCE INTELLIGENCE</div><h2>People data, made clearer.</h2><p>Explore verified workforce records processed in Snowflake.</p></div><div className="warehouse-badge"><span className="snowflake-mark">❄</span><span>Snowflake warehouse<br /><b>WORKFORCE_HR_DW</b></span></div></section>
    <div className="metric-grid">
      <Metric label="Employees" value={metrics.total_employees?.toLocaleString()} hint="Distinct employee IDs in Gold" />
      <Metric label="Departments" value={metrics.total_departments?.toLocaleString()} hint="Available in uploaded records" />
      <Metric label="Average salary" value={metrics.average_salary == null ? null : metrics.average_salary.toLocaleString(undefined, { maximumFractionDigits: 0 })} hint="From Gold salary fields" />
      <Metric label="Attendance rate" value={metrics.attendance_percentage == null ? null : `${metrics.attendance_percentage}%`} hint="Present ÷ present and absent" />
      <Metric label="Present records" value={metrics.present_count?.toLocaleString()} hint="Gold attendance records" />
      <Metric label="Absent records" value={metrics.absent_count?.toLocaleString()} hint="Gold attendance records" />
      <Metric label="Records processed" value={metrics.total_records?.toLocaleString() ?? '0'} hint="Rows in Snowflake Gold" />
      <Metric label="Successful batches" value={ready.toLocaleString()} hint="Completed pipeline runs" />
    </div>
    {analytics?.batch_status && !['SUCCEEDED', 'FAILED'].includes(analytics.batch_status) && <div className="empty-state">Batch {analytics.batch_status.toLowerCase().replaceAll('_', ' ')}. Charts will refresh when Snowflake processing completes.</div>}{analytics?.batch_status === 'FAILED' && <div className="error-box">Snowflake processing failed for this batch. See Data Pipeline Monitor for the recorded error.</div>}
    <div className="content-grid"><ChartCard title="Employees by department" subtitle="Selected batch · Gold facts"><DepartmentChart data={analytics?.by_department || []} /></ChartCard><ChartCard title="Employees by location" subtitle="Selected batch · Gold facts"><LocationChart data={analytics?.by_location || []} /></ChartCard></div>
    <div className="content-grid"><ChartCard title="Salary distribution" subtitle="Bands calculated from this batch’s Gold salaries"><CompensationChart data={analytics?.salary_bands || []} /></ChartCard><ChartCard title="Gender distribution" subtitle="Selected batch · Gold facts"><GenderChart data={analytics?.by_gender || []} /></ChartCard></div>
    <div className="content-grid"><ChartCard title="Employment status" subtitle="Source status or attrition status"><EmploymentStatusChart data={analytics?.by_employment_status || []} /></ChartCard><ChartCard title="Monthly hiring trend" subtitle="Based on hire or joining date fields"><HiringTrendChart data={analytics?.hiring_monthly || []} /></ChartCard></div>
    <div className="content-grid"><ChartCard title="Yearly hiring trend" subtitle="Based on hire or joining date fields"><YearlyHiringChart data={analytics?.hiring_yearly || []} /></ChartCard><ChartCard title="Attendance analytics" subtitle="Attendance statuses and recorded hours"><AttendanceChart data={analytics?.attendance_by_status || []} /></ChartCard></div>
    <div className="content-grid"><ChartCard title="Leave analytics" subtitle="Leave status, type, and days when available"><LeaveChart data={analytics?.leave_analytics || []} /></ChartCard><RecentBatches batches={batches.slice(0, 5)} /></div>
  </>
}

function ChartCard({ title, subtitle, children }) { return <section className="panel"><div className="panel-heading"><div><h3>{title}</h3><p>{subtitle}</p></div></div>{children}</section> }

function DepartmentChart({ data }) {
  if (!data.length) return <InsufficientData detail="The batch needs employee and department fields." />
  return <div className="chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={data} margin={{ top: 8, right: 12, left: -15, bottom: 20 }}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="department" tick={{ fontSize: 11 }} angle={-14} textAnchor="end" interval={0} /><YAxis allowDecimals={false} tick={{ fontSize: 11 }} /><Tooltip /><Bar dataKey="employees" name="Employees" fill="#5967e8" radius={[5, 5, 0, 0]} /></BarChart></ResponsiveContainer></div>
}

function GenderChart({ data }) {
  if (!data.length) return <InsufficientData detail="The batch needs a gender field with values." />
  return <div className="chart"><ResponsiveContainer width="100%" height="100%"><PieChart><Pie data={data} dataKey="employees" nameKey="gender" innerRadius={58} outerRadius={90} paddingAngle={4}>{data.map((item, index) => <Cell key={item.gender} fill={colors[index % colors.length]} />)}</Pie><Tooltip /></PieChart></ResponsiveContainer><div className="legend">{data.map((item, index) => <span key={item.gender}><i style={{ background: colors[index % colors.length] }} />{item.gender} · {item.employees}</span>)}</div></div>
}

function TrendChart({ data }) {
  if (!data.length) return <InsufficientData detail="The batch needs a date field for this trend." />
  const points = data.map((item) => ({ ...item, period: `${item.year}-${String(item.month).padStart(2, '0')}` }))
  return <div className="chart"><ResponsiveContainer width="100%" height="100%"><AreaChart data={points} margin={{ top: 10, right: 12, left: -15, bottom: 5 }}><defs><linearGradient id="headcount" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#5b67e8" stopOpacity={0.25} /><stop offset="95%" stopColor="#5b67e8" stopOpacity={0} /></linearGradient></defs><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="period" tick={{ fontSize: 11 }} /><YAxis allowDecimals={false} tick={{ fontSize: 11 }} /><Tooltip /><Area type="monotone" dataKey="employees" stroke="#5967e8" fill="url(#headcount)" strokeWidth={2} /></AreaChart></ResponsiveContainer></div>
}

function LocationChart({ data }) {
  if (!data.length) return <InsufficientData detail="The batch needs a location, city, office, or site field." />
  return <div className="chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={data} margin={{ top: 8, right: 12, left: -15, bottom: 25 }}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="location" tick={{ fontSize: 10 }} angle={-14} textAnchor="end" interval={0} /><YAxis allowDecimals={false} tick={{ fontSize: 11 }} /><Tooltip /><Bar dataKey="employees" name="Employees" fill="#0f9f8f" radius={[5, 5, 0, 0]} /></BarChart></ResponsiveContainer></div>
}

function EmploymentStatusChart({ data }) {
  if (!data.length) return <InsufficientData detail="The batch needs an employment-status field or attrition values." />
  return <div className="chart"><ResponsiveContainer width="100%" height="100%"><PieChart><Pie data={data} dataKey="employees" nameKey="status" innerRadius={54} outerRadius={88} paddingAngle={4}>{data.map((item, index) => <Cell key={item.status} fill={colors[index % colors.length]} />)}</Pie><Tooltip /></PieChart></ResponsiveContainer><div className="legend">{data.map((item, index) => <span key={item.status}><i style={{ background: colors[index % colors.length] }} />{item.status} · {item.employees}</span>)}</div></div>
}

function HiringTrendChart({ data }) {
  if (!data.length) return <InsufficientData detail="The batch needs a hire date, date of hire, joining date, or start date." />
  const points = data.map((item) => ({ ...item, period: `${item.year}-${String(item.month).padStart(2, '0')}` }))
  return <div className="chart"><ResponsiveContainer width="100%" height="100%"><AreaChart data={points} margin={{ top: 10, right: 12, left: -15, bottom: 5 }}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="period" tick={{ fontSize: 11 }} /><YAxis allowDecimals={false} tick={{ fontSize: 11 }} /><Tooltip /><Area type="monotone" dataKey="hires" stroke="#5967e8" fill="#a9b0fa" fillOpacity={0.35} strokeWidth={2} /></AreaChart></ResponsiveContainer></div>
}

function YearlyHiringChart({ data }) {
  if (!data.length) return <InsufficientData detail="The batch needs a hire date, date of hire, joining date, or start date." />
  return <div className="chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={data} margin={{ top: 8, right: 12, left: -15, bottom: 5 }}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="year" tick={{ fontSize: 11 }} /><YAxis allowDecimals={false} tick={{ fontSize: 11 }} /><Tooltip /><Bar dataKey="hires" name="Hires" fill="#7c6ee6" radius={[5, 5, 0, 0]} /></BarChart></ResponsiveContainer></div>
}

function AttendanceChart({ data }) {
  if (!data.length) return <InsufficientData detail="The batch needs attendance status or attendance hours fields." />
  return <div className="chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={data} margin={{ top: 8, right: 12, left: -15, bottom: 5 }}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="status" tick={{ fontSize: 10 }} /><YAxis allowDecimals={false} tick={{ fontSize: 11 }} /><Tooltip /><Bar dataKey="records" name="Records" fill="#12a58e" radius={[5, 5, 0, 0]} /></BarChart></ResponsiveContainer></div>
}

function LeaveChart({ data }) {
  if (!data.length) return <InsufficientData detail="The batch needs leave type, leave status, or leave day fields." />
  return <div className="chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={data} margin={{ top: 8, right: 12, left: -15, bottom: 5 }}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="leave_type" tick={{ fontSize: 10 }} /><YAxis allowDecimals={false} tick={{ fontSize: 11 }} /><Tooltip /><Bar dataKey="records" name="Leave records" fill="#f59e0b" radius={[5, 5, 0, 0]} /></BarChart></ResponsiveContainer></div>
}

function RecentBatches({ batches }) { return <section className="panel"><div className="panel-heading"><div><h3>Recent uploads</h3><p>Latest Snowflake pipeline batches</p></div></div>{batches.length ? <BatchTable batches={batches} /> : <Empty>No uploads have been processed.</Empty>}</section> }

function BatchTable({ batches }) {
  return <div className="table-wrap"><table><thead><tr><th>File</th><th>Format</th><th>Records</th><th>Status</th></tr></thead><tbody>{batches.map((batch) => <tr key={batch.batch_id}><td><span className="file-name">{batch.source_file}</span><small>{batch.batch_id.slice(0, 8)}</small></td><td><span className="format-tag">{batch.file_format}</span></td><td>{Number(batch.total_records || 0).toLocaleString()}</td><td><Status value={batch.status} /></td></tr>)}</tbody></table></div>
}

function Status({ value }) { return <span className={`status status-${String(value || 'unknown').toLowerCase()}`}>{String(value || 'unknown').replaceAll('_', ' ')}</span> }

function UploadPage({ onUploaded, onBatchSelected, notify }) {
  const [files, setFiles] = useState([]); const [validated, setValidated] = useState([]); const [busy, setBusy] = useState(false); const [dragging, setDragging] = useState(false)
  const selectFiles = (incoming) => setFiles((current) => [...current, ...Array.from(incoming)])
  async function validate() {
    if (!files.length) return
    setBusy(true); setValidated([])
    try { const body = new FormData(); files.forEach((file) => body.append('files', file)); const result = await request('/api/uploads', { method: 'POST', body }); setValidated(result.uploads); setFiles([]); const batchId = result.uploads.at(-1)?.batch_id; if (batchId) { onBatchSelected(batchId); onUploaded(batchId) } notify(`${result.uploads.length} file${result.uploads.length === 1 ? '' : 's'} validated and staged.`) }
    catch (error) { notify(error.message, true) } finally { setBusy(false) }
  }
  async function start(batchId) { try { onBatchSelected(batchId); await request(`/api/batches/${batchId}/run`, { method: 'POST' }); notify('Pipeline submitted. This batch’s Snowflake results will refresh automatically.'); onUploaded(batchId) } catch (error) { notify(error.message, true) } }
  async function startAll() { for (const item of validated) await start(item.batch_id) }
  return <><section className="page-intro"><div className="eyebrow">MULTI-FORMAT INGESTION</div><h2>Upload workforce data</h2><p>Validate the schema and preview source records before starting Snowflake processing.</p></section>
    <section className={`dropzone ${dragging ? 'dropzone-active' : ''}`} onDragOver={(event) => { event.preventDefault(); setDragging(true) }} onDragLeave={() => setDragging(false)} onDrop={(event) => { event.preventDefault(); setDragging(false); selectFiles(event.dataTransfer.files) }}><input id="file-picker" type="file" multiple accept=".csv,.xlsx,.xls,.json,.parquet" onChange={(event) => selectFiles(event.target.files)} /><div className="upload-icon">↑</div><h3>Drop files here to begin</h3><p>Choose CSV, Excel, JSON, or Parquet files · Up to 10 at once</p><label className="button button-outline" htmlFor="file-picker">Browse files</label></section>
    {files.length > 0 && <section className="panel file-queue"><div className="panel-heading"><div><h3>Ready to validate</h3><p>{files.length} selected</p></div><button className="button button-primary" onClick={validate} disabled={busy}>{busy ? 'Validating…' : 'Validate and preview'}</button></div>{files.map((file, index) => <div className="queue-row" key={`${file.name}-${index}`}><span className="format-tag">{file.name.split('.').pop().toUpperCase()}</span><span>{file.name}</span><small>{(file.size / 1024 / 1024).toFixed(2)} MB</small></div>)}</section>}
    {validated.map((item) => <section className="panel preview-panel" key={item.batch_id}><div className="panel-heading"><div><h3>{item.file_name}</h3><p>{item.total_records.toLocaleString()} records · {item.columns.length} detected columns · Batch {item.batch_id.slice(0, 8)}</p></div><button className="button button-primary" onClick={() => start(item.batch_id)}>Start pipeline</button></div><div className="column-tags">{item.columns.map((column) => <span key={column}>{column} · {item.schema?.[column.replace(/([a-z0-9])([A-Z])/g, '$1_$2').replace(/[^A-Za-z0-9]+/g, '_').replace(/^_|_$/g, '').toLowerCase()] || 'UNKNOWN'}</span>)}</div><DataTable rows={item.preview} /></section>)}
    {validated.length > 1 && <button className="button button-primary" onClick={startAll}>Start all {validated.length} pipelines</button>}
  </>
}

function DataTable({ rows, maxRows = 20 }) {
  if (!rows?.length) return <Empty>Preview is empty.</Empty>
  const columns = Object.keys(rows[0])
  return <div className="table-wrap"><table><thead><tr>{columns.map((key) => <th key={key}>{key}</th>)}</tr></thead><tbody>{rows.slice(0, maxRows).map((row, index) => <tr key={index}>{columns.map((key) => <td key={key}>{row[key] == null ? '—' : typeof row[key] === 'object' ? JSON.stringify(row[key]) : String(row[key])}</td>)}</tr>)}</tbody></table></div>
}

function PipelinePage({ batches }) {
  const stages = ['VALIDATED', 'BRONZE_RUNNING', 'SILVER_RUNNING', 'GOLD_RUNNING', 'SUCCEEDED']
  return <><section className="page-intro"><div className="eyebrow">LIVE ORCHESTRATION</div><h2>Pipeline monitor</h2><p>Batch states and row counts are read from the Snowflake control table.</p></section>{batches.length ? batches.map((batch) => <section className="panel pipeline-card" key={batch.batch_id}><div className="panel-heading"><div><h3>{batch.source_file}</h3><p>{batch.batch_id} · {batch.file_format} · {batch.dataset_type || 'schema pending'}</p></div><Status value={batch.status} /></div><div className="stage-track">{stages.map((stage, index) => { const current = stages.indexOf(batch.status); const complete = batch.status === 'SUCCEEDED' || current > index; const active = stage === batch.status; return <div className={`stage ${complete ? 'stage-complete' : ''} ${active ? 'stage-active' : ''}`} key={stage}><span>{complete ? '✓' : index + 1}</span><small>{stage.replace('_', ' ')}</small></div> })}</div><div className="pipeline-counts"><span>Source <b>{batch.total_records ?? '—'}</b></span><span>Bronze <b>{batch.bronze_records ?? '—'}</b></span><span>Silver valid <b>{batch.silver_valid_records ?? '—'}</b></span><span>Rejected <b>{batch.rejected_records ?? '—'}</b></span><span>Gold <b>{batch.gold_records ?? '—'}</b></span></div>{batch.error_details && <div className="error-box">{batch.error_details}</div>}</section>) : <Empty>Upload a file to see its pipeline stages.</Empty>}</>
}

function LayerPage({ layer }) {
  const [data, setData] = useState(null); const [error, setError] = useState(''); const [offset, setOffset] = useState(0)
  useEffect(() => { let active = true; request(`/api/layers/${layer.toLowerCase()}?limit=50&offset=${offset}`).then((result) => { if (active) { setData(result); setError('') } }).catch((exception) => { if (active) setError(exception.message) }); return () => { active = false } }, [layer, offset])
  return <><section className="page-intro"><div className="eyebrow">SNOWFLAKE {layer.toUpperCase()}</div><h2>{layer} layer</h2><p>Paginated view of the application’s additive Snowflake table.</p></section><section className="panel">{error ? <div className="error-box">{error}</div> : data ? <><p className="table-caption">{data.total.toLocaleString()} rows · showing {data.rows.length} · source {layer === 'Bronze' ? 'BRONZE.APP_UPLOAD_RECORD' : layer === 'Silver' ? 'SILVER.APP_CLEAN_RECORD' : 'GOLD.APP_FACT_HR_RECORD'}</p><DataTable rows={data.rows} maxRows={50} /><div className="pager"><button className="button button-outline" disabled={!offset} onClick={() => setOffset(Math.max(0, offset - 50))}>Previous</button><span>{offset + 1}–{Math.min(offset + 50, data.total)} of {data.total}</span><button className="button button-outline" disabled={offset + 50 >= data.total} onClick={() => setOffset(offset + 50)}>Next</button></div></> : <Empty>Loading Snowflake rows…</Empty>}</section></>
}

function QualityPage({ report }) {
  if (!report) return <Empty>Loading Snowflake data quality…</Empty>
  return <><section className="page-intro"><div className="eyebrow">SILVER VALIDATION · BATCH {report.batch_id?.slice(0, 8) || '—'} · {report.batch_status || 'NO DATA'}</div><h2>Data quality</h2><p>Counts derived from this batch’s Bronze and Silver rows. Rejected rows include invalid and duplicate rows; valid + rejected must equal total.</p></section><div className="metric-grid"><Metric label="Total uploaded" value={report.total_records.toLocaleString()} hint="Rows retained in Bronze" /><Metric label="Valid records" value={report.valid_records.toLocaleString()} hint="Clean rows eligible for Gold" /><Metric label="Invalid records" value={report.invalid_records.toLocaleString()} hint="Silver validation failures" /><Metric label="Rejected records" value={report.rejected_records.toLocaleString()} hint="Invalid plus duplicate rows" /><Metric label="Duplicate IDs / rows" value={report.duplicate_records.toLocaleString()} hint="Duplicate rows rejected from Gold" /><Metric label="Missing values" value={report.missing_values.toLocaleString()} hint="Missing cells across the batch schema" /><Metric label="Invalid email records" value={report.invalid_email_records.toLocaleString()} hint="Invalid email formats" /><Metric label="Invalid date records" value={report.invalid_date_records.toLocaleString()} hint="Invalid date values" /><Metric label="Invalid salary records" value={report.invalid_salary_records.toLocaleString()} hint="Unparseable or negative salary values" /><Metric label="Invalid department / category" value={report.invalid_department_or_category_records.toLocaleString()} hint="Missing or invalid category values" /><Metric label="Data quality" value={`${report.quality_percentage}%`} hint={`${report.error_count.toLocaleString()} validation errors detected`} /></div><section className="content-grid"><div className="panel"><div className="panel-heading"><div><h3>Validation errors</h3><p>Reason counts from Silver row-level validation</p></div></div><DataTable rows={report.errors_by_reason} /></div><div className="panel"><div className="panel-heading"><div><h3>Missing values by field</h3><p>Missing cells measured against the batch’s detected schema</p></div></div><DataTable rows={report.missing_by_column} /></div></section><section className="panel"><div className="panel-heading"><div><h3>Rejected records</h3><p>Employee ID, validation reason, and original source row · first 500 rows</p></div></div><DataTable rows={report.rejected_rows} maxRows={500} /></section><div className="table-caption">Count reconciliation: {report.reconciled ? 'passed' : 'does not reconcile'} · Total {report.total_records} = Valid {report.valid_records} + Rejected {report.rejected_records}</div></>
}

function AnalyticsPage({ analytics, filters, setFilters, reload }) {
  return <>{analytics?.batch_status === 'FAILED' && <div className="error-box">Snowflake processing failed for this batch. See Data Pipeline Monitor for the recorded error.</div>}<section className="page-intro"><div className="eyebrow">GOLD DATA PRODUCTS · BATCH {analytics?.batch_id?.slice(0, 8) || '—'}</div><h2>Business analytics</h2><p>Server-side Snowflake Gold aggregations for the selected upload batch only.</p></section><section className="panel filter-panel"><label>Department<select value={filters.department} onChange={(event) => setFilters({ ...filters, department: event.target.value })}><option value="">All departments</option>{(analytics?.by_department || []).map((item) => <option key={item.department}>{item.department}</option>)}</select></label><label>Employee<select value={filters.employee} onChange={(event) => setFilters({ ...filters, employee: event.target.value })}><option value="">All employees</option>{(analytics?.employee_numbers || []).map((employee) => <option key={employee}>{employee}</option>)}</select></label><label>From<input type="date" value={filters.date_from} onChange={(event) => setFilters({ ...filters, date_from: event.target.value })} /></label><label>To<input type="date" value={filters.date_to} onChange={(event) => setFilters({ ...filters, date_to: event.target.value })} /></label><button className="button button-primary" onClick={reload}>Apply filters</button></section><div className="content-grid"><ChartCard title="Department workforce" subtitle="Distinct employee count"><DepartmentChart data={analytics?.by_department || []} /></ChartCard><ChartCard title="Employee location" subtitle="Distinct employee count by location"><LocationChart data={analytics?.by_location || []} /></ChartCard></div><div className="content-grid"><ChartCard title="Salary distribution" subtitle="Dynamic quartiles from this batch"><CompensationChart data={analytics?.salary_bands || []} /></ChartCard><ChartCard title="Gender distribution" subtitle="Selected batch Gold facts"><GenderChart data={analytics?.by_gender || []} /></ChartCard></div><div className="content-grid"><ChartCard title="Employment status" subtitle="Source status or attrition-derived status"><EmploymentStatusChart data={analytics?.by_employment_status || []} /></ChartCard><ChartCard title="Job role distribution" subtitle="Distinct employees in Gold"><JobChart data={analytics?.by_job_role || []} /></ChartCard></div><div className="content-grid"><ChartCard title="Monthly hiring trend" subtitle="Source hire or joining date"><HiringTrendChart data={analytics?.hiring_monthly || []} /></ChartCard><ChartCard title="Yearly hiring trend" subtitle="Source hire or joining date"><YearlyHiringChart data={analytics?.hiring_yearly || []} /></ChartCard></div><div className="content-grid"><ChartCard title="Attendance analytics" subtitle="Statuses and recorded hours"><AttendanceChart data={analytics?.attendance_by_status || []} /></ChartCard><ChartCard title="Leave analytics" subtitle="Leave status, type, and days"><LeaveChart data={analytics?.leave_analytics || []} /></ChartCard></div><ChartCard title="Workforce snapshot trend" subtitle="Dated Gold records"><TrendChart data={analytics?.monthly_trends || []} /></ChartCard></>
}

function JobChart({ data }) {
  if (!data.length) return <Empty>No job-role data is available.</Empty>
  return <div className="chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={data} layout="vertical" margin={{ top: 5, right: 20, left: 20, bottom: 5 }}><CartesianGrid strokeDasharray="3 3" horizontal={false} /><XAxis type="number" allowDecimals={false} /><YAxis type="category" dataKey="job_role" width={130} tick={{ fontSize: 11 }} /><Tooltip /><Bar dataKey="employees" fill="#12a58e" radius={[0, 5, 5, 0]} /></BarChart></ResponsiveContainer></div>
}

function CompensationChart({ data }) {
  if (!data.length) return <InsufficientData detail="The batch needs a valid salary field." />
  return <div className="chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={data} margin={{ top: 8, right: 12, left: -15, bottom: 15 }}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="band" tick={{ fontSize: 10 }} /><YAxis allowDecimals={false} tick={{ fontSize: 11 }} /><Tooltip /><Bar dataKey="records" name="Records" fill="#efa83b" radius={[5, 5, 0, 0]} /></BarChart></ResponsiveContainer></div>
}

function App() {
  const [page, setPage] = useState('Overview Dashboard'); const [analytics, setAnalytics] = useState(null); const [batches, setBatches] = useState([]); const [quality, setQuality] = useState(null); const [selectedBatchId, setSelectedBatchId] = useState(''); const [error, setError] = useState(''); const [toast, setToast] = useState(null); const [connection, setConnection] = useState('checking'); const [connectionInfo, setConnectionInfo] = useState(null)
  const [filters, setFilters] = useState({ department: '', employee: '', date_from: '', date_to: '' })
  const filterQuery = useMemo(() => { const params = new URLSearchParams(); Object.entries(filters).forEach(([key, value]) => { if (value) params.set(key, value) }); return params }, [filters])
  const refresh = useCallback(async (preferredBatchId) => {
    try {
      const health = await request('/api/health')
      setConnection('connected')
      setConnectionInfo(health)
    } catch (exception) {
      setConnection(!exception.status ? 'backend-unavailable' : exception.status === 503 ? 'snowflake-unavailable' : 'health-error')
      setConnectionInfo(null)
      setError(exception.message)
      return
    }
    let batchHistory
    try {
      batchHistory = await request('/api/batches?limit=100')
      setBatches(batchHistory.batches)
    } catch (exception) {
      setError(`Could not load Snowflake upload history: ${exception.message}`)
      return
    }
    const nextBatch = preferredBatchId || selectedBatchId || batchHistory.batches.find((batch) => batch.status === 'SUCCEEDED')?.batch_id || batchHistory.batches[0]?.batch_id || ''
    if (nextBatch !== selectedBatchId) setSelectedBatchId(nextBatch)
    const params = new URLSearchParams(filterQuery)
    if (nextBatch) params.set('batch_id', nextBatch)
    const suffix = params.size ? `?${params}` : ''
    const [analyticsResult, qualityResult] = await Promise.allSettled([
      request(`/api/analytics${suffix}`),
      request(`/api/quality${nextBatch ? `?batch_id=${encodeURIComponent(nextBatch)}` : ''}`),
    ])
    const errors = []
    if (analyticsResult.status === 'fulfilled') setAnalytics(analyticsResult.value)
    else errors.push(`analytics: ${analyticsResult.reason.message}`)
    if (qualityResult.status === 'fulfilled') setQuality(qualityResult.value)
    else errors.push(`data quality: ${qualityResult.reason.message}`)
    setError(errors.length ? `Snowflake is connected, but ${errors.join('; ')}` : '')
  }, [filterQuery, selectedBatchId])
  useEffect(() => { refresh() }, [refresh]); useEffect(() => { const timer = setInterval(refresh, 15000); return () => clearInterval(timer) }, [refresh])
  function notify(message, danger = false) { setToast({ message, danger }); window.setTimeout(() => setToast(null), 4500) }
  const title = page === 'Overview Dashboard' ? 'Overview' : page
  const connectionLabels = { checking: 'CHECKING CONNECTION', connected: 'SNOWFLAKE CONNECTED', 'snowflake-unavailable': 'SNOWFLAKE UNAVAILABLE', 'health-error': 'HEALTH CHECK ERROR', 'backend-unavailable': 'BACKEND UNAVAILABLE' }
  const connectionColors = { checking: '#94a3b8', connected: '#1cb98b', 'snowflake-unavailable': '#e5a323', 'health-error': '#e5a323', 'backend-unavailable': '#d85b4e' }
  const connectionLabel = connectionLabels[connection]
  const connectionColor = connectionColors[connection]
  return <div className="app-shell"><aside className="sidebar"><div className="brand"><div className="brand-symbol">N</div><div><b>northstar</b><small>WORKFORCE INTELLIGENCE</small></div></div><div className="workspace-label">WORKSPACE</div><nav>{navigation.map(([label, icon]) => <button key={label} className={page === label ? 'nav-item nav-active' : 'nav-item'} onClick={() => setPage(label)}><span>{icon}</span>{label}</button>)}</nav><div className="sidebar-bottom"><div className="warehouse-indicator" title={connectionInfo?.database || 'Checking API and Snowflake'}><span className="online-dot" style={{ background: connectionColor }} /><div><b>{connectionLabel}</b><small>{connection === 'connected' ? connectionInfo?.database : connection === 'snowflake-unavailable' ? 'API reachable · Snowflake unavailable' : connection === 'health-error' ? 'API reachable · health check error' : connection === 'backend-unavailable' ? 'FastAPI unavailable' : 'Verifying FastAPI and Snowflake'}</small></div></div><small className="version">HR DATA WAREHOUSE · 1.0</small></div></aside>
    <main className="main-area"><header className="topbar"><div><span className="breadcrumb">Workspace</span><span className="crumb-divider">/</span><b>{title}</b></div><div className="top-actions"><span className="live-label"><i style={{ background: connectionColor }} />{connectionLabel}</span><button className="icon-button" title="Refresh data" onClick={() => refresh()}>↻</button><div className="avatar">HR</div></div></header><div className="page-container"><div className="page-title-row"><div><h1>{title}</h1><p>Snowflake powered · refreshed automatically</p></div><div className="top-actions"><label>Upload batch <select aria-label="Select upload batch" value={selectedBatchId} onChange={(event) => { const batchId = event.target.value; setSelectedBatchId(batchId); refresh(batchId) }}><option value="">Latest successful batch</option>{batches.map((batch) => <option key={batch.batch_id} value={batch.batch_id}>{batch.source_file} · {batch.status} · {batch.batch_id.slice(0, 8)}</option>)}</select></label><button className="button button-outline" onClick={() => refresh()}>↻ &nbsp;Refresh</button></div></div>{error && <div className="error-box global-error">{connection === 'connected' ? error : `Snowflake data is unavailable: ${error}`}</div>}
      {page === 'Overview Dashboard' && <Overview analytics={analytics} batches={batches} />}{page === 'File Upload' && <UploadPage onUploaded={refresh} onBatchSelected={setSelectedBatchId} notify={notify} />}{page === 'Data Pipeline Monitor' && <PipelinePage batches={batches} />}{['Bronze Layer', 'Silver Layer', 'Gold Layer'].includes(page) && <LayerPage layer={page.split(' ')[0]} />}{page === 'Data Quality' && <QualityPage report={quality} />}{page === 'Business Analytics' && <AnalyticsPage analytics={analytics} filters={filters} setFilters={setFilters} reload={() => refresh(selectedBatchId)} />}{page === 'Upload History' && <><section className="page-intro"><div className="eyebrow">CONTROL TABLE</div><h2>Upload history</h2><p>Recent upload batches and the status stored in Snowflake.</p></section><section className="panel"><BatchTable batches={batches} /></section></>}
    </div></main>{toast && <div className={toast.danger ? 'toast toast-error' : 'toast'}>{toast.message}</div>}</div>
}

export default App
