import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, Line, LineChart, Pie, PieChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import './styles.css'

const API = String(import.meta.env.VITE_API_URL || `http://${window.location.hostname}:8000`).replace(/\/+$/, '')
const API_REQUEST_TIMEOUT_MS = Math.max(1000, Math.min(Number(import.meta.env.VITE_API_TIMEOUT_MS) || 15000, 120000))
const navigation = [
  ['Overview Dashboard', '◫'], ['File Upload', '⇧'], ['Data Pipeline Monitor', '⌁'],
  ['Warehouse Explorer', '⊞'],
  ['Bronze Layer', '◈'], ['Silver Layer', '◉'], ['Gold Layer', '◆'],
  ['Data Quality', '✓'], ['Business Analytics', '▥'], ['AI Data Analyst', '✦'], ['Upload History', '◷'],
]
const colors = ['#8b5cf6', '#06b6d4', '#f59e0b', '#ec4899', '#3b82f6', '#22c55e']

async function request(path, options) {
  let response
  const controller = new AbortController()
  let timedOut = false
  const timeout = window.setTimeout(() => { timedOut = true; controller.abort() }, API_REQUEST_TIMEOUT_MS)
  try {
    response = await fetch(`${API}${path}`, { credentials: 'include', ...options, signal: options?.signal || controller.signal })
  } catch (cause) {
    if (timedOut) {
      const error = new Error(`FastAPI did not respond within ${API_REQUEST_TIMEOUT_MS} ms for ${path}. Check the backend process and port.`)
      error.name = 'RequestTimeoutError'
      error.timeoutError = true
      throw error
    }
    if (cause?.name === 'AbortError') {
      const error = new Error('This browser request was cancelled before the server confirmed its result.')
      error.name = 'RequestCancelledError'
      throw error
    }
    const error = new Error(`Cannot reach FastAPI at ${API}. Check that the backend is running and that CORS allows this page (${window.location.origin}).`)
    error.cause = cause
    error.networkError = true
    throw error
  } finally {
    window.clearTimeout(timeout)
  }
  const payload = await response.json().catch(() => ({}))
  if (!response.ok) {
    const detail = payload.detail
    const message = typeof detail === 'string' ? detail : detail?.message
      || (response.status === 404 ? `The requested API route or saved request was not found (${path}).`
        : `FastAPI returned HTTP ${response.status} for ${path}.`)
    const error = new Error(message)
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
  return <div className="chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={data} margin={{ top: 8, right: 12, left: -15, bottom: 20 }}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="department" tick={{ fontSize: 11 }} angle={-14} textAnchor="end" interval={0} /><YAxis allowDecimals={false} tick={{ fontSize: 11 }} /><Tooltip /><Bar dataKey="employees" name="Employees" fill="#8b5cf6" radius={[5, 5, 0, 0]} /></BarChart></ResponsiveContainer></div>
}

function GenderChart({ data }) {
  if (!data.length) return <InsufficientData detail="The batch needs a gender field with values." />
  return <div className="chart"><ResponsiveContainer width="100%" height="100%"><PieChart><Pie data={data} dataKey="employees" nameKey="gender" innerRadius={58} outerRadius={90} paddingAngle={4}>{data.map((item, index) => <Cell key={item.gender} fill={colors[index % colors.length]} />)}</Pie><Tooltip /></PieChart></ResponsiveContainer><div className="legend">{data.map((item, index) => <span key={item.gender}><i style={{ background: colors[index % colors.length] }} />{item.gender} · {item.employees}</span>)}</div></div>
}

function TrendChart({ data }) {
  if (!data.length) return <InsufficientData detail="The batch needs a date field for this trend." />
  const points = data.map((item) => ({ ...item, period: `${item.year}-${String(item.month).padStart(2, '0')}` }))
  return <div className="chart"><ResponsiveContainer width="100%" height="100%"><AreaChart data={points} margin={{ top: 10, right: 12, left: -15, bottom: 5 }}><defs><linearGradient id="headcount" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#8b5cf6" stopOpacity={0.25} /><stop offset="95%" stopColor="#8b5cf6" stopOpacity={0} /></linearGradient></defs><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="period" tick={{ fontSize: 11 }} /><YAxis allowDecimals={false} tick={{ fontSize: 11 }} /><Tooltip /><Area type="monotone" dataKey="employees" stroke="#8b5cf6" fill="url(#headcount)" strokeWidth={2} /></AreaChart></ResponsiveContainer></div>
}

function LocationChart({ data }) {
  if (!data.length) return <InsufficientData detail="The batch needs a location, city, office, or site field." />
  return <div className="chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={data} margin={{ top: 8, right: 12, left: -15, bottom: 25 }}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="location" tick={{ fontSize: 10 }} angle={-14} textAnchor="end" interval={0} /><YAxis allowDecimals={false} tick={{ fontSize: 11 }} /><Tooltip /><Bar dataKey="employees" name="Employees" fill="#06b6d4" radius={[5, 5, 0, 0]} /></BarChart></ResponsiveContainer></div>
}

function EmploymentStatusChart({ data }) {
  if (!data.length) return <InsufficientData detail="The batch needs an employment-status field or attrition values." />
  return <div className="chart"><ResponsiveContainer width="100%" height="100%"><PieChart><Pie data={data} dataKey="employees" nameKey="status" innerRadius={54} outerRadius={88} paddingAngle={4}>{data.map((item, index) => <Cell key={item.status} fill={colors[index % colors.length]} />)}</Pie><Tooltip /></PieChart></ResponsiveContainer><div className="legend">{data.map((item, index) => <span key={item.status}><i style={{ background: colors[index % colors.length] }} />{item.status} · {item.employees}</span>)}</div></div>
}

function HiringTrendChart({ data }) {
  if (!data.length) return <InsufficientData detail="The batch needs a hire date, date of hire, joining date, or start date." />
  const points = data.map((item) => ({ ...item, period: `${item.year}-${String(item.month).padStart(2, '0')}` }))
  return <div className="chart"><ResponsiveContainer width="100%" height="100%"><AreaChart data={points} margin={{ top: 10, right: 12, left: -15, bottom: 5 }}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="period" tick={{ fontSize: 11 }} /><YAxis allowDecimals={false} tick={{ fontSize: 11 }} /><Tooltip /><Area type="monotone" dataKey="hires" stroke="#8b5cf6" fill="#8b5cf6" fillOpacity={0.35} strokeWidth={2} /></AreaChart></ResponsiveContainer></div>
}

function YearlyHiringChart({ data }) {
  if (!data.length) return <InsufficientData detail="The batch needs a hire date, date of hire, joining date, or start date." />
  return <div className="chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={data} margin={{ top: 8, right: 12, left: -15, bottom: 5 }}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="year" tick={{ fontSize: 11 }} /><YAxis allowDecimals={false} tick={{ fontSize: 11 }} /><Tooltip /><Bar dataKey="hires" name="Hires" fill="#8b5cf6" radius={[5, 5, 0, 0]} /></BarChart></ResponsiveContainer></div>
}

function AttendanceChart({ data }) {
  if (!data.length) return <InsufficientData detail="The batch needs attendance status or attendance hours fields." />
  return <div className="chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={data} margin={{ top: 8, right: 12, left: -15, bottom: 5 }}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="status" tick={{ fontSize: 10 }} /><YAxis allowDecimals={false} tick={{ fontSize: 11 }} /><Tooltip /><Bar dataKey="records" name="Records" fill="#06b6d4" radius={[5, 5, 0, 0]} /></BarChart></ResponsiveContainer></div>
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

function UploadPage({ onUploaded, onBatchSelected, notify, batches, historyLoading, historyError, onRetryHistory, onMonitorBatch }) {
  const [files, setFiles] = useState([]); const [validated, setValidated] = useState([]); const [busy, setBusy] = useState(false); const [dragging, setDragging] = useState(false); const [pipelineStates, setPipelineStates] = useState({})
  const selectFiles = (incoming) => setFiles((current) => [...current, ...Array.from(incoming)])
  async function start(batchId) {
    setPipelineStates((current) => ({ ...current, [batchId]: { status: 'SUBMITTING' } }))
    onBatchSelected(batchId)
    try {
      const result = await request(`/api/batches/${batchId}/run`, { method: 'POST' })
      setPipelineStates((current) => ({ ...current, [batchId]: { status: result.status || 'QUEUED', orchestrator: result.orchestrator } }))
      onUploaded(batchId)
    } catch (error) {
      setPipelineStates((current) => ({ ...current, [batchId]: { status: 'SUBMISSION_FAILED', error: error.message } }))
      notify(`Could not start batch ${batchId.slice(0, 8)}: ${error.message}`, true)
    }
  }
  async function validate() {
    if (!files.length) return
    setBusy(true); setValidated([])
    try {
      const body = new FormData(); files.forEach((file) => body.append('files', file))
      const result = await request('/api/uploads', { method: 'POST', body })
      setValidated(result.uploads); setFiles([])
      const batchId = result.uploads.at(-1)?.batch_id
      if (batchId) { onBatchSelected(batchId); onUploaded(batchId) }
      notify(`${result.uploads.length} file${result.uploads.length === 1 ? '' : 's'} validated. Starting the existing pipeline.`)
      await Promise.all(result.uploads.map((item) => start(item.batch_id)))
    }
    catch (error) { notify(error.message, true) } finally { setBusy(false) }
  }
  const activeStatuses = new Set(['SUBMITTING', 'QUEUED', 'PROCESSING', 'BRONZE_RUNNING', 'SILVER_RUNNING', 'GOLD_RUNNING'])
  const activeBatchIds = Object.entries(pipelineStates).filter(([, value]) => activeStatuses.has(value.status)).map(([batchId]) => batchId)
  const activeBatchKey = activeBatchIds.join(',')
  useEffect(() => {
    const batchIds = activeBatchKey ? activeBatchKey.split(',') : []
    if (!batchIds.length) return undefined
    let cancelled = false
    let polling = false
    const poll = async () => {
      if (polling) return
      polling = true
      const updates = await Promise.all(batchIds.map(async (batchId) => {
        try { return [batchId, await request(`/api/batches/${batchId}`)] }
        catch (error) { return [batchId, { status: 'STATUS_UNAVAILABLE', error: error.message }] }
      }))
      polling = false
      if (cancelled) return
      let completed = false
      setPipelineStates((current) => {
        const next = { ...current }
        for (const [batchId, batch] of updates) {
          if (batch.status === 'STATUS_UNAVAILABLE') next[batchId] = { ...current[batchId], status_error: batch.error }
          else {
            next[batchId] = { ...batch, error: batch.error_details || undefined, status_error: undefined }
            if (['SUCCEEDED', 'FAILED'].includes(batch.status) && !['SUCCEEDED', 'FAILED'].includes(current[batchId]?.status)) completed = true
          }
        }
        return next
      })
      if (completed) onUploaded()
    }
    poll()
    const timer = window.setInterval(poll, 2500)
    return () => { cancelled = true; window.clearInterval(timer) }
  }, [activeBatchKey, onUploaded])
  const labels = { SUBMITTING: 'Submitting to pipeline…', QUEUED: 'Queued', PROCESSING: 'Processing', BRONZE_RUNNING: 'Loading Bronze', SILVER_RUNNING: 'Transforming Silver', GOLD_RUNNING: 'Building Gold', SUCCEEDED: 'Processing complete · stored in Snowflake', FAILED: 'Processing failed', SUBMISSION_FAILED: 'Could not submit pipeline', STATUS_UNAVAILABLE: 'Status temporarily unavailable' }
  return <><section className="page-intro"><div className="eyebrow">MULTI-FORMAT INGESTION</div><h2>Upload workforce data</h2><p>Validate the schema and preview source records before starting Snowflake processing.</p></section>
    <section className="panel"><div className="panel-heading"><div><h3>Previously uploaded files</h3><p>Saved batch history for your account · returning here never uploads or processes a file</p></div><button className="button button-outline" onClick={onRetryHistory} disabled={historyLoading}>{historyLoading ? 'Refreshing…' : 'Refresh history'}</button></div>
      {historyError ? <div className="error-box">{historyError} <button className="button button-outline" onClick={onRetryHistory} disabled={historyLoading}>Retry</button></div> : historyLoading && !batches.length ? <Empty>Loading your saved upload history…</Empty> : batches.length ? <div className="table-wrap"><table><thead><tr><th>File</th><th>Format</th><th>Uploaded</th><th>Batch ID</th><th>Status</th><th>Source</th><th>Valid</th><th>Rejected</th><th>Duplicates</th><th></th></tr></thead><tbody>{batches.map((batch) => <tr key={batch.batch_id}><td><span className="file-name">{batch.source_file}</span></td><td><span className="format-tag">{batch.file_format}</span></td><td>{batch.created_at ? new Date(batch.created_at).toLocaleString() : '—'}</td><td><code>{batch.batch_id}</code></td><td><Status value={batch.status} /></td><td>{batch.total_records == null ? '—' : Number(batch.total_records).toLocaleString()}</td><td>{batch.silver_valid_records == null ? '—' : Number(batch.silver_valid_records).toLocaleString()}</td><td>{batch.rejected_records == null ? '—' : Number(batch.rejected_records).toLocaleString()}</td><td>{batch.duplicate_records == null ? '—' : Number(batch.duplicate_records).toLocaleString()}</td><td><button className="button button-outline" onClick={() => onMonitorBatch(batch.batch_id)}>Monitor</button></td></tr>)}</tbody></table></div> : <Empty>No previous uploads are available for this account. Choose a file below to upload a new dataset.</Empty>}
    </section>
    <section className={`dropzone ${dragging ? 'dropzone-active' : ''}`} onDragOver={(event) => { event.preventDefault(); setDragging(true) }} onDragLeave={() => setDragging(false)} onDrop={(event) => { event.preventDefault(); setDragging(false); selectFiles(event.dataTransfer.files) }}><input id="file-picker" type="file" multiple accept=".csv,.xlsx,.xls,.json,.parquet" onChange={(event) => selectFiles(event.target.files)} /><div className="upload-icon">↑</div><h3>Drop files here to begin</h3><p>Choose up to 10 files at once</p><div className="format-pills" aria-label="Supported file formats"><span>CSV</span><span>Excel</span><span>JSON</span><span>Parquet</span></div><label className="button button-outline" htmlFor="file-picker">Browse files</label></section>
    {files.length > 0 && <section className="panel file-queue"><div className="panel-heading"><div><h3>Ready to validate</h3><p>{files.length} selected</p></div><button className="button button-primary" onClick={validate} disabled={busy}>{busy ? 'Validating…' : 'Validate and preview'}</button></div>{files.map((file, index) => <div className="queue-row" key={`${file.name}-${index}`}><span className="format-tag">{file.name.split('.').pop().toUpperCase()}</span><span>{file.name}</span><small>{(file.size / 1024 / 1024).toFixed(2)} MB</small></div>)}</section>}
    {validated.map((item) => { const state = pipelineStates[item.batch_id] || { status: 'VALIDATED' }; const prof = item.profile; const inc = prof?.inconsistent_formats || {}; const formatIssueCount = (inc.mixed_case_columns?.length || 0) + (inc.mixed_date_columns?.length || 0) + (inc.special_character_columns?.length || 0) + (inc.mixed_numeric_columns?.length || 0); return <section className="panel preview-panel" key={item.batch_id}><div className="panel-heading"><div><h3>{item.file_name}</h3><p>{item.total_records.toLocaleString()} records · {item.columns.length} detected columns · {item.dataset_type || prof?.dataset_type || 'generic'} · Batch {item.batch_id.slice(0, 8)}</p></div><Status value={state.status} /></div><p className="table-caption">{labels[state.status] || state.status}{state.orchestrator ? ` · ${state.orchestrator}` : ''}{state.status_error ? ' · Checking status again…' : ''}</p>{state.status_error && <div className="error-box">Could not refresh pipeline status: {state.status_error}</div>}{state.error && <div className="error-box">{state.error}</div>}{['SUBMISSION_FAILED', 'FAILED'].includes(state.status) && <button className="button button-outline" onClick={() => start(item.batch_id)}>Retry pipeline</button>}{prof && <div className="metric-grid" style={{ marginTop: 12, marginBottom: 12 }}><Metric label="Rows profiled" value={Number(prof.total_rows || 0).toLocaleString()} hint="Full dataset inspected" /><Metric label="Columns" value={Number(prof.total_columns || 0).toLocaleString()} hint={prof.dataset_type || 'generic'} /><Metric label="Missing cells" value={Number(prof.total_missing_values || 0).toLocaleString()} hint={`${Object.keys(prof.missing_by_column || {}).length} affected columns`} /><Metric label="Duplicates" value={Number(prof.duplicate_rows || 0).toLocaleString()} hint="Detected before Silver" /><Metric label="Invalid rows" value={Number(prof.invalid_records || 0).toLocaleString()} hint={`${Object.keys(prof.invalid_by_reason || {}).length} issue types`} /><Metric label="Format issues" value={formatIssueCount.toLocaleString()} hint="Case, date, symbol, or type" /></div>}<div className="column-tags">{item.columns.map((column) => <span key={column}>{column} · {item.schema?.[column.replace(/([a-z0-9])([A-Z])/g, '$1_$2').replace(/[^A-Za-z0-9]+/g, '_').replace(/^_|_$/g, '').toLowerCase()] || 'UNKNOWN'}</span>)}</div><DataTable rows={item.preview} /></section> })}
  </>
}

function DataTable({ rows, maxRows = 20 }) {
  if (!rows?.length) return <Empty>Preview is empty.</Empty>
  const columns = Object.keys(rows[0])
  return <div className="table-wrap"><table><thead><tr>{columns.map((key) => <th key={key}>{key}</th>)}</tr></thead><tbody>{rows.slice(0, maxRows).map((row, index) => <tr key={index}>{columns.map((key) => <td key={key}>{row[key] == null ? '—' : typeof row[key] === 'object' ? JSON.stringify(row[key]) : String(row[key])}</td>)}</tr>)}</tbody></table></div>
}

function PipelinePage({ batches, selectedBatchId, onSelectBatch }) {
  const stages = ['VALIDATED', 'BRONZE_RUNNING', 'SILVER_RUNNING', 'GOLD_RUNNING', 'SUCCEEDED']
  return <><section className="page-intro"><div className="eyebrow">LIVE ORCHESTRATION</div><h2>Pipeline monitor</h2><p>Batch states and row counts are read from the Snowflake control table.</p></section>{batches.length ? batches.map((batch) => <section className="panel pipeline-card" key={batch.batch_id}><div className="panel-heading"><div><h3>{batch.source_file}</h3><p>{batch.batch_id} · {batch.file_format} · {batch.dataset_type || 'schema pending'} · uploaded {batch.created_at ? new Date(batch.created_at).toLocaleString() : 'time unavailable'}</p></div><div className="top-actions"><Status value={batch.status} /><button className="button button-outline" onClick={() => onSelectBatch(batch.batch_id)}>{selectedBatchId === batch.batch_id ? 'Selected batch' : 'Select batch'}</button></div></div><div className="stage-track">{stages.map((stage, index) => { const current = stages.indexOf(batch.status); const complete = batch.status === 'SUCCEEDED' || current > index; const active = stage === batch.status; return <div className={`stage ${complete ? 'stage-complete' : ''} ${active ? 'stage-active' : ''}`} key={stage}><span>{complete ? '✓' : index + 1}</span><small>{stage.replace('_', ' ')}</small></div> })}</div><div className="pipeline-counts"><span>Source <b>{batch.total_records ?? '—'}</b></span><span>Bronze <b>{batch.bronze_records ?? '—'}</b></span><span>Silver valid <b>{batch.silver_valid_records ?? '—'}</b></span><span>Rejected <b>{batch.rejected_records ?? '—'}</b></span><span>Duplicates <b>{batch.duplicate_records ?? '—'}</b></span><span>Gold <b>{batch.gold_records ?? '—'}</b></span></div>{batch.error_details && <div className="error-box">{batch.error_details}</div>}</section>) : <Empty>Upload a file to see its pipeline stages.</Empty>}</>
}

function GoldCsvDownload({ table, batchId }) {
  const [status, setStatus] = useState('')
  const [busy, setBusy] = useState(false)
  const url = `${API}/api/warehouse/gold-export/${encodeURIComponent(table)}?batch_id=${encodeURIComponent(batchId)}`

  async function download() {
    setStatus('')
    if (!window.showSaveFilePicker) {
      const link = document.createElement('a')
      link.href = url
      link.download = `${table}.csv`
      link.click()
      setStatus('Download requested. Check your browser downloads for progress.')
      return
    }
    let writable
    try {
      const file = await window.showSaveFilePicker({ suggestedName: `${table}.csv`, types: [{ description: 'CSV file', accept: { 'text/csv': ['.csv'] } }] })
      setBusy(true)
      setStatus('Preparing Gold export…')
      const response = await fetch(url, { credentials: 'include' })
      if (!response.ok) {
        const body = await response.json().catch(() => ({}))
        throw new Error(typeof body.detail === 'string' ? body.detail : `Export failed (HTTP ${response.status}).`)
      }
      if (!response.body) throw new Error('The browser could not read the export stream.')
      writable = await file.createWritable()
      await response.body.pipeTo(writable)
      setStatus('CSV download completed.')
    } catch (error) {
      if (error.name !== 'AbortError') setStatus(`Export failed: ${error.message}`)
      else setStatus('Download cancelled.')
    } finally {
      setBusy(false)
    }
  }

  return <div className="top-actions">
    <button className="button button-outline" disabled={!batchId || busy} onClick={download}>{busy ? 'Downloading…' : 'Download Gold CSV'}</button>
    <span role="status">{status || (!batchId ? 'Select a batch to export.' : 'Exports the selected batch.')}</span>
  </div>
}

function WarehouseExplorerPage({ batchId, batches, onSelectBatch, quality }) {
  const [layer, setLayer] = useState('BRONZE')
  const [catalog, setCatalog] = useState(null)
  const [catalogError, setCatalogError] = useState('')
  const [catalogLoading, setCatalogLoading] = useState(false)
  const [selectedTable, setSelectedTable] = useState(null)
  const [preview, setPreview] = useState(null)
  const [previewError, setPreviewError] = useState('')
  const [offset, setOffset] = useState(0)
  const [compareMode, setCompareMode] = useState(false)
  const [comparison, setComparison] = useState(null)
  const [compareOffset, setCompareOffset] = useState(0)
  const [compareError, setCompareError] = useState('')

  const loadCatalog = useCallback(async () => {
    setCatalogLoading(true); setCatalogError('')
    try {
      const qs = batchId ? `?batch_id=${encodeURIComponent(batchId)}` : ''
      const data = await request(`/api/warehouse/tables${qs}`)
      setCatalog(data)
    } catch (exception) {
      setCatalogError(exception.message)
    } finally {
      setCatalogLoading(false)
    }
  }, [batchId])

  useEffect(() => { loadCatalog() }, [loadCatalog])

  const layerTables = useMemo(
    () => (catalog?.tables || []).filter((t) => t.schema === layer),
    [catalog, layer],
  )

  useEffect(() => {
    if (!layerTables.length) { setSelectedTable(null); return }
    if (!selectedTable || selectedTable.schema !== layer || !layerTables.some((t) => t.table === selectedTable.table)) {
      setSelectedTable(layerTables[0])
      setOffset(0)
    }
  }, [layer, layerTables, selectedTable])

  useEffect(() => {
    if (!selectedTable || compareMode) return undefined
    let active = true
    const qs = new URLSearchParams({ limit: '50', offset: String(offset) })
    if (batchId && selectedTable.batch_scoped) qs.set('batch_id', batchId)
    request(`/api/warehouse/tables/${encodeURIComponent(selectedTable.schema)}/${encodeURIComponent(selectedTable.table)}?${qs}`)
      .then((res) => { if (active) { setPreview(res); setPreviewError('') } })
      .catch((exception) => { if (active) setPreviewError(exception.message) })
    return () => { active = false }
  }, [selectedTable, offset, batchId, compareMode])

  useEffect(() => {
    if (!compareMode) return undefined
    let active = true
    const qs = new URLSearchParams({ limit: '50', offset: String(compareOffset) })
    if (batchId) qs.set('batch_id', batchId)
    request(`/api/warehouse/compare-bronze-silver?${qs}`)
      .then((res) => { if (active) { setComparison(res); setCompareError('') } })
      .catch((exception) => { if (active) setCompareError(exception.message) })
    return () => { active = false }
  }, [compareMode, compareOffset, batchId])

  const batch = batches.find((b) => b.batch_id === batchId)
  const layerMeta = {
    BRONZE: { title: 'Bronze – Raw Tables', desc: 'Immutable uploaded source records and raw ingestion tables.' },
    SILVER: { title: 'Silver – Cleaned Tables', desc: 'Standardized, validated records, quality metrics, and audit trail.' },
    GOLD: { title: 'Gold – Analytics Tables', desc: 'Star-schema facts, dimensions, surrogate keys, and SCD relationships.' },
  }
  const activeRelationships = (catalog?.relationships || []).filter((r) =>
    layer === 'GOLD' ? r.from.startsWith('GOLD.') || r.to.startsWith('GOLD.') : true,
  )

  return <>
    <section className="page-intro">
      <div className="eyebrow">WAREHOUSE EXPLORER · WORKFORCE_HR_DW</div>
      <h2>Warehouse Explorer</h2>
      <p>Inspect live Snowflake tables, schemas, keys, row counts, relationships, and Bronze-vs-Silver cleaning differences.</p>
    </section>

    <section className="panel filter-panel">
      <label>Dataset / batch
        <select value={batchId} onChange={(e) => onSelectBatch(e.target.value)}>
          <option value="">All accessible / latest batch</option>
          {batches.map((b) => <option key={b.batch_id} value={b.batch_id}>{b.source_file} · {b.status} · {b.batch_id.slice(0, 8)}</option>)}
        </select>
      </label>
      <div className="top-actions" style={{ gap: 8 }}>
        {['BRONZE', 'SILVER', 'GOLD'].map((name) => (
          <button key={name} className={`button ${!compareMode && layer === name ? 'button-primary' : 'button-outline'}`} onClick={() => { setCompareMode(false); setLayer(name) }}>{name === 'BRONZE' ? 'Bronze – Raw' : name === 'SILVER' ? 'Silver – Cleaned' : 'Gold – Analytics'}</button>
        ))}
        <button className={`button ${compareMode ? 'button-primary' : 'button-outline'}`} onClick={() => setCompareMode((v) => !v)}>Compare Bronze vs Silver</button>
        <button className="button button-outline" onClick={loadCatalog} disabled={catalogLoading}>{catalogLoading ? 'Refreshing…' : '↻ Refresh metadata'}</button>
      </div>
    </section>

    {batch && <div className="metric-grid">
      <Metric label="Dataset" value={batch.source_file} hint={`Batch ${batch.batch_id.slice(0, 8)} · ${batch.file_format}`} />
      <Metric label="Status" value={batch.status} hint={batch.created_at ? `Uploaded ${new Date(batch.created_at).toLocaleString()}` : 'Upload batch'} />
      <Metric label="Bronze / Total rows" value={Number(batch.bronze_records ?? batch.total_records ?? 0).toLocaleString()} hint="Raw source records" />
      <Metric label="Silver valid / Gold" value={`${Number(batch.silver_valid_records ?? 0).toLocaleString()} / ${Number(batch.gold_records ?? 0).toLocaleString()}`} hint={`${Number(batch.rejected_records ?? 0)} rejected · ${Number(batch.duplicate_records ?? 0)} duplicates`} />
    </div>}

    {layer === 'SILVER' && quality?.cleaning_summary && !compareMode && <section className="panel">
      <div className="panel-heading"><div><h3>Silver cleaning & validation summary</h3><p>Verified counts for the selected batch</p></div></div>
      <div className="metric-grid">
        <Metric label="Corrected values" value={Number(quality.transformation_audit_counts?.CORRECTED ?? 0).toLocaleString()} hint="Audited transformations" />
        <Metric label="Rejected records" value={Number(quality.rejected_records ?? 0).toLocaleString()} hint="Invalid + duplicate" />
        <Metric label="Flagged for review" value={Number(quality.cleaning_summary?.values_flagged_for_review ?? 0).toLocaleString()} hint="Uncertain values kept unchanged" />
        <Metric label="Quality score" value={`${quality.quality_percentage ?? 0}%`} hint={`${Number(quality.missing_values ?? 0)} missing cells`} />
      </div>
    </section>}

    {catalogError && <div className="error-box">{catalogError}</div>}

    {compareMode ? (
      <section className="panel">
        <div className="panel-heading"><div><h3>Bronze vs Silver row comparison</h3><p>Immutable raw records alongside cleaned Silver records · Batch {comparison?.batch_id?.slice(0, 8) || '—'}</p></div></div>
        {compareError ? <div className="error-box">{compareError}</div> : comparison ? <>
          <div className="table-wrap"><table><thead><tr><th>Row #</th><th>Status</th><th>Changed fields</th><th>Raw Bronze values</th><th>Cleaned Silver values</th><th>Reject reasons</th></tr></thead><tbody>
            {(comparison.rows || []).map((row) => <tr key={row.source_row_number}>
              <td>{row.source_row_number}</td>
              <td><Status value={row.row_status} /></td>
              <td>{row.changed_count ? row.changed_fields.map((f) => `${f.field}: ${String(f.raw)} → ${String(f.cleaned)}`).join(' · ') : 'No changes'}</td>
              <td><code style={{ whiteSpace: 'pre-wrap', fontSize: 10 }}>{JSON.stringify(row.raw_data)}</code></td>
              <td><code style={{ whiteSpace: 'pre-wrap', fontSize: 10 }}>{JSON.stringify(row.clean_data)}</code></td>
              <td>{(row.reject_reasons || []).join(', ') || '—'}</td>
            </tr>)}
          </tbody></table></div>
          <div className="pager">
            <button className="button button-outline" disabled={!compareOffset} onClick={() => setCompareOffset(Math.max(0, compareOffset - 50))}>Previous</button>
            <span>{comparison.total ? `${compareOffset + 1}–${Math.min(compareOffset + 50, comparison.total)} of ${comparison.total}` : '0 rows'}</span>
            <button className="button button-outline" disabled={compareOffset + 50 >= comparison.total} onClick={() => setCompareOffset(compareOffset + 50)}>Next</button>
          </div>
        </> : <Empty>Loading Bronze vs Silver comparison…</Empty>}
      </section>
    ) : (
      <>
        <section className="panel">
          <div className="panel-heading"><div><h3>{layerMeta[layer].title}</h3><p>{layerMeta[layer].desc}</p></div></div>
          {layerTables.length ? <div className="table-wrap"><table><thead><tr><th>Table</th><th>Role</th><th>Data Source</th><th>Purpose</th><th>Rows</th><th>Columns</th><th>Primary Key</th><th>Foreign Keys</th><th></th></tr></thead><tbody>
            {layerTables.map((t) => <tr key={t.full_name} style={selectedTable?.table === t.table ? { background: 'rgba(99,102,241,0.08)' } : undefined}>
              <td><code>{t.table}</code></td>
              <td><span className="format-tag">{t.role}</span></td>
              <td><code>{t.data_source || '—'}</code></td>
              <td style={{ whiteSpace: 'normal', maxWidth: 260 }}>{t.purpose}</td>
              <td>{Number(t.row_count).toLocaleString()}</td>
              <td>{t.column_count}</td>
              <td>{(t.primary_key || []).join(', ') || '—'}</td>
              <td style={{ whiteSpace: 'normal', maxWidth: 240 }}>{(t.foreign_keys || []).join('; ') || '—'}</td>
              <td><button className="button button-outline" onClick={() => { setSelectedTable(t); setOffset(0) }}>Inspect</button></td>
            </tr>)}
          </tbody></table></div> : <Empty>{catalogLoading ? 'Discovering Snowflake tables…' : `No tables found in ${layer} schema.`}</Empty>}
        </section>

        {selectedTable && <section className="panel">
          <div className="panel-heading"><div><h3>{selectedTable.full_name}</h3><p>{selectedTable.purpose} · Source: {selectedTable.data_source || 'Snowflake'} · {selectedTable.column_count} columns · {preview ? `${preview.total_rows.toLocaleString()} rows` : 'loading…'}</p></div></div>
          {layer === 'GOLD' && <GoldCsvDownload key={`${selectedTable.table}-${batchId}`} table={selectedTable.table} batchId={batchId} />}
          <div className="table-wrap" style={{ marginBottom: 14 }}><table><thead><tr><th>Column Name</th><th>Data Type</th><th>Key</th><th>Nullable</th><th>Business Meaning</th></tr></thead><tbody>
            {(selectedTable.columns || []).map((c) => <tr key={c.name}>
              <td><code>{c.name}</code></td>
              <td><code>{c.type}</code></td>
              <td>{c.key ? <span className="format-tag">{c.key}</span> : '—'}</td>
              <td>{c.nullable === false ? 'NO' : 'YES'}</td>
              <td style={{ whiteSpace: 'normal' }}>{c.description || '—'}</td>
            </tr>)}
          </tbody></table></div>
          {previewError ? <div className="error-box">{previewError}</div> : preview ? <>
            <DataTable rows={preview.rows} maxRows={50} />
            <div className="pager">
              <button className="button button-outline" disabled={!offset} onClick={() => setOffset(Math.max(0, offset - 50))}>Previous</button>
              <span>{preview.total_rows ? `${offset + 1}–${Math.min(offset + 50, preview.total_rows)} of ${preview.total_rows}` : '0 rows'}</span>
              <button className="button button-outline" disabled={offset + 50 >= preview.total_rows} onClick={() => setOffset(offset + 50)}>Next</button>
            </div>
          </> : <Empty>Loading table preview…</Empty>}
        </section>}

        {layer === 'GOLD' && activeRelationships.length > 0 && <section className="panel">
          <div className="panel-heading"><div><h3>Gold star-schema & lineage relationships</h3><p>Documented relationships between Bronze, Silver, Fact, and Dimension tables</p></div></div>
          <DataTable rows={activeRelationships} maxRows={50} />
        </section>}
      </>
    )}
  </>
}

function LayerPage({ layer }) {
  const [data, setData] = useState(null); const [error, setError] = useState(''); const [offset, setOffset] = useState(0)
  useEffect(() => { let active = true; request(`/api/layers/${layer.toLowerCase()}?limit=50&offset=${offset}`).then((result) => { if (active) { setData(result); setError('') } }).catch((exception) => { if (active) setError(exception.message) }); return () => { active = false } }, [layer, offset])
  return <><section className="page-intro"><div className="eyebrow">SNOWFLAKE {layer.toUpperCase()}</div><h2>{layer} layer</h2><p>Paginated view of the application’s additive Snowflake table.</p></section><section className="panel">{error ? <div className="error-box">{error}</div> : data ? <><p className="table-caption">{data.total.toLocaleString()} rows · showing {data.rows.length} · source {layer === 'Bronze' ? 'BRONZE.APP_UPLOAD_RECORD' : layer === 'Silver' ? 'SILVER.APP_CLEAN_RECORD' : 'GOLD.APP_FACT_HR_RECORD'}</p><DataTable rows={data.rows} maxRows={50} /><div className="pager"><button className="button button-outline" disabled={!offset} onClick={() => setOffset(Math.max(0, offset - 50))}>Previous</button><span>{offset + 1}–{Math.min(offset + 50, data.total)} of {data.total}</span><button className="button button-outline" disabled={offset + 50 >= data.total} onClick={() => setOffset(offset + 50)}>Next</button></div></> : <Empty>Loading Snowflake rows…</Empty>}</section></>
}

function QualityPage({ report }) {
  if (!report) return <Empty>Loading Snowflake data quality…</Empty>
  const auditCounts = report.transformation_audit_counts || {}
  const summary = report.cleaning_summary || null
  const colSummaryRows = summary?.column_summary
    ? Object.entries(summary.column_summary).map(([column, stats]) => ({ column, ...stats }))
    : []
  return <><section className="page-intro"><div className="eyebrow">SILVER VALIDATION · BATCH {report.batch_id?.slice(0, 8) || '—'} · {report.batch_status || 'NO DATA'}</div><h2>Data quality</h2><p>Counts derived from this batch’s Bronze and Silver rows. Rejected rows include invalid and duplicate rows; valid + rejected must equal total.</p></section><div className="metric-grid"><Metric label="Total uploaded" value={report.total_records.toLocaleString()} hint="Rows retained in Bronze" /><Metric label="Valid records" value={report.valid_records.toLocaleString()} hint="Clean rows eligible for Gold" /><Metric label="Invalid records" value={report.invalid_records.toLocaleString()} hint="Silver validation failures" /><Metric label="Rejected records" value={report.rejected_records.toLocaleString()} hint="Invalid plus duplicate rows" /><Metric label="Duplicate IDs / rows" value={report.duplicate_records.toLocaleString()} hint="Duplicate rows rejected from Gold" /><Metric label="Missing values" value={report.missing_values.toLocaleString()} hint="Missing cells across the batch schema" /><Metric label="Invalid email records" value={report.invalid_email_records.toLocaleString()} hint="Invalid email formats" /><Metric label="Invalid date records" value={report.invalid_date_records.toLocaleString()} hint="Invalid date values" /><Metric label="Invalid salary records" value={report.invalid_salary_records.toLocaleString()} hint="Unparseable or negative salary values" /><Metric label="Invalid department / category" value={report.invalid_department_or_category_records.toLocaleString()} hint="Missing or invalid category values" /><Metric label="Data quality" value={`${report.quality_percentage}%`} hint={`${report.error_count.toLocaleString()} validation errors detected`} /></div>{summary && <section className="panel"><div className="panel-heading"><div><h3>Silver cleaning audit summary</h3><p>Special character cleanup, spelling standardization, and case normalization applied while keeping Bronze unchanged.</p></div></div><div className="metric-grid"><Metric label="Special chars cleaned" value={Number(summary.special_characters_corrected || 0).toLocaleString()} hint="Junk symbols removed" /><Metric label="Spelling corrected" value={Number(summary.spelling_corrections_applied || 0).toLocaleString()} hint="Curated HR dictionary & safe match" /><Metric label="Case standardized" value={Number(summary.case_standardizations_applied || 0).toLocaleString()} hint="Consistent display casing" /><Metric label="Flagged for review" value={Number(summary.values_flagged_for_review || 0).toLocaleString()} hint="Low-confidence labels kept unchanged" /></div>{colSummaryRows.length > 0 && <DataTable rows={colSummaryRows} maxRows={100} />}</section>}<section className="content-grid"><div className="panel"><div className="panel-heading"><div><h3>Validation errors</h3><p>Reason counts from Silver row-level validation</p></div></div><DataTable rows={report.errors_by_reason} /></div><div className="panel"><div className="panel-heading"><div><h3>Missing values by field</h3><p>Missing cells measured against the batch’s detected schema</p></div></div><DataTable rows={report.missing_by_column} /></div></section><section className="panel"><div className="panel-heading"><div><h3>Rejected records</h3><p>Employee ID, validation reason, and original source row · first 500 rows</p></div></div><DataTable rows={report.rejected_rows} maxRows={500} /></section><section className="panel"><div className="panel-heading"><div><h3>Standardization audit</h3><p>Original values, standardized values, applied rules and row validation status. Raw Bronze data remains unchanged.</p></div></div><p className="table-caption">{(auditCounts.CORRECTED || 0).toLocaleString()} corrected · {(auditCounts.REVIEW || 0).toLocaleString()} flagged for review · {(auditCounts.REJECTED || 0).toLocaleString()} changed values on rejected rows · {report.transformation_audit_total || 0} audit entries</p><DataTable rows={report.transformation_audit || []} maxRows={500} />{report.transformation_audit_truncated && <p className="table-caption">Showing the first 500 audit entries for this batch.</p>}</section><div className="table-caption">Count reconciliation: {report.reconciled ? 'passed' : 'does not reconcile'} · Total {report.total_records} = Valid {report.valid_records} + Rejected {report.rejected_records}</div></>
}

function AnalyticsPage({ analytics, filters, setFilters, reload }) {
  const fmtMoney = (val) => val == null ? '—' : Number(val).toLocaleString(undefined, { maximumFractionDigits: 2 })
  const locationSalaryRows = (analytics?.by_location || []).map((row) => ({
    location: row.location, employees: row.employees, average_salary: fmtMoney(row.average_salary),
    total_salary: fmtMoney(row.total_salary), min_salary: fmtMoney(row.min_salary), max_salary: fmtMoney(row.max_salary),
  }))
  const departmentSalaryRows = (analytics?.by_department || []).map((row) => ({
    department: row.department, employees: row.employees, average_salary: fmtMoney(row.average_salary),
    total_salary: fmtMoney(row.total_salary), min_salary: fmtMoney(row.min_salary), max_salary: fmtMoney(row.max_salary),
  }))
  return <>{analytics?.batch_status === 'FAILED' && <div className="error-box">Snowflake processing failed for this batch. See Data Pipeline Monitor for the recorded error.</div>}<section className="page-intro"><div className="eyebrow">GOLD DATA PRODUCTS · BATCH {analytics?.batch_id?.slice(0, 8) || '—'}</div><h2>Business analytics</h2><p>Server-side Snowflake Gold aggregations for the selected upload batch only.</p></section><section className="panel filter-panel"><label>Department<select value={filters.department} onChange={(event) => setFilters({ ...filters, department: event.target.value })}><option value="">All departments</option>{(analytics?.by_department || []).map((item) => <option key={item.department}>{item.department}</option>)}</select></label><label>Employee<select value={filters.employee} onChange={(event) => setFilters({ ...filters, employee: event.target.value })}><option value="">All employees</option>{(analytics?.employee_numbers || []).map((employee) => <option key={employee}>{employee}</option>)}</select></label><label>From<input type="date" value={filters.date_from} onChange={(event) => setFilters({ ...filters, date_from: event.target.value })} /></label><label>To<input type="date" value={filters.date_to} onChange={(event) => setFilters({ ...filters, date_to: event.target.value })} /></label><button className="button button-primary" onClick={reload}>Apply filters</button></section><div className="content-grid"><ChartCard title="Department workforce" subtitle="Distinct employee count"><DepartmentChart data={analytics?.by_department || []} /></ChartCard><ChartCard title="Employee location" subtitle="Distinct employee count by location"><LocationChart data={analytics?.by_location || []} /></ChartCard></div>{(locationSalaryRows.length > 0 || departmentSalaryRows.length > 0) && <div className="content-grid"><section className="panel"><div className="panel-heading"><div><h3>Location salary expenditure</h3><p>Headcount, average, total, min, and max salary from Gold</p></div></div><DataTable rows={locationSalaryRows} maxRows={50} /></section><section className="panel"><div className="panel-heading"><div><h3>Department salary expenditure</h3><p>Headcount, average, total, min, and max salary from Gold</p></div></div><DataTable rows={departmentSalaryRows} maxRows={50} /></section></div>}<div className="content-grid"><ChartCard title="Salary distribution" subtitle="Dynamic quartiles from this batch"><CompensationChart data={analytics?.salary_bands || []} /></ChartCard><ChartCard title="Gender distribution" subtitle="Selected batch Gold facts"><GenderChart data={analytics?.by_gender || []} /></ChartCard></div><div className="content-grid"><ChartCard title="Employment status" subtitle="Source status or attrition-derived status"><EmploymentStatusChart data={analytics?.by_employment_status || []} /></ChartCard><ChartCard title="Job role distribution" subtitle="Distinct employees in Gold"><JobChart data={analytics?.by_job_role || []} /></ChartCard></div><div className="content-grid"><ChartCard title="Monthly hiring trend" subtitle="Source hire or joining date"><HiringTrendChart data={analytics?.hiring_monthly || []} /></ChartCard><ChartCard title="Yearly hiring trend" subtitle="Source hire or joining date"><YearlyHiringChart data={analytics?.hiring_yearly || []} /></ChartCard></div><div className="content-grid"><ChartCard title="Attendance analytics" subtitle="Statuses and recorded hours"><AttendanceChart data={analytics?.attendance_by_status || []} /></ChartCard><ChartCard title="Leave analytics" subtitle="Leave status, type, and days"><LeaveChart data={analytics?.leave_analytics || []} /></ChartCard></div><ChartCard title="Workforce snapshot trend" subtitle="Dated Gold records"><TrendChart data={analytics?.monthly_trends || []} /></ChartCard></>
}

function JobChart({ data }) {
  if (!data.length) return <Empty>No job-role data is available.</Empty>
  return <div className="chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={data} layout="vertical" margin={{ top: 5, right: 20, left: 20, bottom: 5 }}><CartesianGrid strokeDasharray="3 3" horizontal={false} /><XAxis type="number" allowDecimals={false} /><YAxis type="category" dataKey="job_role" width={130} tick={{ fontSize: 11 }} /><Tooltip /><Bar dataKey="employees" fill="#06b6d4" radius={[0, 5, 5, 0]} /></BarChart></ResponsiveContainer></div>
}

function CompensationChart({ data }) {
  if (!data.length) return <InsufficientData detail="The batch needs a valid salary field." />
  return <div className="chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={data} margin={{ top: 8, right: 12, left: -15, bottom: 15 }}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="band" tick={{ fontSize: 10 }} /><YAxis allowDecimals={false} tick={{ fontSize: 11 }} /><Tooltip /><Bar dataKey="records" name="Records" fill="#f59e0b" radius={[5, 5, 0, 0]} /></BarChart></ResponsiveContainer></div>
}

function AnalystResult({ evidence }) {
  if (Array.isArray(evidence?.steps)) return <div className="chat-result-steps">{evidence.steps.map((step, index) => <section className="chat-result-step" key={`${index}-${step.label}`}><strong>{step.label || `Analysis ${index + 1}`}</strong><AnalystResult evidence={step.result} /></section>)}</div>
  const rows = Array.isArray(evidence?.rows) ? evidence.rows : []
  if (!rows.length) return null
  const keys = Array.isArray(evidence.columns) && evidence.columns.length
    ? evidence.columns
    : Object.keys(rows[0])
  const groupKey = keys.find((key) => key.startsWith('group_')) || keys[0]
  const isNumericCol = (key) => key !== groupKey && rows.some((row) => row[key] != null && row[key] !== '' && Number.isFinite(Number(row[key])))
  const metricKeys = keys.filter(isNumericCol).slice(0, 2)
  const metricKey = keys.find((key) => key.startsWith('metric_')) || metricKeys[0]
  const humanize = (raw) => String(raw).replaceAll('_', ' ').replace(/\b\w/g, (ch) => ch.toUpperCase())
  const labelFor = (key) => {
    const mapped = evidence?.column_labels?.[key]
    if (mapped) return humanize(mapped)
    const gMatch = /^group_(\d+)$/.exec(key)
    if (gMatch && Array.isArray(evidence?.group_by)) {
      const col = evidence.group_by[Number(gMatch[1]) - 1]
      if (col) return humanize(col)
    }
    return humanize(key)
  }
  const formatCell = (value) => {
    if (value == null || value === '') return '—'
    if (typeof value === 'number') return Number.isInteger(value) ? value.toLocaleString() : value.toLocaleString(undefined, { maximumFractionDigits: 2 })
    return String(value)
  }
  const chartType = evidence.chart_type
  const angleLabels = rows.length > 5
  return <div className="chat-result">
    {(chartType === 'bar' || chartType === 'line' || chartType === 'pie') && metricKey && <div className="chat-result-chart" aria-label={`${chartType} chart of ${labelFor(metricKey)} by ${labelFor(groupKey)}`}>
      <ResponsiveContainer width="100%" height="100%">
        {chartType === 'line'
          ? <LineChart data={rows} margin={{ top: 8, right: 16, left: 4, bottom: angleLabels ? 24 : 8 }}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey={groupKey} tick={{ fontSize: 11 }} interval={0} angle={angleLabels ? -18 : 0} textAnchor={angleLabels ? 'end' : 'middle'} height={angleLabels ? 48 : 30} /><YAxis tick={{ fontSize: 11 }} /><Tooltip /><Line type="monotone" dataKey={metricKey} name={labelFor(metricKey)} stroke="#3b82f6" /></LineChart>
          : chartType === 'pie'
            ? <PieChart><Tooltip /><Pie data={rows} dataKey={metricKey} nameKey={groupKey} outerRadius="78%">{rows.map((row, index) => <Cell key={`${row[groupKey]}-${index}`} fill={colors[index % colors.length]} />)}</Pie></PieChart>
            : <BarChart data={rows} margin={{ top: 8, right: 16, left: 4, bottom: angleLabels ? 24 : 8 }}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey={groupKey} tick={{ fontSize: 11 }} interval={0} angle={angleLabels ? -18 : 0} textAnchor={angleLabels ? 'end' : 'middle'} height={angleLabels ? 48 : 30} /><YAxis tick={{ fontSize: 11 }} /><Tooltip />{(metricKeys.length ? metricKeys : [metricKey]).map((key, idx) => <Bar key={key} dataKey={key} name={labelFor(key)} fill={colors[idx % colors.length]} radius={[4, 4, 0, 0]} />)}</BarChart>}
      </ResponsiveContainer>
    </div>}
    <div className="chat-result-table-wrap"><table className="chat-result-table"><thead><tr>{keys.map((key) => <th key={key}>{labelFor(key)}</th>)}</tr></thead><tbody>{rows.map((row, index) => <tr key={index}>{keys.map((key) => <td key={key}>{formatCell(row[key])}</td>)}</tr>)}</tbody></table></div>
  </div>
}

function AnalystChatPage({ batchId, batches, selectedConversationId, onConversationSelected, onBatchSelected }) {
  const [messages, setMessages] = useState([])
  const [question, setQuestion] = useState('')
  const [conversationId, setConversationId] = useState(null)
  const [suggestions, setSuggestions] = useState([])
  const [suggestionsError, setSuggestionsError] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [history, setHistory] = useState([])
  const [historyBusy, setHistoryBusy] = useState(false)
  const [jobStage, setJobStage] = useState('')
  const [conversationDatasetUnavailable, setConversationDatasetUnavailable] = useState(false)
  const activeBatchId = useRef(batchId)
  const requestInFlight = useRef(false)
  const restoreGeneration = useRef(0)
  const mounted = useRef(true)
  activeBatchId.current = batchId
  const batch = batches.find((item) => item.batch_id === batchId)

  useEffect(() => {
    mounted.current = true
    return () => { mounted.current = false }
  }, [])

  async function loadHistory() {
    setHistoryBusy(true)
    try { const data=await request('/api/ai/conversations'); setHistory(data.conversations || []); setError('') }
    catch (exception) { setError(`Chat history unavailable: ${exception.message}`) }
    finally { setHistoryBusy(false) }
  }
  useEffect(() => { loadHistory() }, [])

  const restoreConversation = useCallback(async (id) => {
    const generation = ++restoreGeneration.current
    setBusy(true); setError(''); setConversationDatasetUnavailable(false)
    try {
      const data = await request(`/api/ai/conversations/${encodeURIComponent(id)}`)
      if (generation !== restoreGeneration.current) return
      if (data.conversation_id !== id || !data.batch_id) throw new Error('The saved conversation has incomplete dataset information.')
      setConversationId(data.conversation_id)
      setMessages((data.messages || []).map((message) => ({ role: message.role, text: message.status === 'incomplete' ? `${message.content}\n\nModel unavailable; this answer used a validated fallback.` : message.content, evidence: message.evidence?.supporting_data || message.evidence })))
      onConversationSelected(data.conversation_id)
      onBatchSelected(data.batch_id)
      try {
        const batchData = await request(`/api/batches/${encodeURIComponent(data.batch_id)}`)
        if (batchData.batch_id !== data.batch_id) throw new Error('Dataset identity did not match the saved conversation.')
      } catch (batchError) {
        if (batchError.status === 404) {
          setConversationDatasetUnavailable(true)
          setError('The saved transcript was restored, but its original dataset is unavailable or is no longer accessible to this account. Start a New Chat to select another dataset.')
          return
        }
        setError(`The saved transcript was restored, but dataset availability could not be verified: ${batchError.message}`)
        return
      }
      if (generation !== restoreGeneration.current) return
      setError('')
    } catch (exception) {
      if (generation !== restoreGeneration.current) return
      setConversationId(null); setMessages([]); onConversationSelected(''); setConversationDatasetUnavailable(false)
      setError(`Could not restore conversation: ${exception.message}`)
    } finally {
      if (generation === restoreGeneration.current) setBusy(false)
    }
  }, [onBatchSelected, onConversationSelected])

  useEffect(() => {
    if (selectedConversationId === conversationId) return
    if (selectedConversationId) restoreConversation(selectedConversationId)
    else { restoreGeneration.current += 1; setConversationId(null); setMessages([]); setError(''); setConversationDatasetUnavailable(false) }
  }, [selectedConversationId, conversationId, restoreConversation])

  useEffect(() => {
    setSuggestions([]); setSuggestionsError('')
    if (!batchId) return
    let active = true
    request(`/api/ai/suggested-questions/${encodeURIComponent(batchId)}`)
      .then((result) => { if (active) { setSuggestions(result.suggested_questions || []); setSuggestionsError('') } })
      .catch((exception) => { if (active) setSuggestionsError(exception.message) })
    return () => { active = false }
  }, [batchId])

  async function sendQuestion(value = question) {
    const text = value.trim()
    if (!text || !batchId || busy || conversationDatasetUnavailable || requestInFlight.current) return
    setError(''); setMessages((current) => [...current, { role: 'user', text }]); setQuestion(''); setBusy(true)
    requestInFlight.current = true
    try {
      const requestId = globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(16).slice(2)}`
      const body = JSON.stringify({ batch_id: batchId, question: text, conversation_id: conversationId, request_id: requestId })
      const submit = () => request('/api/ai/chat/jobs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body })
      let job
      try { job = await submit() }
      catch (submitError) {
        if (!submitError.networkError) throw submitError
        await new Promise((resolve) => window.setTimeout(resolve, 500))
        job = await submit()
      }
      setJobStage(job.stage || 'Understanding your question…')
      let pollFailures = 0
      let pollAttempt = 0
      while (['queued', 'running'].includes(job.status)) {
        if (!mounted.current || activeBatchId.current !== batchId) return
        const pollDelayMs = pollAttempt < 3 ? 200 : pollAttempt < 8 ? 400 : 700
        pollAttempt += 1
        await new Promise((resolve) => window.setTimeout(resolve, pollDelayMs))
        try {
          job = await request(`/api/ai/chat/jobs/${encodeURIComponent(requestId)}`)
          pollFailures = 0
          setJobStage(job.stage || 'Analyzing the selected dataset…')
        } catch (pollError) {
          if (pollError.status === 404) {
            throw new Error('This analyst request is no longer available. Submit the question again; no result was reported as successful.')
          }
          pollFailures += 1
          setJobStage(`Connection interrupted; checking the same request again (${pollFailures})…`)
          await new Promise((resolve) => window.setTimeout(resolve, Math.min(5000, 500 * pollFailures)))
        }
      }
      if (!mounted.current || activeBatchId.current !== batchId) return
      if (job.status !== 'completed' || !job.result) {
        const detail = job.error
        throw new Error(typeof detail === 'string' ? detail : detail?.message || 'The analyst request failed. See backend logs for details.')
      }
      const result = job.result
      if (!mounted.current || activeBatchId.current !== batchId) return
       setConversationId(result.conversation_id || null); onConversationSelected(result.conversation_id || null)
      setMessages((current) => [...current, { role: 'assistant', text: result.execution_status === 'INCOMPLETE' ? `${result.answer}\n\nModel unavailable; this answer used a validated fallback.` : result.answer, evidence: result.supporting_data, modelStatus: result.model_status, modelName: result.model_name, errorCode: result.error_code }])
      loadHistory()
    } catch (exception) {
      if (mounted.current && activeBatchId.current === batchId) setError(exception.message)
    } finally {
      requestInFlight.current = false
      if (mounted.current && activeBatchId.current === batchId) { setBusy(false); setJobStage('') }
    }
  }

  function resetConversation() {
    restoreGeneration.current += 1
    setConversationId(null)
    onConversationSelected('')
    onBatchSelected('')
    setMessages([])
    setQuestion('')
    setError('')
    setSuggestions([])
    setConversationDatasetUnavailable(false)
  }

  async function openConversation(item) {
    if (item.conversation_id === conversationId) await restoreConversation(item.conversation_id)
    else onConversationSelected(item.conversation_id)
  }
  async function deleteChat(item) { if(!window.confirm(`Delete “${item.title}”?`))return; try {await request(`/api/ai/conversations/${encodeURIComponent(item.conversation_id)}`,{method:'DELETE'});if(conversationId===item.conversation_id)resetConversation();await loadHistory()}catch(e){setError(e.message)} }
  async function clearHistory(){if(!window.confirm('Delete all saved AI conversations?'))return;try{await request('/api/ai/conversations?confirmation=true',{method:'DELETE'});resetConversation();await loadHistory()}catch(e){setError(e.message)}}

  return <section className="analyst-page">
    <div className="page-intro"><div className="eyebrow">SNOWFLAKE · READ ONLY</div><h2>AI Data Analyst</h2><p>Ask questions about quality and workforce analytics for the selected upload.</p></div>
    <div className="analyst-batch panel"><div><span className="analyst-label">CURRENT DATASET</span><strong>{batch?.source_file || (batchId ? `Batch ${batchId.slice(0, 8)}` : 'No upload selected')}</strong></div><span className="status status-succeeded">{batch?.status || 'Select a batch'}</span></div>
    <div className="analyst-layout"><aside className="panel analyst-history"><button className="button button-primary" onClick={resetConversation}>＋ New Chat</button><div className="history-title">Previous conversations</div>{historyBusy&&<small>Loading history…</small>}{history.map(item=><div className={`history-item ${conversationId===item.conversation_id?'history-selected':''}`} key={item.conversation_id}><button className="history-open" onClick={()=>openConversation(item)}><b>{item.title}</b><small>{new Date(item.updated_at).toLocaleString()}</small><small>{batches.find(b=>b.batch_id===item.batch_id)?.source_file || `Batch ${item.batch_id.slice(0,8)}`}</small></button><button title="Delete" onClick={()=>deleteChat(item)}>×</button></div>)}{history.length>0&&<button className="button button-outline" onClick={clearHistory}>Clear all</button>}</aside><div className="analyst-workspace">{!batchId ? <div className="panel analyst-empty">Choose a processed upload from the batch selector above to start a batch-scoped conversation.</div> : <>
      <div className="panel analyst-chat" aria-live="polite">
        {!messages.length && <div className="analyst-welcome"><span>✦</span><h3>Ask about this upload</h3><p>Answers use verified Snowflake metrics and stay scoped to this batch.</p></div>}
        {messages.map((message, index) => <article className={`chat-message chat-${message.role}`} key={`${index}-${message.role}`}><div className="chat-role">{message.role === 'user' ? 'You' : <>Analyst{message.modelStatus === 'planned' || message.modelStatus === 'configured' ? ` · ${message.modelName || 'AI planner'}` : message.modelStatus?.startsWith('deterministic') ? ' · Snowflake SQL' : ''}</>}</div>{message.errorCode ? <div className="error-box" role="alert">{String(message.text || '').includes('rate_limit') || String(message.text || '').includes('429') ? 'The AI service is temporarily rate-limited (HTTP 429). Please wait a moment and try again.' : message.text}</div> : <p>{message.text || (busy ? 'Analyzing the selected Snowflake batch…' : 'The analysis request did not complete.')}</p>}{message.role === 'assistant' && message.evidence && <AnalystResult evidence={message.evidence} />}{message.evidence && <details className="chat-evidence"><summary>View supporting data from Snowflake</summary><pre>{JSON.stringify(message.evidence, null, 2)}</pre></details>}</article>)}
        {busy && <div className="chat-thinking">{jobStage || 'Understanding your question…'} The server is processing this request. The page will keep checking this same request until it finishes; duplicate questions are not submitted.</div>}
        {error && <div className="error-box">{error}</div>}
      </div>
      {!!suggestions.length && <div className="analyst-suggestions"><span>TRY ASKING</span>{suggestions.slice(0, 5).map((item) => <button key={item} className="suggestion-chip" disabled={busy} onClick={() => sendQuestion(item)}>{item}</button>)}</div>}
      {!suggestions.length && suggestionsError && <div className="analyst-suggestions"><span>SUGGESTIONS UNAVAILABLE</span><small>{suggestionsError}</small></div>}
      <form className="panel analyst-composer" onSubmit={(event) => { event.preventDefault(); sendQuestion() }}><textarea aria-label="Ask the AI Data Analyst" value={question} onChange={(event) => setQuestion(event.target.value)} placeholder="Ask about missing values, duplicates, workforce metrics…" maxLength={2000} disabled={busy || conversationDatasetUnavailable} /><div><small>{question.length}/2000 · batch-scoped read-only analysis</small><div className="top-actions"><button type="button" className="button button-outline" onClick={resetConversation} disabled={busy && !messages.length}>New conversation</button><button type="submit" className="button button-primary" disabled={busy || conversationDatasetUnavailable || !question.trim()}>{busy ? 'Analyzing…' : 'Ask analyst ↗'}</button></div></div></form>
    </>}</div></div>
  </section>
}

function AuthScreen({ onAuthenticated }) {
  const [mode, setMode] = useState('login')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [confirmation, setConfirmation] = useState('')
  const [message, setMessage] = useState('')
  const [busy, setBusy] = useState(false)
  async function submit(event) {
    event.preventDefault(); setBusy(true); setMessage('')
    try {
      const path = mode === 'login' ? '/api/auth/login' : '/api/auth/register'
      const body = mode === 'login' ? { email, password } : { email, password, confirm_password: confirmation }
      const user = await request(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
      onAuthenticated(user)
    } catch (exception) { setMessage(exception.message) }
    finally { setBusy(false) }
  }
  return <main className="auth-screen"><form className="panel auth-card" onSubmit={submit}>
    <div className="eyebrow">WORKFORCE DATA PLATFORM</div><h1>{mode === 'login' ? 'Sign in' : 'Create your account'}</h1>
    <p>Your datasets and conversations are private to your account.</p>
    <label>Email address<input type="email" autoComplete="email" required value={email} onChange={event => setEmail(event.target.value)} /></label>
    <label>Password<input type="password" autoComplete={mode === 'login' ? 'current-password' : 'new-password'} minLength={12} required value={password} onChange={event => setPassword(event.target.value)} /></label>
    {mode === 'register' && <label>Confirm password<input type="password" autoComplete="new-password" minLength={12} required value={confirmation} onChange={event => setConfirmation(event.target.value)} /></label>}
    {message && <div role="alert" className="error-box">{message}</div>}
    <button className="button button-primary" disabled={busy}>{busy ? 'Please wait…' : mode === 'login' ? 'Log in' : 'Create account'}</button>
    <button type="button" className="auth-switch" onClick={() => { setMode(mode === 'login' ? 'register' : 'login'); setMessage('') }}>{mode === 'login' ? 'Need an account? Register' : 'Already registered? Log in'}</button>
  </form></main>
}

function preferenceKey(userId, name) { return `hrdw.${name}.${userId}` }
function readPreference(userId, name) {
  try { return window.localStorage.getItem(preferenceKey(userId, name)) || '' } catch { return '' }
}
function writePreference(userId, name, value) {
  try { if (value) window.localStorage.setItem(preferenceKey(userId, name), value); else window.localStorage.removeItem(preferenceKey(userId, name)) } catch { /* Backend remains the source of truth if browser storage is unavailable. */ }
}

function App() {
  const [user, setUser] = useState(null); const [authReady, setAuthReady] = useState(false)
  const [page, setPage] = useState('Overview Dashboard'); const [analytics, setAnalytics] = useState(null); const [batches, setBatches] = useState([]); const [quality, setQuality] = useState(null); const [selectedBatchId, setSelectedBatchId] = useState(''); const [selectedConversationId, setSelectedConversationId] = useState(''); const [selectionRestored, setSelectionRestored] = useState(false); const [batchHistoryLoading, setBatchHistoryLoading] = useState(false); const [batchHistoryError, setBatchHistoryError] = useState(''); const [error, setError] = useState(''); const [toast, setToast] = useState(null); const [connection, setConnection] = useState('checking'); const [connectionInfo, setConnectionInfo] = useState(null)
  const refreshGeneration = useRef(0)
  const displayedBatch = useRef('')
  const selectedBatchRef = useRef('')
  selectedBatchRef.current = selectedBatchId
  const updateSelectedBatch = useCallback((nextBatchId) => {
    refreshGeneration.current += 1
    selectedBatchRef.current = nextBatchId
    setSelectedBatchId(nextBatchId)
  }, [])
  const [filters, setFilters] = useState({ department: '', employee: '', date_from: '', date_to: '' })
  useEffect(() => { let active = true; request('/api/auth/me').then(value => { if (active) setUser(value) }).catch(() => { if (active) setUser(null) }).finally(() => { if (active) setAuthReady(true) }); return () => { active = false } }, [])
  useEffect(() => {
    if (!user?.user_id) { setSelectionRestored(false); setSelectedBatchId(''); setSelectedConversationId(''); return }
    setSelectedBatchId(readPreference(user.user_id, 'selected-batch'))
    setSelectedConversationId(readPreference(user.user_id, 'selected-conversation'))
    setSelectionRestored(true)
  }, [user?.user_id])
  useEffect(() => {
    if (!user?.user_id || !selectionRestored) return
    writePreference(user.user_id, 'selected-batch', selectedBatchId)
    writePreference(user.user_id, 'selected-conversation', selectedConversationId)
  }, [user?.user_id, selectionRestored, selectedBatchId, selectedConversationId])
  const filterQuery = useMemo(() => { const params = new URLSearchParams(); Object.entries(filters).forEach(([key, value]) => { if (value) params.set(key, value) }); return params }, [filters])
  const refresh = useCallback(async (preferredBatchId) => {
    const generation = ++refreshGeneration.current
    const isCurrent = () => generation === refreshGeneration.current
    const requestedBatch = preferredBatchId === undefined ? selectedBatchId : preferredBatchId
    if (requestedBatch && requestedBatch !== displayedBatch.current) {
      displayedBatch.current = requestedBatch
      setAnalytics(null)
      setQuality(null)
    }
    try {
      await request('/health')
      if (!isCurrent()) return
      setConnectionInfo({ status: 'api-reachable' })
    } catch (exception) {
      if (!isCurrent()) return
      setAnalytics(null); setQuality(null)
      setConnection('backend-unavailable')
      setConnectionInfo(null)
      setError(exception.message)
      return
    }
    try {
      const health = await request('/api/health')
      if (!isCurrent()) return
      setConnection('connected')
      setConnectionInfo(health)
    } catch (exception) {
      if (!isCurrent()) return
      setAnalytics(null); setQuality(null)
      const authStorageUnavailable = /authentication storage/i.test(exception.message || '')
      setConnection(!exception.status ? 'backend-unavailable' : exception.status === 503 && !authStorageUnavailable ? 'snowflake-unavailable' : 'health-error')
      setConnectionInfo({ status: 'api-reachable' })
      setError(exception.message)
      return
    }
    let batchHistory
    setBatchHistoryLoading(true); setBatchHistoryError('')
    try {
      batchHistory = await request('/api/batches?limit=100')
      if (!isCurrent()) return
      setBatches(batchHistory.batches)
      setBatchHistoryLoading(false)
    } catch (exception) {
      if (!isCurrent()) return
      setAnalytics(null); setQuality(null)
      setBatchHistoryLoading(false); setBatchHistoryError(`Could not load your saved upload history: ${exception.message}`)
      if (!exception.status) setConnection('backend-unavailable')
      else if (exception.status === 503) setConnection('snowflake-unavailable')
      setError(`Could not load upload history: ${exception.message}`)
      return
    }
    const latestBatch = batchHistory.batches.find((batch) => batch.status === 'SUCCEEDED')?.batch_id || batchHistory.batches[0]?.batch_id || ''
    const currentSelected = selectedBatchRef.current
    const nextBatch = (preferredBatchId === undefined ? currentSelected : preferredBatchId) || latestBatch
    if (nextBatch !== displayedBatch.current) {
      displayedBatch.current = nextBatch
      setAnalytics(null); setQuality(null)
    }
    if (nextBatch !== currentSelected) {
      selectedBatchRef.current = nextBatch
      setSelectedBatchId(nextBatch)
    }
    const params = new URLSearchParams(filterQuery)
    if (nextBatch) params.set('batch_id', nextBatch)
    const suffix = params.size ? `?${params}` : ''
    const [analyticsResult, qualityResult] = await Promise.allSettled([
      request(`/api/analytics${suffix}`),
      request(`/api/quality${nextBatch ? `?batch_id=${encodeURIComponent(nextBatch)}` : ''}`),
    ])
    if (!isCurrent()) return
    const errors = []
    if (analyticsResult.status === 'fulfilled') setAnalytics(analyticsResult.value)
    else { setAnalytics(null); errors.push(`analytics: ${analyticsResult.reason.message}`) }
    if (qualityResult.status === 'fulfilled') setQuality(qualityResult.value)
    else { setQuality(null); errors.push(`data quality: ${qualityResult.reason.message}`) }
    setError(errors.length ? `Snowflake is connected, but ${errors.join('; ')}` : '')
  }, [filterQuery, selectedBatchId])
  useEffect(() => { if (user && selectionRestored) refresh(selectedBatchId || undefined) }, [refresh, user, selectionRestored, selectedBatchId]); useEffect(() => { if (!user || !selectionRestored) return undefined; const timer = setInterval(() => refresh(selectedBatchId || undefined), 15000); return () => clearInterval(timer) }, [refresh, user, selectionRestored, selectedBatchId])
  function notify(message, danger = false) { setToast({ message, danger }); window.setTimeout(() => setToast(null), 4500) }
  function navigate(nextPage) {
    setPage(nextPage)
    if (['File Upload', 'Data Pipeline Monitor', 'Upload History'].includes(nextPage)) refresh(selectedBatchId || undefined)
  }
  function monitorBatch(batchId) { updateSelectedBatch(batchId); setPage('Data Pipeline Monitor'); refresh(batchId) }
  function selectBatch(batchId) {
    if (selectedConversationId && batchId !== selectedBatchId) { setError('This conversation is tied to its original dataset. Select New Chat before choosing a different batch.'); return }
    updateSelectedBatch(batchId)
    if (batchId === selectedBatchId) refresh(batchId || undefined)
  }
  const title = page === 'Overview Dashboard' ? 'Overview' : page
  const connectionLabels = { checking: 'CHECKING CONNECTION', connected: 'SNOWFLAKE CONNECTED', 'snowflake-unavailable': 'API AVAILABLE · SNOWFLAKE UNAVAILABLE', 'health-error': 'API AVAILABLE · HEALTH CHECK ERROR', 'backend-unavailable': 'BACKEND UNAVAILABLE' }
  const connectionColors = { checking: '#94a3b8', connected: '#1cb98b', 'snowflake-unavailable': '#e5a323', 'health-error': '#e5a323', 'backend-unavailable': '#d85b4e' }
  const connectionLabel = connectionLabels[connection]
  const connectionColor = connectionColors[connection]
  if (!authReady) return <main className="auth-screen"><div className="panel auth-card">Checking your session…</div></main>
  if (!user) return <AuthScreen onAuthenticated={setUser} />
  async function logout() { try { await request('/api/auth/logout', { method: 'POST' }) } finally { setUser(null); setBatches([]); setAnalytics(null); setQuality(null); setSelectedBatchId(''); setSelectedConversationId(''); setSelectionRestored(false); setError(''); setConnectionInfo(null); setPage('Overview Dashboard') } }
  return <div className="app-shell"><aside className="sidebar"><div className="brand"><div className="brand-symbol">N</div><div><b>northstar</b><small>WORKFORCE INTELLIGENCE</small></div></div><div className="workspace-label">WORKSPACE</div><nav>{navigation.map(([label, icon]) => <button key={label} className={page === label ? 'nav-item nav-active' : 'nav-item'} onClick={() => navigate(label)}><span>{icon}</span>{label}</button>)}</nav><div className="sidebar-bottom"><div className="warehouse-indicator" title={connectionInfo?.database || 'Checking API and Snowflake'}><span className="online-dot" style={{ background: connectionColor }} /><div><b>{connectionLabel}</b><small>{connection === 'connected' ? connectionInfo?.database : connection === 'snowflake-unavailable' ? 'API reachable · Snowflake unavailable' : connection === 'health-error' ? 'API reachable · health check error' : connection === 'backend-unavailable' ? 'FastAPI unavailable' : 'Verifying FastAPI and Snowflake'}</small></div></div><small className="version">HR DATA WAREHOUSE · 1.0</small></div></aside>
    <main className="main-area"><header className="topbar"><div><span className="breadcrumb">Workspace</span><span className="crumb-divider">/</span><b>{title}</b></div><div className="top-actions"><span className="live-label"><i style={{ background: connectionColor }} />{connectionLabel}</span><button className="icon-button" title="Refresh data" onClick={() => refresh()}>↻</button><span className="account-email">{user.email}</span><button className="button button-outline" onClick={logout}>Log out</button><div className="avatar">HR</div></div></header><div className="page-container"><div className="page-title-row"><div><h1>{title}</h1><p>Snowflake powered · refreshed automatically</p></div><div className="top-actions"><label>Upload batch <select aria-label="Select upload batch" value={selectedBatchId} disabled={Boolean(selectedConversationId)} onChange={(event) => selectBatch(event.target.value)}><option value="">Latest successful batch</option>{batches.map((batch) => <option key={batch.batch_id} value={batch.batch_id}>{batch.source_file} · {batch.status} · {batch.batch_id.slice(0, 8)}</option>)}</select></label><button className="button button-outline" onClick={() => refresh(selectedBatchId || undefined)}>↻ &nbsp;Refresh</button></div></div>{error && <div className="error-box global-error">{connection === 'snowflake-unavailable' ? `Snowflake data is unavailable: ${error}` : connection === 'backend-unavailable' ? `Backend unavailable: ${error}` : connection === 'health-error' ? `The API is reachable, but its warehouse health check failed: ${error}` : error}</div>}
      {page === 'Overview Dashboard' && <Overview analytics={analytics} batches={batches} />}{page === 'File Upload' && <UploadPage batches={batches} historyLoading={batchHistoryLoading} historyError={batchHistoryError} onRetryHistory={() => refresh(selectedBatchId || undefined)} onMonitorBatch={monitorBatch} onUploaded={refresh} onBatchSelected={updateSelectedBatch} notify={notify} />}{page === 'Data Pipeline Monitor' && <PipelinePage batches={batches} selectedBatchId={selectedBatchId} onSelectBatch={selectBatch} />}{page === 'Warehouse Explorer' && <WarehouseExplorerPage batchId={selectedBatchId} batches={batches} onSelectBatch={selectBatch} quality={quality} />}{['Bronze Layer', 'Silver Layer', 'Gold Layer'].includes(page) && <LayerPage layer={page.split(' ')[0]} />}{page === 'Data Quality' && <QualityPage report={quality} />}{page === 'Business Analytics' && <AnalyticsPage analytics={analytics} filters={filters} setFilters={setFilters} reload={() => refresh(selectedBatchId)} />}{page === 'AI Data Analyst' && <AnalystChatPage batchId={selectedBatchId} batches={batches} selectedConversationId={selectedConversationId} onConversationSelected={setSelectedConversationId} onBatchSelected={(next) => { const wasEmpty = selectedBatchId === ''; updateSelectedBatch(next); if (next === '' && wasEmpty) refresh(undefined) }} />}{page === 'Upload History' && <><section className="page-intro"><div className="eyebrow">CONTROL TABLE</div><h2>Upload history</h2><p>Recent upload batches and the status stored in Snowflake.</p></section>{batchHistoryError ? <section className="panel"><div className="error-box">{batchHistoryError} <button className="button button-outline" onClick={() => refresh(selectedBatchId || undefined)}>Retry</button></div></section> : <section className="panel"><BatchTable batches={batches} /></section>}</>}
    </div></main>{toast && <div className={toast.danger ? 'toast toast-error' : 'toast'}>{toast.message}</div>}</div>
}

export default App
