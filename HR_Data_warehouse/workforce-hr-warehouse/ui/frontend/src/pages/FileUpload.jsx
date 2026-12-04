import { useRef, useState } from "react";
import {
  AlertCircle,
  Check,
  CheckCircle2,
  Circle,
  FileSpreadsheet,
  LoaderCircle,
  LockKeyhole,
  RefreshCw,
  UploadCloud,
  X,
} from "lucide-react";

const API_BASE_URL = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");
const MAX_FILE_SIZE = 50 * 1024 * 1024;
const POLL_INTERVAL_MS = 2000;
const MAX_POLL_ATTEMPTS = 900;
const ACTIVE_STATES = new Set(["queued", "running", "scheduled", "deferred", "up_for_retry", "restarting"]);

function formatSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function stateLabel(state) {
  return (state || "waiting").replaceAll("_", " ");
}

function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = "";
  let quoted = false;
  const source = text.replace(/^\uFEFF/, "");

  for (let index = 0; index < source.length; index += 1) {
    const character = source[index];
    if (quoted) {
      if (character === '"' && source[index + 1] === '"') {
        field += '"';
        index += 1;
      } else if (character === '"') {
        quoted = false;
      } else {
        field += character;
      }
    } else if (character === '"') {
      quoted = true;
    } else if (character === ",") {
      row.push(field);
      field = "";
    } else if (character === "\n" || character === "\r") {
      if (character === "\r" && source[index + 1] === "\n") index += 1;
      row.push(field);
      if (row.some((value) => value.trim())) rows.push(row);
      row = [];
      field = "";
    } else {
      field += character;
    }
  }
  row.push(field);
  if (row.some((value) => value.trim())) rows.push(row);
  if (quoted) throw new Error("The CSV has an unclosed quoted field.");
  if (rows.length < 2) throw new Error("The CSV must contain a header and at least one data row.");

  const headers = rows[0].map((header) => header.trim());
  if (new Set(headers).size !== headers.length) throw new Error("The CSV contains duplicate column names.");
  return rows.slice(1).map((values) => Object.fromEntries(
    headers.map((header, index) => [header, (values[index] || "").trim()]),
  ));
}

async function buildCsvPreview(file) {
  const rows = parseCsv(await file.text());
  const columns = Object.keys(rows[0] || {});
  const hasEmployeeSchema = ["EmployeeNumber", "MonthlyIncome", "Attrition", "Department"]
    .every((column) => columns.includes(column));
  const hasAttendanceSchema = ["employee_number", "attendance_date", "attendance_status"]
    .every((column) => columns.includes(column));

  if (!hasEmployeeSchema && !hasAttendanceSchema) {
    throw new Error("This CSV does not match the employee or attendance columns supported by this dashboard.");
  }

  const countBy = (key, normalize = (value) => value) => {
    const counts = new Map();
    rows.forEach((record) => {
      const value = normalize(record[key] || "Unknown");
      counts.set(value, (counts.get(value) || 0) + 1);
    });
    return counts;
  };

  if (hasEmployeeSchema) {
    const incomes = rows.map((record) => Number(record.MonthlyIncome)).filter(Number.isFinite);
    const attritionCount = rows.filter((record) => record.Attrition.toLowerCase() === "yes").length;
    const departmentCounts = countBy("Department");
    const incomeBands = new Map([["Under 3,000", 0], ["3,000–5,999", 0], ["6,000–8,999", 0], ["9,000+", 0]]);
    incomes.forEach((income) => {
      const band = income < 3000 ? "Under 3,000" : income < 6000 ? "3,000–5,999" : income < 9000 ? "6,000–8,999" : "9,000+";
      incomeBands.set(band, incomeBands.get(band) + 1);
    });
    const employeeNumbers = rows.map((record) => record.EmployeeNumber).filter(Boolean);
    const missingEmployeeNumbers = rows.length - employeeNumbers.length;
    const negativeIncomeRows = rows.filter((record) => Number(record.MonthlyIncome) < 0).length;
    const today = new Intl.DateTimeFormat("en-CA").format(new Date());

    return {
      filename: file.name,
      analytics: {
        preview_only: true,
        metrics: {
          employees: rows.length,
          departments: departmentCounts.size,
          average_monthly_income: incomes.length ? incomes.reduce((sum, value) => sum + value, 0) / incomes.length : null,
          attrition_rate: (attritionCount / rows.length) * 100,
          attrition_count: attritionCount,
          attendance_rate: null,
          attendance_records: 0,
          snapshot_date: today,
        },
        workforce_trend: [{ date: "Uploaded CSV", employees: rows.length }],
        departments: Array.from(departmentCounts, ([name, employees]) => ({ name, employees })).sort((a, b) => b.employees - a.employees),
        salary_bands: Array.from(incomeBands, ([band, employees]) => ({ band, employees })),
        attendance: { records: 0, present: 0, absent: 0, leave: 0 },
        data_quality: {
          latest_employee_batch_rows: rows.length,
          unique_employees: new Set(employeeNumbers).size,
          missing_employee_numbers: missingEmployeeNumbers,
          negative_income_rows: negativeIncomeRows,
        },
        scd: null,
        warehouse_tables: [],
      },
    };
  }

  const statuses = countBy("attendance_status", (value) => value.toUpperCase());
  const recordCount = rows.length;
  const present = statuses.get("PRESENT") || 0;
  const absent = statuses.get("ABSENT") || 0;
  const leave = statuses.get("LEAVE") || 0;
  const employeeNumbers = rows.map((record) => record.employee_number).filter(Boolean);

  return {
    filename: file.name,
    analytics: {
      preview_only: true,
      metrics: {
        employees: new Set(employeeNumbers).size,
        departments: null,
        average_monthly_income: null,
        attrition_rate: null,
        attrition_count: 0,
        attendance_rate: recordCount ? (present / recordCount) * 100 : null,
        attendance_records: recordCount,
        snapshot_date: rows.map((record) => record.attendance_date).filter(Boolean).sort().at(-1) || "",
      },
      workforce_trend: [],
      departments: [],
      salary_bands: [],
      attendance: { records: recordCount, present, absent, leave },
      data_quality: null,
      scd: null,
      warehouse_tables: [],
    },
  };
}

function TaskStateIcon({ state }) {
  if (state === "success") return <CheckCircle2 size={16} />;
  if (state === "failed") return <AlertCircle size={16} />;
  if (state === "running" || state === "queued" || state === "up_for_retry") {
    return <LoaderCircle size={16} className="spin" />;
  }
  return <Circle size={15} />;
}

export default function FileUpload({ onProcessed, onPipelineIssue }) {
  const inputRef = useRef(null);
  const [file, setFile] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState(null);
  const [run, setRun] = useState(null);

  const chooseFile = (fileList) => {
    const chosen = Array.from(fileList || []);
    if (chosen.length !== 1) {
      setNotice({ type: "error", text: "Choose one CSV file at a time." });
      return;
    }

    const nextFile = chosen[0];
    if (!nextFile.name.toLowerCase().endsWith(".csv")) {
      setNotice({ type: "error", text: "This upload accepts CSV files only." });
      return;
    }
    if (!nextFile.size) {
      setNotice({ type: "error", text: "The selected file is empty." });
      return;
    }
    if (nextFile.size > MAX_FILE_SIZE) {
      setNotice({ type: "error", text: "The file exceeds the 50 MB upload limit." });
      return;
    }

    setFile(nextFile);
    setRun(null);
    setNotice(null);
  };

  const uploadAndRun = async () => {
    if (!file || busy) return;

    setBusy(true);
    setNotice({ type: "working", text: "Sending your CSV to the HR pipeline…" });
    setRun(null);
    let preview;

    try {
      preview = await buildCsvPreview(file);
      const formData = new FormData();
      formData.append("file", file);
      const uploadResponse = await fetch(`${API_BASE_URL}/api/upload`, {
        method: "POST",
        body: formData,
      });
      const uploadResult = await uploadResponse.json().catch(() => ({}));
      if (!uploadResponse.ok) {
        throw new Error(uploadResult.detail || "The CSV could not be uploaded.");
      }
      if (!uploadResult.run_id) {
        throw new Error("The API accepted the file but returned no pipeline run ID.");
      }

      setNotice({ type: "working", text: "Upload accepted. Waiting for Airflow to start…" });
      let latestRun = { run_id: uploadResult.run_id, state: uploadResult.status || "queued", tasks: [] };

      for (let attempt = 0; attempt < MAX_POLL_ATTEMPTS; attempt += 1) {
        const statusResponse = await fetch(
          `${API_BASE_URL}/api/runs/${encodeURIComponent(uploadResult.run_id)}`,
        );
        const statusResult = await statusResponse.json().catch(() => ({}));
        if (!statusResponse.ok) {
          throw new Error(statusResult.detail || "Could not read pipeline status.");
        }

        latestRun = statusResult;
        setRun(latestRun);
        const state = (latestRun.state || "").toLowerCase();
        if (state === "success") {
          setNotice({ type: "success", text: "Every pipeline task finished successfully. Loading warehouse results…" });
          onProcessed?.({
            filename: file.name,
            run_id: uploadResult.run_id,
            batch_id: uploadResult.batch_id,
            source_type: uploadResult.source_type,
          });
          return;
        }
        if (state === "failed") {
          const failedTasks = (latestRun.tasks || [])
            .filter((task) => task.state === "failed")
            .map((task) => task.task_id);
          throw new Error(
            failedTasks.length
              ? `Pipeline failed at: ${failedTasks.join(", ")}.`
              : "The pipeline failed. Review its Airflow task details.",
          );
        }
        if (!ACTIVE_STATES.has(state)) {
          throw new Error(`Unexpected pipeline state: ${state || "unknown"}.`);
        }

        setNotice({
          type: "working",
          text: state === "queued" ? "Your pipeline is queued…" : "Your HR data is moving through the pipeline…",
        });
        await new Promise((resolve) => setTimeout(resolve, POLL_INTERVAL_MS));
      }

      throw new Error("Pipeline status timed out after 30 minutes. Check Airflow for the run status.");
    } catch (error) {
      const message = error.message || "Upload or pipeline startup failed.";
      if (preview) {
        onPipelineIssue?.({ ...preview, message });
      } else {
        setNotice({ type: "error", text: message });
      }
    } finally {
      setBusy(false);
    }
  };

  const removeFile = () => {
    if (busy) return;
    setFile(null);
    setRun(null);
    setNotice(null);
  };

  const taskCounts = (run?.tasks || []).reduce(
    (counts, task) => ({ ...counts, [task.state || "waiting"]: (counts[task.state || "waiting"] || 0) + 1 }),
    {},
  );

  return (
    <div className="upload-page-content">
      <section className="upload-heading">
        <div className="eyebrow"><span className="eyebrow-dot" /> HR DATA INTAKE</div>
        <h1>Start with your HR data.</h1>
        <p>Upload one CSV file. Your existing warehouse pipeline validates and processes it, then brings the results into your dashboard.</p>
      </section>

      <div className="upload-layout">
        <section className="upload-card">
          <div className="card-heading">
            <div>
              <h2>Upload a CSV file</h2>
              <p>Employee or attendance data supported by this warehouse.</p>
            </div>
            <span className="secure-note"><LockKeyhole size={15} /> Private workspace</span>
          </div>

          <button
            type="button"
            className={`drop-zone ${dragging ? "dragging" : ""} ${file ? "has-file" : ""}`}
            onClick={() => inputRef.current?.click()}
            onDragOver={(event) => { event.preventDefault(); if (!busy) setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={(event) => {
              event.preventDefault();
              setDragging(false);
              if (!busy) chooseFile(event.dataTransfer.files);
            }}
            disabled={busy}
            aria-label="Select or drop one CSV file"
          >
            <input
              ref={inputRef}
              type="file"
              accept=".csv,text/csv"
              hidden
              onChange={(event) => { chooseFile(event.target.files); event.target.value = ""; }}
            />
            <span className="drop-icon"><UploadCloud size={25} /></span>
            <strong>Drag your CSV here</strong>
            <span className="drop-copy">or <span className="browse-link">browse files</span></span>
            <span className="drop-helper">CSV only · Up to 50 MB</span>
          </button>

          {file && (
            <div className="selected-file">
              <span className="selected-file-icon"><FileSpreadsheet size={19} /></span>
              <span className="selected-file-details">
                <strong title={file.name}>{file.name}</strong>
                <small>{formatSize(file.size)} · CSV</small>
              </span>
              {!busy && (
                <button className="remove-file" type="button" onClick={removeFile} aria-label="Remove selected file">
                  <X size={17} />
                </button>
              )}
            </div>
          )}

          {notice && (
            <div className={`upload-notice ${notice.type}`} role={notice.type === "error" ? "alert" : "status"}>
              {notice.type === "working" ? <LoaderCircle size={17} className="spin" /> : notice.type === "success" ? <CheckCircle2 size={17} /> : <AlertCircle size={17} />}
              <span>{notice.text}</span>
            </div>
          )}

          {run && (
            <section className="run-progress" aria-live="polite">
              <div className="run-progress-heading">
                <div>
                  <span className="eyebrow">AIRFLOW RUN</span>
                  <h3>{stateLabel(run.state)}</h3>
                </div>
                <span className={`state-pill ${run.state}`}>{stateLabel(run.state)}</span>
              </div>
              <div className="task-summary">
                <span><Check size={14} /> {taskCounts.success || 0} complete</span>
                {(taskCounts.running || taskCounts.queued) ? <span><LoaderCircle size={14} className="spin" /> {taskCounts.running || taskCounts.queued} active</span> : null}
                {taskCounts.failed ? <span className="task-failed-count"><AlertCircle size={14} /> {taskCounts.failed} failed</span> : null}
              </div>
              {run.tasks?.length > 0 && (
                <ul className="task-list">
                  {run.tasks.map((task) => (
                    <li className={`task-row task-${task.state || "waiting"}`} key={task.task_id}>
                      <TaskStateIcon state={task.state} />
                      <span>{task.task_id.replaceAll("_", " ")}</span>
                      <small>{stateLabel(task.state)}</small>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          )}

          <div className="upload-actions">
            <span className="upload-limit">One file per pipeline run</span>
            <button type="button" className="upload-submit" onClick={uploadAndRun} disabled={!file || busy}>
              {busy ? <><LoaderCircle size={17} className="spin" /> Processing CSV</> : <><UploadCloud size={17} /> Upload and process</>}
            </button>
          </div>
        </section>

        <aside className="pipeline-card">
          <div className="pipeline-card-heading">
            <span className="pipeline-card-icon"><RefreshCw size={18} /></span>
            <div><h2>From file to insight</h2><p>Your existing HR warehouse flow</p></div>
          </div>
          <ol className="pipeline-steps">
            <li><span>01</span><div><strong>Validate</strong><small>Check file type, columns and values</small></div></li>
            <li><span>02</span><div><strong>Ingest</strong><small>Preserve the source in Bronze</small></div></li>
            <li><span>03</span><div><strong>Transform</strong><small>Clean and structure in Silver</small></div></li>
            <li><span>04</span><div><strong>Model</strong><small>Update Gold facts and dimensions</small></div></li>
            <li><span>05</span><div><strong>Explore</strong><small>View the processed warehouse results</small></div></li>
          </ol>
          <div className="pipeline-footnote">Results load from the warehouse after the Airflow run succeeds.</div>
        </aside>
      </div>
    </div>
  );
}
