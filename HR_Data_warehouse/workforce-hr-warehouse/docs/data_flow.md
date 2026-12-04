# Workforce HR Warehouse – Data Flow Design

## 1. Objective

This document describes how employee and attendance data moves through the Workforce / HR Dimensional Warehouse, from source ingestion to Gold dimensional tables.

The project follows the Bronze, Silver and Gold Medallion Architecture.

Technology stack:
- Python for ingestion and transformation.
- PostgreSQL for warehouse storage.
- SQL for dimensional modeling and analytics.
- Apache Airflow for workflow orchestration.
- Docker for database containerization.
- Pytest for automated testing.

## 2. Source Data

The project uses two data sources.

### 2.1 Employee Source

**IBM HR Employee Attrition Dataset**

- Format: CSV
- Records: 1,470
- Attributes: 35
- Natural key: EmployeeNumber
- Contains employee demographics, job information, compensation, satisfaction and attrition status.

### 2.2 Attendance Source

**Synthetic Employee Attendance Dataset**

- Format: CSV
- Contains employee identifiers, attendance dates, attendance status, work hours and overtime hours.
- Generated separately for attendance pipeline testing and analytics.

Attendance records are synthetic and must not be represented as actual historical employee attendance.

## 3. End-to-End Data Flow

```mermaid
flowchart TD
    A["IBM HR Employee CSV"]
    B["Synthetic Attendance CSV"]

    C["Source Validation"]
    D["Employee Bronze Ingestion"]
    E["Attendance Bronze Ingestion"]

    F["Employee Silver Transformation"]
    G["Attendance Silver Transformation"]

    H["Dimension Loading"]
    I["Employee Dimension Loading"]
    J["Employee Snapshot Fact"]

    K["Attendance Date Dimension"]
    L["Attendance Fact"]

    M["PostgreSQL Gold Warehouse"]
    N["HR Analytics SQL"]
    O["Apache Airflow DAG"]

    A --> C
    B --> C

    C --> D
    C --> E

    D --> F
    F --> H
    H --> I
    I --> J

    E --> G
    I --> G
    G --> K
    K --> L

    J --> M
    L --> M
    M --> N

    O -. Orchestration .-> C
    O -. Orchestration .-> D
    O -. Orchestration .-> E
    O -. Orchestration .-> F
    O -. Orchestration .-> G
    O -. Orchestration .-> H
    O -. Orchestration .-> I
    O -. Orchestration .-> J
    O -. Orchestration .-> K
    O -. Orchestration .-> L




## 4. Pipeline Stages

| Stage | Operation |
|---|---|
| Source | Read employee and attendance CSV files |
| Validation | Validate source structure and required data |
| Bronze | Preserve raw employee and attendance records |
| Silver | Clean, standardize and validate source values |
| Dimensions | Populate department, job, education and date dimensions |
| Employee Dimension | Load employee records using SCD Type 1 and Type 2 |
| Employee Fact | Load employee snapshot measures |
| Attendance Transformation | Prepare standardized attendance records |
| Attendance Date Dimension | Ensure required date dimension records exist |
| Attendance Fact | Load attendance status and work-hour measures |
| Analytics | Execute HR and attendance SQL queries |

## 5. Bronze Layer

The Bronze layer stores ingested source records while preserving source information and ingestion metadata.

### Employee ingestion
- Reads the IBM HR employee CSV.
- Preserves raw source information.
- Generates batch identifiers and record hashes.
- Stores ingestion metadata.
- Loads records into `bronze.bronze_hr_employee`.

### Attendance ingestion
- Reads the synthetic attendance CSV.
- Preserves raw attendance information.
- Generates batch and ingestion metadata.
- Loads records into `bronze.bronze_hr_attendance`.

SHA256 hashes are used to identify records and detect unchanged or conflicting source data.

## 6. Silver Layer

The Silver layer transforms Bronze records into structured and validated records.

### Employee transformation
- Reads employee Bronze records.
- Converts source values into appropriate data types.
- Prepares standardized employee records.
- Maintains batch traceability.
- Loads records into `silver.silver_hr_employee`.

### Attendance transformation
- Reads the latest attendance Bronze batch.
- Normalizes attendance attributes.
- Validates employee identifiers and attendance dates.
- Removes duplicate records within the batch.
- Checks employee SCD Type 2 effective-date coverage.
- Loads valid records into `silver.silver_hr_attendance`.

Invalid employee matches and conflicting records are rejected rather than silently loaded.

## 7. Full Load and Incremental Processing

### 7.1 Full Load

The initial full load processes the available source dataset to establish the warehouse baseline.

The process is:
1. Read the complete source CSV.
2. Validate required columns and source records.
3. Calculate SHA256 hashes.
4. Ingest source records into Bronze.
5. Transform and validate records in Silver.
6. Load dimensions and fact tables in Gold.
7. Verify the loaded records.

The IBM HR dataset contains 1,470 employee records. Attendance data is generated separately.

### 7.2 Incremental Load

Incremental processing handles newly supplied source records without unnecessarily inserting unchanged records again.

The current attendance incremental process is:
1. Receive a new attendance CSV batch.
2. Read and validate the records.
3. Calculate SHA256 record hashes.
4. Compare incoming records with existing Bronze records.
5. Skip records with unchanged hashes.
6. Insert new valid records into Bronze.
7. Run Silver transformation for the new batch.
8. Load the corresponding Gold fact records.
9. Verify the results.

A repeated identical input does not create another attendance record.

### 7.3 Hash-Based Change Detection

The current implementation uses SHA256 hashing for source record comparison.

The hash helps identify whether an incoming record is unchanged or differs from an existing record.

The ingestion process also uses the business key formed by employee number and attendance date.

Changed historical records and conflicting duplicates are not automatically treated as new records. They require review according to the ingestion validation rules.

### 7.4 Watermark and CDC Status

The source data does not provide a reliable `updated_at` column.

Therefore:
- Timestamp-based source watermarking is not implemented.
- A timestamp cursor is not maintained.
- General-purpose CDC is not implemented.
- Incremental detection currently relies on SHA256 hash comparison and business-key validation.

Hash-based detection and timestamp-based watermarking are different approaches and should not be treated as equivalent.

## 8. Idempotent Loading

Idempotency ensures that repeating a pipeline operation does not create duplicate warehouse records.

The project uses:
- SHA256 record hash comparison.
- Batch identification.
- Business-key validation.
- Database uniqueness constraints.
- Conflict-safe insert operations such as `ON CONFLICT DO NOTHING`.
- Existing-record checks in dimension and fact loaders.

### Verified attendance idempotency test

The same one-record attendance CSV was ingested twice.

First execution:
- Source records: 1
- New records: 1
- Inserted into Bronze: 1

Second execution:
- Source records: 1
- Unchanged records: 1
- New records: 0
- Additional Bronze records: 0

This verifies that repeating the same input does not create another Bronze attendance record.

## 9. Gold Layer

The Gold layer contains dimensional and fact tables in PostgreSQL.

### 9.1 Dimension Tables

The warehouse contains:
- `dim_date`
- `dim_department`
- `dim_education`
- `dim_employee`
- `dim_job`

Surrogate keys are used to connect fact records to their corresponding dimension records.

### 9.2 Employee Snapshot Fact

The employee snapshot fact table is:

`fact_employee_snapshot`

It stores employee snapshot measures such as compensation, experience and attrition status.

### 9.3 Attendance Fact

The attendance fact table is:

`fact_attendance`

It stores:
- Employee surrogate key.
- Date surrogate key.
- Department surrogate key.
- Attendance status.
- Work hours.
- Overtime hours.
- Record type.

The loader validates employee and date dimension matches before inserting attendance fact records.

## 10. Historical Data Handling – SCD

The project implements Slowly Changing Dimension Type 1 and Type 2.

### 10.1 SCD Type 1

SCD Type 1 updates selected employee attributes without preserving their previous values.

Current tracked attributes include:
- Age
- Gender

### 10.2 SCD Type 2

SCD Type 2 maintains historical employee dimension versions.

The implementation:
- Closes the previous effective-date interval.
- Creates a new employee dimension version.
- Maintains effective start and end dates.
- Maintains the current-record indicator.
- Supports historical and backdated changes within an existing effective interval.

Current tracked attributes include:
- Marital status.
- Business travel.
- Overtime.
- Department.
- Job.
- Education.

### 10.3 SCD Validation

Automated tests verify:
- SCD Type 1 updates.
- SCD Type 2 version creation.
- Backdated effective-date interval splitting.
- Historical interval consistency.
- Transaction rollback behavior.

The SCD tests completed successfully with two passing tests.

The IBM HR dataset is a point-in-time snapshot. Historical dates used in testing are simulated or supplied change dates, not independently verified historical business events.

## 11. Late-Arriving Attendance Data

Late-arriving attendance data refers to attendance records received after their original attendance date.

The current implementation validates the attendance date against the employee's SCD Type 2 effective-date interval.

A record is accepted only when an appropriate employee dimension version exists for that attendance date.

### Verified late-arriving record test

A synthetic attendance record was created with:
- Employee number: 1
- Attendance date: 2026-12-03
- Attendance status: PRESENT
- Work hours: 8.0
- Overtime hours: 0.0
- Record type: SYNTHETIC

The record successfully passed through all three layers.

Bronze:
- One new record inserted.
- Repeated ingestion skipped the unchanged record.

Silver:
- One record inserted.
- One employee matched.
- Zero invalid employee matches.
- Zero conflicting records.

Gold:
- One fact row inserted.
- One expected Silver record matched.
- One unique employee.
- One unique attendance date.
- Zero unresolved dimension records.

This confirms successful processing of the tested synthetic late-arriving attendance record.

If an attendance date falls outside the available employee SCD Type 2 history, the record is rejected for review.

## 12. Apache Airflow Orchestration

The project includes an Airflow DAG named:

`workforce_hr_warehouse_dag`

The DAG defines the major pipeline tasks:
1. `validate_source`
2. `employee_bronze_ingestion`
3. `employee_silver_transformation`
4. `load_dimensions`
5. `load_employee_dimension`
6. `load_employee_snapshot_fact`
7. `attendance_bronze_ingestion`
8. `attendance_silver_transformation`
9. `ensure_attendance_date_dimension`
10. `load_attendance_fact`

The DAG defines task dependencies to ensure that transformations and fact loading happen in the required order.

Configured DAG properties:
- Schedule: Manual execution (`schedule=None`)
- Catchup: Disabled
- Maximum active DAG runs: 1
- Task retries: 0

**Execution status:** The DAG definition exists, but end-to-end Airflow execution has not yet been verified in the current Docker Compose environment. The current Compose configuration runs PostgreSQL; Airflow deployment and execution remain separate verification work.

## 13. Data Quality and Validation

The pipeline includes source validation, transformation checks and warehouse-level verification.

Validation includes:
- Required source columns.
- Employee identifiers.
- Data type conversion.
- Duplicate record detection.
- Conflicting record detection.
- Employee dimension key resolution.
- Date dimension key resolution.
- SCD Type 2 effective-date validation.
- Fact table record verification.
- Repeated-load verification.

Additional improvements can include more extensive schema drift checks, rejected-record reporting and full source-to-warehouse reconciliation.

## 14. Current Implementation Limitations

The IBM HR dataset is a point-in-time snapshot. It does not provide:
- Verified employee joining dates.
- Actual employee exit dates.
- Historical salary revisions.
- Historical department transfers.
- Actual attendance history.
- Reliable source update timestamps.

Additional pipeline limitations:

1. Timestamp-based watermarking and general-purpose CDC are not implemented.
2. Hash-based change detection is currently used for incremental attendance ingestion.
3. Attendance Silver transformation reads the latest Bronze batch.
4. Attendance Gold fact loading reads the latest Silver batch.
5. Each incremental attendance batch must therefore be transformed and loaded before the next batch is processed, to avoid skipping an earlier batch.
6. Airflow execution has not yet been verified in the current Docker Compose setup.

Synthetic attendance data and simulated historical changes are used only for testing and must not be presented as actual business history.

## 15. Conclusion

The Workforce HR Warehouse provides a structured process for employee and attendance data ingestion, validation, transformation and dimensional modeling.

The implementation includes Bronze, Silver and Gold layers, SHA256-based incremental record detection, batch identification, idempotent loading, surrogate keys, SCD Type 1 and Type 2, and attendance fact loading.

The tested synthetic attendance record successfully passed through Bronze, Silver and Gold. Automated SCD tests also passed.

PostgreSQL stores the dimensional warehouse and supports HR analytics through SQL queries.

Future improvements include timestamp-based watermarking or CDC, processing all unprocessed batches, enhanced rejected-record handling, and verified Airflow deployment and orchestration.
