# Workforce / HR Dimensional Warehouse

## 1. Project Overview

The Workforce / HR Dimensional Warehouse is an end-to-end data engineering project designed to ingest, validate, transform, store and analyze employee and attendance data.

The project follows a Medallion Architecture consisting of Bronze, Silver and Gold layers. Python is used for ETL development, PostgreSQL is used as the initial data warehouse, and Apache Airflow manages pipeline orchestration.

The warehouse supports HR analytics such as employee headcount, attrition analysis, compensation analysis, department analysis and attendance analysis.

## 2. Source Systems

The project uses the following data sources.

### 2.1 Employee Source Dataset

**IBM HR Employee Attrition Dataset**

- File format: CSV
- Number of records: 1,470
- Number of attributes: 35
- Natural key: EmployeeNumber
- Contains employee demographics, job information, compensation details, satisfaction attributes and attrition status.

### 2.2 Attendance Source Dataset

**Synthetic Employee Attendance Dataset**

- File format: CSV
- Contains employee attendance records.
- Includes employee identifiers, attendance dates and attendance-related attributes.
- Generated for testing attendance ingestion, transformation and analytics.

**Important:** The attendance dataset is synthetic. It is not actual attendance information collected from the IBM HR dataset.

## 3. System Architecture

The project follows this processing architecture:

1. Source data is provided through employee and attendance CSV files.
2. Python scripts validate and ingest the source records.
3. Bronze stores raw source records with ingestion metadata.
4. Silver cleans, standardizes and validates the ingested records.
5. Gold contains dimensional and fact tables for analytical processing.
6. PostgreSQL stores the warehouse data.
7. Apache Airflow orchestrates the ETL tasks.
8. SQL queries provide analytical information for HR reporting.
9. A React-based dashboard is planned as a future consumer of the warehouse.

### 3.1 Architecture Diagram

```mermaid
flowchart TD
    A["IBM HR Employee CSV"]
    B["Synthetic Attendance CSV"]

    C["Python ETL Ingestion"]
    D["Bronze Layer<br/>Raw Data"]
    E["Silver Layer<br/>Cleaned and Validated Data"]

    F["Gold Layer<br/>Dimensional Warehouse"]
    G["Dimension Tables"]
    H["Fact Tables"]

    I["PostgreSQL Data Warehouse"]
    J["HR Analytics SQL"]
    K["React Dashboard<br/>Planned"]
    L["Snowflake<br/>Future Migration"]

    M["Apache Airflow<br/>Pipeline Orchestration"]

    A --> C
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    F --> H
    G --> I
    H --> I
    I --> J
    J --> K
    I -. Future migration .-> L

    M -. Orchestrates .-> C
    M -. Orchestrates .-> E
    M -. Orchestrates .-> F
```

## 4. Medallion Architecture

The project uses three logical storage layers to organize data processing.

### 4.1 Bronze Layer – Raw Data

**Purpose:** Preserve the ingested source records.

Responsibilities:

- Ingest employee and attendance CSV files.
- Preserve original source information.
- Store raw records in JSONB format where applicable.
- Maintain batch identifiers and ingestion timestamps.
- Generate SHA256 hashes for record and batch identification.
- Support source traceability and repeatable ingestion.

Employee Bronze table:

`bronze.bronze_hr_employee`

Attendance Bronze table:

`bronze.bronze_hr_attendance`

### 4.2 Silver Layer – Cleaned Data

**Purpose:** Convert raw records into standardized and validated data.

Responsibilities:

- Read records from the Bronze layer.
- Convert source values into appropriate data types.
- Validate employee attributes.
- Perform data cleaning and standardization.
- Identify invalid and duplicate records.
- Maintain batch-level traceability.
- Prepare clean records for dimensional modeling.

Employee Silver table:

`silver.silver_hr_employee`

Attendance Silver table:

`silver.silver_hr_attendance`

### 4.3 Gold Layer – Dimensional Warehouse

**Purpose:** Store structured data for HR analytics and reporting.

Responsibilities:

- Create dimension and fact tables.
- Generate surrogate keys.
- Maintain relationships using primary and foreign keys.
- Implement Slowly Changing Dimension Type 1 and Type 2.
- Support employee snapshot and attendance analytics.
- Provide structured tables for SQL-based reporting.

Main dimension tables:

- dim_employee
- dim_department
- dim_job
- dim_education
- dim_date

Main fact tables:

- fact_employee_snapshot
- fact_attendance

## 5. Warehouse Design

PostgreSQL is the initial data warehouse.

The Gold layer follows a dimensional modeling approach using dimension and fact tables.

### 5.1 Dimension Tables

| Dimension | Purpose |
|---|---|
| dim_employee | Stores employee attributes and historical versions |
| dim_department | Stores department information |
| dim_job | Stores job-related information |
| dim_education | Stores education-related information |
| dim_date | Stores calendar date attributes |

### 5.2 Fact Tables

| Fact Table | Purpose |
|---|---|
| fact_employee_snapshot | Stores employee snapshot measures such as compensation, experience and attrition status |
| fact_attendance | Stores employee attendance measures and attendance status |

### 5.3 Surrogate Keys

Surrogate keys are generated in the warehouse to uniquely identify dimension records.

For example:

- employee_sk identifies an employee dimension version.
- department_sk identifies a department.
- job_sk identifies a job.
- education_sk identifies an education record.
- date_sk identifies a calendar date.

EmployeeNumber is retained as the employee's natural business key.

## 6. Slowly Changing Dimensions

The project implements SCD Type 1 and SCD Type 2 to manage employee attribute changes.

### 6.1 SCD Type 1

SCD Type 1 updates selected employee attributes without maintaining their previous values.

In this project, the selected SCD Type 1 attributes are:

- Age
- Gender

The update is applied to existing employee dimension versions.

### 6.2 SCD Type 2

SCD Type 2 maintains historical versions of selected employee attributes.

The implementation uses:

- effective_start_date
- effective_end_date
- is_current

Selected SCD Type 2 attributes include:

- MaritalStatus
- BusinessTravel
- OverTime
- Department
- Job
- Education

When a tracked change is identified, the existing current record is closed and a new current version is inserted.

**Historical data limitation:** The IBM HR dataset is a point-in-time snapshot. Therefore, SCD Type 2 dates represent observed or supplied change dates in the warehouse, not verified historical business event dates.

## 7. Data Loading Strategy

The pipeline supports controlled and repeatable data loading.

### 7.1 Initial Loading

- The initial execution loads the available employee and attendance datasets.
- Source records are ingested into the Bronze layer.
- Silver transformations prepare standardized records.
- Gold loaders populate dimensions and fact tables.

### 7.2 Batch Identification

- SHA256 hashes are used to identify source records and batches.
- The Airflow ingestion guard checks whether an identical source batch has already been processed.
- Identical batches are skipped.
- Changed source batches with existing Bronze data require review according to the current ingestion guard.

### 7.3 Idempotent Loading

- Duplicate warehouse records are prevented through database constraints and conflict-safe loading.
- Repeated execution does not insert duplicate employee snapshots or attendance facts.
- Dimension and fact loaders verify existing records before inserting new records.

### 7.4 Incremental Processing Limitation

The current implementation uses hash-based batch identification and idempotent loading.

A timestamp-based source watermark is not currently implemented because the original employee dataset does not provide a reliable source update timestamp.

Late-arriving data and changed historical source batches require additional validation and testing.

## 8. Data Flow

The overall data flow is:

```text
Source CSV Files
       |
       v
Python Source Validation
       |
       v
Bronze Ingestion
       |
       v
Silver Transformation
       |
       v
Dimension Loading
       |
       v
Employee Dimension Processing
       |
       v
Employee Snapshot Fact Loading
       |
       v
Attendance Transformation
       |
       v
Attendance Date Dimension
       |
       v
Attendance Fact Loading
       |
       v
HR Analytics
```

Apache Airflow manages task dependencies and execution.

## 9. Orchestration

Apache Airflow is used to coordinate the ETL pipeline.

The DAG identifier is:

`workforce_hr_warehouse_dag`

The DAG contains the following major tasks:

1. validate_source
2. employee_bronze_ingestion
3. employee_silver_transformation
4. load_dimensions
5. load_employee_dimension
6. load_employee_snapshot_fact
7. attendance_bronze_ingestion
8. attendance_silver_transformation
9. ensure_attendance_date_dimension
10. load_attendance_fact

Airflow responsibilities:

- Manage task dependencies.
- Execute ETL scripts.
- Monitor task execution.
- Display task success and failure status.
- Support manual pipeline execution.

**Current configuration:**

- DAG schedule: Manual execution (`schedule=None`).
- Catchup: Disabled.
- Maximum active DAG runs: 1.
- Task retries: 0.

Automatic scheduling and retry policies can be configured in a future improvement.

## 10. Technology Stack

| Technology | Purpose | Reason for Selection |
|---|---|---|
| Python | ETL development | Supports flexible data ingestion, validation and transformation |
| Pandas | Data processing, where used | Provides convenient tabular data handling |
| PostgreSQL | Data warehouse | Supports relational schemas, constraints, transactions and analytical SQL |
| Apache Airflow | Orchestration | Manages task dependencies and pipeline execution |
| Docker | Containerization | Provides consistent and isolated execution environments |
| SQL | Data modeling and analytics | Supports table creation, transformations and analytical queries |
| GitHub | Version control | Maintains source code and project history |
| Pytest | Testing | Supports automated testing of warehouse logic |
| GitHub Actions | CI/CD | Intended for automated code checks and testing |
| Snowflake | Future warehouse platform | Planned option for cloud-based warehouse migration |
| React.js | Future dashboard frontend | Planned interface for HR analytics and pipeline monitoring |

## 11. Analytics and Consumers

The Gold warehouse supports SQL-based HR analytics.

The current analytical scope includes:

- Employee headcount by department.
- Employee attrition analysis.
- Compensation band analysis.
- Average compensation by department.
- Employee experience analysis.
- Overtime and attrition analysis.
- Attendance status analysis.

These analytics help users understand workforce distribution, compensation patterns, employee attrition and attendance.

A React-based dashboard is planned to present analytical results visually.

The planned dashboard may include:

- HR KPI cards.
- Department-wise headcount charts.
- Compensation distribution charts.
- Attrition analysis.
- Attendance summaries.
- Pipeline execution status.
- Data ingestion history.

The dashboard is a planned enhancement and is not part of the currently implemented pipeline.

## 12. Source Data Limitations

The original IBM HR Employee Attrition Dataset is a point-in-time employee snapshot.

It does not provide:

- Verified employee joining dates.
- Actual employee exit dates.
- Historical salary revision records.
- Historical department transfer records.
- Actual attendance history.
- Reliable source update timestamps.

The Attrition field represents a Yes/No status in the source dataset. It does not provide a dated attrition event.

The project therefore does not treat the source as a complete historical HR event system.

Synthetic attendance records and any simulated historical changes introduced for testing are identified separately and must not be interpreted as actual business history.

## 13. Future Enhancements

The following improvements are planned:

1. Develop a React.js dashboard integrated with the existing warehouse.
2. Develop a FastAPI backend for dashboard and file-upload operations.
3. Support CSV, Excel, JSON and Parquet file uploads.
4. Display data validation and processing results.
5. Show Bronze, Silver and Gold pipeline statuses.
6. Display Airflow DAG and task execution status.
7. Add automated CI/CD checks using GitHub Actions.
8. Improve late-arriving data handling and schema drift validation.
9. Configure suitable scheduling and retry policies.
10. Evaluate migration from PostgreSQL to Snowflake.

## 14. Conclusion

The Workforce / HR Dimensional Warehouse provides an organized data engineering solution for employee and attendance data processing. It follows the Bronze, Silver and Gold Medallion Architecture and uses Python, PostgreSQL and Apache Airflow to implement ingestion, transformation, dimensional modeling and orchestration.

The warehouse implements surrogate keys, SCD Type 1 and SCD Type 2, employee snapshot facts and attendance facts. It provides a foundation for HR analytics while clearly identifying the limitations of the original source dataset and distinguishing synthetic test data from actual source information.
