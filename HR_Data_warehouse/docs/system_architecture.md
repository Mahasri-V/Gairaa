# System Architecture – Workforce / HR Dimensional Warehouse

## 1. Architecture Overview

The Workforce / HR Dimensional Warehouse is an end-to-end data engineering platform that collects employee and attendance data, validates and transforms the records, and stores them in a PostgreSQL dimensional warehouse.

The architecture follows a Bronze, Silver and Gold data processing approach. Apache Airflow orchestrates the pipeline, Python performs ingestion and transformation, and Docker provides the containerized execution environment.

## 2. System Architecture Diagram

```mermaid
flowchart TD
    subgraph SOURCES["Data Sources"]
        A["IBM HR Employee CSV"]
        B["Synthetic Attendance CSV"]
    end

    subgraph RUNTIME["Docker Environment"]
        AF["Apache Airflow"]
        PY["Python ETL and Validation"]

        subgraph WAREHOUSE["PostgreSQL Data Warehouse"]
            BR["Bronze Layer<br/>Raw Records"]
            SI["Silver Layer<br/>Cleaned and Validated Records"]
            GO["Gold Layer<br/>Dimensions and Fact Tables"]
        end
    end

    A --> PY
    B --> PY
    PY --> BR
    BR --> SI
    SI --> GO

    AF -. "Orchestrates" .-> PY
    AF -. "Monitors Pipeline" .-> BR
    AF -. "Monitors Pipeline" .-> SI
    AF -. "Monitors Pipeline" .-> GO

    GO --> SQL["SQL Analytics"]
    SQL --> REPORT["HR Reports"]
    GO -. "Planned Data Access" .-> REACT["React HR Dashboard<br/>(Planned)"]

    classDef planned stroke-dasharray: 5 5
    class REACT planned
```

**Diagram explanation:**

- Data sources provide employee and attendance records.
- Python reads, validates and processes the source data.
- Bronze stores raw ingested records.
- Silver stores cleaned and validated records.
- Gold contains dimensional models and fact tables.
- PostgreSQL stores the warehouse schemas.
- Airflow orchestrates and monitors the ETL workflow.
- SQL analytics generates workforce reports.
- A React HR dashboard is planned as a future consumer; it is not yet implemented.

## 3. Architecture Components

| Component | Responsibility |
|---|---|
| IBM HR CSV | Provides original employee data |
| Synthetic Attendance CSV | Provides demonstration attendance data |
| Python | Performs ingestion, validation and transformation |
| Bronze Layer | Stores raw ingested records |
| Silver Layer | Stores cleaned and validated records |
| Gold Layer | Stores dimensional models and fact tables |
| PostgreSQL | Stores the warehouse data and schemas |
| Apache Airflow | Orchestrates and monitors pipeline tasks |
| Docker | Runs application services in containers |
| SQL | Supports workforce analytics and reporting |
| React Dashboard | Planned consumer for interactive HR analytics |

## 4. Data Flow

1. Employee and synthetic attendance CSV files act as the source data.
2. Python ingestion scripts read and validate the input records.
3. Validated source records are loaded into the Bronze layer.
4. Transformation scripts clean and prepare the records for the Silver layer.
5. Warehouse loading scripts populate Gold dimensions and fact tables.
6. PostgreSQL stores the Bronze, Silver and Gold warehouse schemas.
7. SQL analytics queries generate workforce insights and HR reports.
8. A React dashboard is planned to provide a visual interface for HR analytics.

## 5. Orchestration

Apache Airflow manages the workflow through the `workforce_hr_warehouse_dag` DAG.

The DAG contains source validation, employee ingestion and transformation, attendance ingestion and transformation, dimension loading, fact loading and date dimension preparation tasks.

Task dependencies ensure that downstream processing runs after its required upstream tasks succeed.

## 6. Deployment Architecture

Docker provides the containerized environment for the project services.

The project uses PostgreSQL for the workforce warehouse and Apache Airflow services for workflow execution, scheduling and monitoring.

Docker Compose manages the configured services and their communication.

## 7. Data Consumers

### Implemented Consumer

**SQL Analytics and HR Reports**

The existing SQL analytics queries support:

- Department-wise headcount
- Attrition analysis
- Compensation band analysis
- Employee experience analysis
- Attendance percentage and absence analysis
- Overtime analysis

### Planned Consumer

**React HR Dashboard**

A React-based dashboard is planned to present workforce metrics and analytics through interactive visualizations. Dashboard implementation and integration are future work.

## 8. Architecture Limitations

- The original IBM HR dataset is a static employee dataset.
- Attendance data is synthetic demonstration data, not actual company attendance.
- Historical employee changes are limited by the information available in the source dataset.
- The React dashboard is planned and not currently implemented.
