## 1. Technology Stack and Justification

| Technology | Version / Tool | Purpose | Why It Was Selected |
|---|---|---|---|
| Python | 3.12 | ETL development | Provides a flexible programming environment for CSV ingestion, data validation, transformation and automation. |
| Pandas | Python library | Data processing | Simplifies reading, cleaning, manipulating and transforming structured employee and attendance datasets. |
| PostgreSQL | 16 | Data warehouse | Provides a reliable relational database with schemas, primary keys, foreign keys, constraints and SQL support for dimensional modeling. |
| Apache Airflow | 3.x | Workflow orchestration | Manages task dependencies, pipeline execution, monitoring and workflow failure handling through DAGs. |
| Docker | Docker Compose | Containerization | Provides an isolated and reproducible environment for running Airflow and PostgreSQL services without installing each service directly on the host system. |
| SQL | PostgreSQL SQL | Data modeling and analytics | Supports table creation, dimensional modeling, data loading, joins, aggregations and workforce reporting. |
| Pytest | Python library | Automated testing | Helps verify SCD1 and SCD2 behavior, data loading logic and other important pipeline functions. |
| Git and GitHub | Version control | Source code management | Supports code versioning, change tracking and project collaboration. |
| GitHub Actions | CI/CD | Automated checks | Supports automated code validation and testing when changes are pushed to the repository. |

### Technology Selection Summary

**Python:** Selected because it supports the complete ETL process, including reading CSV files, validating records, cleaning data and loading transformed data into the warehouse.

**PostgreSQL:** Selected because the project requires a relational warehouse that can store Bronze, Silver and Gold schemas, support star-schema relationships and execute analytical SQL queries.

**Apache Airflow:** Selected because the project contains multiple dependent ETL tasks. Airflow manages their execution order, monitors task status and provides centralized workflow management.

**Docker:** Selected because it makes the project environment easier to configure, isolate and reproduce. Docker Compose manages the required Airflow and PostgreSQL services.

**Overall:** These technologies work together to create a containerized, orchestrated and SQL-based workforce data warehouse.

PostgreSQL is used for the current implementation. The design may be adapted for a future Snowflake migration.
