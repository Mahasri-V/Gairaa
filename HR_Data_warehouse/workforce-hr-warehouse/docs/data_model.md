# Workforce / HR Dimensional Warehouse – Data Model

## 1. Introduction

The Workforce / HR Dimensional Warehouse uses a dimensional data model to organize employee and attendance information for analytical reporting.

The warehouse follows a star-schema approach with five dimension tables and two fact tables. Surrogate keys are used to establish relationships between dimensions and facts. Slowly Changing Dimensions (SCD) Type 1 and Type 2 are implemented to manage employee attribute changes.

## 2. Source Data Model

The primary employee source is the IBM HR Employee Attrition dataset.

| Property | Description |
|---|---|
| Dataset | IBM HR Employee Attrition |
| Records | 1,470 employees |
| Attributes | 35 columns |
| Natural Key | EmployeeNumber |
| Format | CSV |
| Data Structure | Denormalized flat file |

The source dataset contains employee demographics, department, job information, compensation, job satisfaction, and attrition status.

A separate synthetic attendance dataset is generated for attendance analysis.

**Source limitations:**
- The employee dataset represents a static snapshot.
- Actual employee joining and exit dates are not available.
- Historical department and job transfer records are not available.
- Attendance records are synthetic and must not be treated as real employee attendance history.

## 3. Target Warehouse Model

The Gold layer contains the following tables.

### Dimension tables

1. `dim_employee`
2. `dim_department`
3. `dim_job`
4. `dim_education`
5. `dim_date`

### Fact tables

1. `fact_employee_snapshot`
2. `fact_attendance`

The dimensions provide descriptive information, while the fact tables store measurable employee and attendance information.

## 4. Dimension Tables

### 4.1 dim_employee

Stores employee information and supports SCD Type 1 and SCD Type 2.

| Column | Description |
|---|---|
| employee_sk | Surrogate primary key |
| employee_number | Employee natural key |
| age | Employee age |
| gender | Employee gender |
| marital_status | Marital status |
| business_travel | Business travel category |
| overtime | Overtime indicator |
| department_sk | Department foreign key |
| job_sk | Job foreign key |
| education_sk | Education foreign key |
| effective_start_date | Start date of the dimension version |
| effective_end_date | End date of the dimension version |
| is_current | Identifies the current employee record |

**Primary Key:** `employee_sk`

**Natural Key:** `employee_number`

**SCD implementation:**
- Type 1: Age and Gender are updated in existing employee records.
- Type 2: MaritalStatus, BusinessTravel, OverTime, Department, Job, and Education changes create a new employee dimension version.

The effective dates represent dates observed by the pipeline, not verified historical business-change dates.

### 4.2 dim_department

Stores department information.

| Column | Description |
|---|---|
| department_sk | Surrogate primary key |
| department_name | Department name |

**Primary Key:** `department_sk`

### 4.3 dim_job

Stores employee job information.

| Column | Description |
|---|---|
| job_sk | Surrogate primary key |
| job_role | Employee job role |
| job_level | Job level |

**Primary Key:** `job_sk`

The combination of `job_role` and `job_level` is unique.

### 4.4 dim_education

Stores employee education information.

| Column | Description |
|---|---|
| education_sk | Surrogate primary key |
| education_level | Education level |
| education_field | Education field |

**Primary Key:** `education_sk`

### 4.5 dim_date

Stores calendar date information used for employee snapshots and attendance analysis.

| Column | Description |
|---|---|
| date_sk | Date surrogate key |
| full_date | Actual calendar date |
| year | Calendar year |
| month | Calendar month |
| day | Day of the month |
| quarter | Calendar quarter |

**Primary Key:** `date_sk`

The employee snapshot date represents the observation or ingestion date. It is not the employee's joining date.

## 5. Fact Tables

### 5.1 fact_employee_snapshot

Stores employee snapshot information for analytical reporting.

**Grain:** One record per employee per snapshot date.

| Column | Description |
|---|---|
| snapshot_fact_sk | Surrogate primary key |
| employee_sk | Employee dimension foreign key |
| date_sk | Date dimension foreign key |
| department_sk | Department dimension foreign key |
| job_sk | Job dimension foreign key |
| monthly_income | Employee monthly income |
| daily_rate | Employee daily rate |
| hourly_rate | Employee hourly rate |
| monthly_rate | Employee monthly rate |
| years_at_company | Years spent at the company |
| total_working_years | Total working experience |
| years_in_current_role | Years in the current role |
| attrition | Employee attrition indicator |

**Primary Key:** `snapshot_fact_sk`

**Foreign Keys:**
- `employee_sk` references `dim_employee`.
- `date_sk` references `dim_date`.
- `department_sk` references `dim_department`.
- `job_sk` references `dim_job`.

**Unique Constraint:** `(employee_sk, date_sk)`

Monthly income and other compensation measures represent snapshot values. They should not be summed across multiple snapshots as though they were separate salary payments.

### 5.2 fact_attendance

Stores employee attendance information.

**Grain:** One record per employee per attendance date.

| Column | Description |
|---|---|
| attendance_fact_sk | Surrogate primary key |
| employee_sk | Employee dimension foreign key |
| date_sk | Date dimension foreign key |
| department_sk | Department dimension foreign key |
| attendance_status | PRESENT, ABSENT, or LEAVE |
| work_hours | Total working hours |
| overtime_hours | Overtime hours |
| record_type | Identifies the record source |

**Primary Key:** `attendance_fact_sk`

**Foreign Keys:**
- `employee_sk` references `dim_employee`.
- `date_sk` references `dim_date`.
- `department_sk` references `dim_department`.

**Unique Constraint:** `(employee_sk, date_sk)`

The current attendance table accepts `SYNTHETIC` as its record type. Attendance information is generated for demonstration and analytical testing.

## 6. Star Schema Architecture

The warehouse uses two related star-schema structures:

- Employee Snapshot Star Schema
- Attendance Star Schema

Both fact tables connect to shared dimensions.

```mermaid
erDiagram
    dim_employee ||--o{ fact_employee_snapshot : employee_sk
    dim_department ||--o{ fact_employee_snapshot : department_sk
    dim_job ||--o{ fact_employee_snapshot : job_sk
    dim_date ||--o{ fact_employee_snapshot : date_sk

    dim_employee ||--o{ fact_attendance : employee_sk
    dim_department ||--o{ fact_attendance : department_sk
    dim_date ||--o{ fact_attendance : date_sk

    dim_employee {
        bigint employee_sk PK
        int employee_number
        date effective_start_date
        date effective_end_date
        boolean is_current
    }

    dim_department {
        int department_sk PK
        varchar department_name
    }

    dim_job {
        int job_sk PK
        varchar job_role
        smallint job_level
    }

    dim_education {
        int education_sk PK
        smallint education_level
        varchar education_field
    }

    dim_date {
        int date_sk PK
        date full_date
        smallint year
        smallint month
        smallint day
        smallint quarter
    }

    fact_employee_snapshot {
        bigint snapshot_fact_sk PK
        bigint employee_sk FK
        int date_sk FK
        int department_sk FK
        int job_sk FK
        int monthly_income
        boolean attrition
    }

    fact_attendance {
        bigint attendance_fact_sk PK
        bigint employee_sk FK
        int date_sk FK
        bigint department_sk FK
        varchar attendance_status
        numeric work_hours
        numeric overtime_hours
        varchar record_type
    }
```

Note: `dim_education` is maintained as a dimension table, but it is not directly referenced by either fact table in the current Gold schema. Education is associated with employee dimension records.

## 7. Surrogate Key Strategy

Surrogate keys are generated using PostgreSQL identity columns.

| Dimension / Fact | Surrogate Key |
|---|---|
| dim_employee | employee_sk |
| dim_department | department_sk |
| dim_job | job_sk |
| dim_education | education_sk |
| dim_date | date_sk |
| fact_employee_snapshot | snapshot_fact_sk |
| fact_attendance | attendance_fact_sk |

Surrogate keys provide stable warehouse identifiers and separate warehouse relationships from source-system natural keys.

## 8. Slowly Changing Dimensions

The employee dimension supports two SCD strategies.

### SCD Type 1

Type 1 updates an existing employee record without maintaining its previous attribute value.

Current Type 1 attributes:
- Age
- Gender

### SCD Type 2

Type 2 maintains historical versions of employee records.

Tracked attributes:
- Marital Status
- Business Travel
- Overtime
- Department
- Job
- Education

When a tracked change is detected:
1. The existing current record is closed.
2. Its effective end date is updated.
3. A new employee dimension version is inserted.
4. The new version is marked as current.

The current record is identified using `is_current = TRUE`.

Because the source dataset is a static snapshot, effective dates represent pipeline observation dates rather than verified historical change dates.

## 9. Data Relationships

The warehouse relationships are:

- One employee can have multiple employee snapshot records across different dates.
- One department can be associated with multiple employee snapshot records.
- One job can be associated with multiple employee snapshot records.
- One date can be associated with multiple employee snapshots.
- One employee can have multiple attendance records across different dates.
- One department can be associated with multiple attendance records.
- One date can be associated with multiple attendance records.

The unique constraints prevent duplicate employee snapshot records and duplicate employee attendance records for the same date.

## 10. Data Quality and Constraints

The Gold schema enforces data integrity through:

- Primary key constraints.
- Foreign key constraints.
- Unique constraints.
- Employee effective-date validation.
- Attendance status validation.
- Synthetic attendance record-type validation.

The employee dimension also uses a partial unique index to ensure only one current record exists for each employee natural key.

## 11. Source Data Limitations

The IBM HR Employee Attrition dataset does not provide historical employee changes, actual attendance, or dated attrition events.

Therefore:

- Employee snapshot dates represent observation dates.
- SCD Type 2 history is based on observed changes.
- Attendance data is synthetic.
- Attrition analysis is based on the supplied Yes/No status.
- The warehouse does not claim to reconstruct actual historical employee movements.

## 12. Conclusion

The Workforce / HR Dimensional Warehouse uses a dimensional model with shared dimensions and two fact tables to support employee snapshot and attendance analytics. Surrogate keys, referential integrity, and SCD Type 1 and Type 2 provide a structured approach to managing employee information. The model supports headcount, compensation, attrition, and attendance reporting while clearly identifying the limitations of static source data and synthetic attendance records.