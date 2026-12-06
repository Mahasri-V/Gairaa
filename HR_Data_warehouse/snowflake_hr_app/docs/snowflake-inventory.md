# Read-only Snowflake inventory

Inventory was provided from a successful authenticated terminal query on 6 December 2026. No Snowflake objects or data were changed during this inspection.

- Current database: `WORKFORCE_HR_DW`
- Current schema: `BRONZE`
- Current warehouse: `HR_ETL_WH`
- Schemas found: `BRONZE`, `SILVER`, `GOLD`, `CONTROL`, `INFORMATION_SCHEMA`, `PUBLIC`

## Existing objects and columns

### BRONZE

- `BRONZE_HR_ATTENDANCE`: `BRONZE_ATTENDANCE_ID`, `BATCH_ID`, `SOURCE_FILE`, `SOURCE_ROW_NUMBER`, `EMPLOYEE_NUMBER`, `ATTENDANCE_DATE`, `ROW_HASH`, `RAW_DATA`, `INGESTED_AT`
- `BRONZE_HR_EMPLOYEE`: `BRONZE_ID`, `BATCH_ID`, `SOURCE_FILE`, `SOURCE_ROW_NUMBER`, `EMPLOYEE_NUMBER`, `ROW_HASH`, `RAW_DATA`, `INGESTED_AT`
- `RAW_HR_EMPLOYEE`: existing wide raw employee table with employee, attrition, compensation, department, job, education, source, batch, row, and ingestion fields. Full columns were returned by `DESC TABLE` in the inventory output.

### SILVER

- `CLEAN_HR_ATTENDANCE`: `EMPLOYEE_NUMBER`, `ATTENDANCE_DATE`, `ATTENDANCE_STATUS`, `WORK_HOURS`, `OVERTIME_HOURS`, `RECORD_TYPE`, `SOURCE_FILE`, `BATCH_ID`, `SOURCE_ROW_NUMBER`, `SILVER_CREATED_AT`
- `CLEAN_HR_EMPLOYEE`: typed employee fields plus `SOURCE_FILE`, `BATCH_ID`, `SOURCE_ROW_NUMBER`, `SILVER_CREATED_AT`. The full typed field list is in the original `DESC TABLE` output.

### GOLD

- `DIM_DATE`: `DATE_KEY`, `FULL_DATE`, `DAY_NUMBER`, `MONTH_NUMBER`, `MONTH_NAME`, `QUARTER_NUMBER`, `YEAR_NUMBER`, `DAY_OF_WEEK`, `WEEKEND_FLAG`, `CREATED_AT`
- `DIM_DEPARTMENT`: `DEPARTMENT_SK`, `DEPARTMENT_NAME`, `CREATED_AT`
- `DIM_EMPLOYEE`: employee attributes, SCD effective dates/current flag/version, and created/updated timestamps
- `DIM_JOB`: `JOB_SK`, `JOB_ROLE`, `JOB_LEVEL`, `CREATED_AT`
- `FACT_ATTENDANCE`: attendance key, employee/date keys, status, check-in/out, hours, synthetic flag, created timestamp
- `FACT_EMPLOYEE`: employee/department/job/date keys, employee number, compensation, headcount, attrition/overtime flags, source batch, created timestamp
- `HR_EMPLOYEE_CHANGE_STAGE`: `EMPLOYEE_NUMBER`, `DISTANCE_FROM_HOME`, `CHANGE_DATE`, `IS_SYNTHETIC`

### CONTROL

- `ETL_BATCH_LOG`: `BATCH_ID`, `PIPELINE_NAME`, `SOURCE_NAME`, start/completion times, status, source/inserted/updated counts, error, created timestamp
- `ETL_WATERMARK`: `PIPELINE_NAME`, last successful load timestamp/batch, updated timestamp

## Additive app tables

The new application uses separate `APP_` objects so its writes do not alter or overwrite the listed legacy objects: `CONTROL.APP_UPLOAD_BATCH`, `BRONZE.APP_UPLOAD_RECORD`, `SILVER.APP_CLEAN_RECORD`, `SILVER.APP_QUALITY_METRIC`, `GOLD.APP_DIM_DEPARTMENT`, `GOLD.APP_DIM_JOB`, `GOLD.APP_DIM_DATE`, `GOLD.APP_DIM_EMPLOYEE`, and `GOLD.APP_FACT_HR_RECORD`.
