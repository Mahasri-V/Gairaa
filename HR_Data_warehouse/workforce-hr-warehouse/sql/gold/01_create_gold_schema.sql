
CREATE SCHEMA IF NOT EXISTS gold;

-- 1. Department dimension
CREATE TABLE IF NOT EXISTS gold.dim_department (
    department_sk INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    department_name VARCHAR(100) NOT NULL UNIQUE
);

-- 2. Job dimension
CREATE TABLE IF NOT EXISTS gold.dim_job (
    job_sk INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    job_role VARCHAR(100) NOT NULL,
    job_level SMALLINT NOT NULL,
    UNIQUE (job_role, job_level)
);

-- 3. Education dimension
CREATE TABLE IF NOT EXISTS gold.dim_education (
    education_sk INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    education_level SMALLINT NOT NULL UNIQUE,
    education_field VARCHAR(100) NOT NULL
);

-- 4. Date dimension
CREATE TABLE IF NOT EXISTS gold.dim_date (
    date_sk INTEGER PRIMARY KEY,
    full_date DATE NOT NULL UNIQUE,
    year SMALLINT NOT NULL,
    month SMALLINT NOT NULL,
    day SMALLINT NOT NULL,
    quarter SMALLINT NOT NULL
);

-- 5. Employee dimension with SCD Type 1 and Type 2 support
CREATE TABLE IF NOT EXISTS gold.dim_employee (
    employee_sk BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    employee_number INTEGER NOT NULL,

    age SMALLINT NOT NULL,
    gender VARCHAR(20) NOT NULL,
    marital_status VARCHAR(30) NOT NULL,

    business_travel VARCHAR(50) NOT NULL,
    overtime BOOLEAN NOT NULL,

    department_sk INTEGER NOT NULL
        REFERENCES gold.dim_department(department_sk),

    job_sk INTEGER NOT NULL
        REFERENCES gold.dim_job(job_sk),

    education_sk INTEGER NOT NULL
        REFERENCES gold.dim_education(education_sk),

    effective_start_date DATE NOT NULL,
    effective_end_date DATE NOT NULL DEFAULT '9999-12-31',
    is_current BOOLEAN NOT NULL DEFAULT TRUE,

    CONSTRAINT chk_employee_effective_dates
        CHECK (effective_start_date <= effective_end_date)
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_dim_employee_current
ON gold.dim_employee(employee_number)
WHERE is_current = TRUE;

CREATE INDEX IF NOT EXISTS idx_dim_employee_natural_key
ON gold.dim_employee(employee_number);

-- 6. Employee snapshot fact table
CREATE TABLE IF NOT EXISTS gold.fact_employee_snapshot (
    snapshot_fact_sk BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    employee_sk BIGINT NOT NULL
        REFERENCES gold.dim_employee(employee_sk),

    date_sk INTEGER NOT NULL
        REFERENCES gold.dim_date(date_sk),

    department_sk INTEGER NOT NULL
        REFERENCES gold.dim_department(department_sk),

    job_sk INTEGER NOT NULL
        REFERENCES gold.dim_job(job_sk),

    monthly_income INTEGER NOT NULL,
    daily_rate INTEGER NOT NULL,
    hourly_rate INTEGER NOT NULL,
    monthly_rate INTEGER NOT NULL,

    years_at_company SMALLINT NOT NULL,
    total_working_years SMALLINT NOT NULL,
    years_in_current_role SMALLINT NOT NULL,

    attrition BOOLEAN NOT NULL,

    CONSTRAINT uq_employee_snapshot
        UNIQUE (employee_sk, date_sk)
);

CREATE INDEX IF NOT EXISTS idx_fact_snapshot_date
ON gold.fact_employee_snapshot(date_sk);

CREATE INDEX IF NOT EXISTS idx_fact_snapshot_employee
ON gold.fact_employee_snapshot(employee_sk);
