CREATE SCHEMA IF NOT EXISTS silver;

CREATE TABLE IF NOT EXISTS silver.silver_hr_employee (
    silver_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    batch_id UUID NOT NULL,
    source_file VARCHAR(255) NOT NULL,
    source_row_number INTEGER NOT NULL,
    employee_number INTEGER NOT NULL,

    snapshot_date DATE NOT NULL,

    age SMALLINT NOT NULL,
    attrition BOOLEAN NOT NULL,
    business_travel VARCHAR(50) NOT NULL,
    daily_rate INTEGER NOT NULL,
    department VARCHAR(100) NOT NULL,
    distance_from_home SMALLINT NOT NULL,
    education SMALLINT NOT NULL,
    education_field VARCHAR(100) NOT NULL,
    environment_satisfaction SMALLINT NOT NULL,
    gender VARCHAR(20) NOT NULL,
    hourly_rate INTEGER NOT NULL,
    job_involvement SMALLINT NOT NULL,
    job_level SMALLINT NOT NULL,
    job_role VARCHAR(100) NOT NULL,
    job_satisfaction SMALLINT NOT NULL,
    marital_status VARCHAR(30) NOT NULL,
    monthly_income INTEGER NOT NULL,
    monthly_rate INTEGER NOT NULL,
    num_companies_worked SMALLINT NOT NULL,
    overtime BOOLEAN NOT NULL,
    percent_salary_hike SMALLINT NOT NULL,
    performance_rating SMALLINT NOT NULL,
    relationship_satisfaction SMALLINT NOT NULL,
    stock_option_level SMALLINT NOT NULL,
    total_working_years SMALLINT NOT NULL,
    training_times_last_year SMALLINT NOT NULL,
    work_life_balance SMALLINT NOT NULL,
    years_at_company SMALLINT NOT NULL,
    years_in_current_role SMALLINT NOT NULL,
    years_since_last_promotion SMALLINT NOT NULL,
    years_with_curr_manager SMALLINT NOT NULL,

    row_hash CHAR(64) NOT NULL,
    transformed_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT uq_silver_batch_employee
        UNIQUE (batch_id, employee_number),

    CONSTRAINT uq_silver_batch_row
        UNIQUE (batch_id, source_row_number),

    CONSTRAINT chk_silver_age
        CHECK (age > 0),

    CONSTRAINT chk_silver_monthly_income
        CHECK (monthly_income >= 0)
);

CREATE INDEX IF NOT EXISTS idx_silver_employee_number
    ON silver.silver_hr_employee (employee_number);

CREATE INDEX IF NOT EXISTS idx_silver_department
    ON silver.silver_hr_employee (department);

CREATE INDEX IF NOT EXISTS idx_silver_job_role
    ON silver.silver_hr_employee (job_role);

CREATE INDEX IF NOT EXISTS idx_silver_batch_id
    ON silver.silver_hr_employee (batch_id);