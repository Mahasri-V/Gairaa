
CREATE TABLE IF NOT EXISTS gold.fact_attendance (
    attendance_fact_sk BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    employee_sk BIGINT NOT NULL,
    date_sk INTEGER NOT NULL,
    department_sk INTEGER NOT NULL,

    attendance_status VARCHAR(20) NOT NULL,
    work_hours NUMERIC(5,2) NOT NULL,
    overtime_hours NUMERIC(5,2) NOT NULL,

    record_type VARCHAR(20) NOT NULL,

    -- Foreign key constraints
    CONSTRAINT fk_attendance_employee
        FOREIGN KEY (employee_sk)
        REFERENCES gold.dim_employee(employee_sk),

    CONSTRAINT fk_attendance_date
        FOREIGN KEY (date_sk)
        REFERENCES gold.dim_date(date_sk),

    CONSTRAINT fk_attendance_department
        FOREIGN KEY (department_sk)
        REFERENCES gold.dim_department(department_sk),

    -- Prevent duplicate employee attendance on the same date
    CONSTRAINT uq_attendance_employee_date
        UNIQUE (employee_sk, date_sk),

    -- Validate attendance status
    CONSTRAINT chk_fact_attendance_status
        CHECK (attendance_status IN ('PRESENT', 'ABSENT', 'LEAVE')),

    -- Only synthetic attendance records are accepted
    CONSTRAINT chk_fact_attendance_record_type
        CHECK (record_type = 'SYNTHETIC')
);

-- Indexes for analytical query performance
CREATE INDEX IF NOT EXISTS idx_fact_attendance_employee
    ON gold.fact_attendance(employee_sk);

CREATE INDEX IF NOT EXISTS idx_fact_attendance_date
    ON gold.fact_attendance(date_sk);

CREATE INDEX IF NOT EXISTS idx_fact_attendance_department
    ON gold.fact_attendance(department_sk);
