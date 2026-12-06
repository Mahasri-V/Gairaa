
-- ============================================================
-- SILVER LAYER - ATTENDANCE
-- Typed and validated synthetic attendance records
-- ============================================================

CREATE SCHEMA IF NOT EXISTS silver;

CREATE TABLE IF NOT EXISTS silver.silver_hr_attendance (
    silver_attendance_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    batch_id UUID NOT NULL,
    source_row_number INTEGER NOT NULL,

    employee_number VARCHAR(50) NOT NULL,
    attendance_date DATE NOT NULL,

    attendance_status VARCHAR(20) NOT NULL,
    work_hours NUMERIC(5,2) NOT NULL,
    overtime_hours NUMERIC(5,2) NOT NULL,

    record_type VARCHAR(20) NOT NULL,
    row_hash CHAR(64) NOT NULL,

    transformed_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT uq_silver_attendance_batch_employee_date
        UNIQUE (batch_id, employee_number, attendance_date),

    CONSTRAINT uq_silver_attendance_batch_row
        UNIQUE (batch_id, source_row_number),

    CONSTRAINT chk_silver_attendance_status
        CHECK (attendance_status IN ('PRESENT', 'ABSENT', 'LEAVE')),

    CONSTRAINT chk_silver_attendance_work_hours
        CHECK (work_hours BETWEEN 0 AND 24),

    CONSTRAINT chk_silver_attendance_overtime
        CHECK (overtime_hours BETWEEN 0 AND 24),

    CONSTRAINT chk_silver_attendance_record_type
        CHECK (record_type = 'SYNTHETIC'),

    CONSTRAINT chk_silver_attendance_absent_leave_hours
        CHECK (
            attendance_status = 'PRESENT'
            OR (work_hours = 0 AND overtime_hours = 0)
        )
);

CREATE INDEX IF NOT EXISTS idx_silver_attendance_employee
    ON silver.silver_hr_attendance(employee_number);

CREATE INDEX IF NOT EXISTS idx_silver_attendance_date
    ON silver.silver_hr_attendance(attendance_date);

CREATE INDEX IF NOT EXISTS idx_silver_attendance_batch
    ON silver.silver_hr_attendance(batch_id);
