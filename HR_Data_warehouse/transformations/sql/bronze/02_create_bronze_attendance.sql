
-- ============================================================
-- BRONZE LAYER - SYNTHETIC ATTENDANCE
-- ============================================================

CREATE SCHEMA IF NOT EXISTS bronze;

CREATE TABLE IF NOT EXISTS bronze.bronze_hr_attendance (
    bronze_attendance_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    batch_id UUID NOT NULL,
    source_file VARCHAR(255) NOT NULL,
    source_row_number INTEGER NOT NULL,
    employee_number VARCHAR(50) NOT NULL,
    attendance_date DATE NOT NULL,
    row_hash CHAR(64) NOT NULL,
    raw_data JSONB NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT uq_bronze_attendance_batch_row
        UNIQUE (batch_id, source_row_number)
);

CREATE INDEX IF NOT EXISTS idx_bronze_attendance_employee
    ON bronze.bronze_hr_attendance(employee_number);

CREATE INDEX IF NOT EXISTS idx_bronze_attendance_batch
    ON bronze.bronze_hr_attendance(batch_id);

CREATE INDEX IF NOT EXISTS idx_bronze_attendance_date
    ON bronze.bronze_hr_attendance(attendance_date);
