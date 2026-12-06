
CREATE SCHEMA IF NOT EXISTS bronze;

CREATE TABLE IF NOT EXISTS bronze.bronze_hr_employee (
    bronze_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    batch_id UUID NOT NULL,
    source_file VARCHAR(255) NOT NULL,
    source_row_number INTEGER NOT NULL,
    employee_number VARCHAR(50),
    row_hash CHAR(64) NOT NULL,
    raw_data JSONB NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT uq_bronze_batch_row
        UNIQUE (batch_id, source_row_number)
);

CREATE INDEX IF NOT EXISTS idx_bronze_employee_number
    ON bronze.bronze_hr_employee (employee_number);

CREATE INDEX IF NOT EXISTS idx_bronze_batch_id
    ON bronze.bronze_hr_employee (batch_id);
