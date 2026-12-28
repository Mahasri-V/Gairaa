
-- SCD TYPE 1 SUPPORT
-- Operational data-quality note.
-- Not an original IBM HR dataset column.

ALTER TABLE gold.dim_employee
ADD COLUMN IF NOT EXISTS data_quality_note TEXT
NOT NULL DEFAULT 'Not reviewed';

-- Verify the new column
SELECT
    column_name,
    data_type,
    column_default
FROM information_schema.columns
WHERE table_schema = 'gold'
  AND table_name = 'dim_employee'
  AND column_name = 'data_quality_note';
