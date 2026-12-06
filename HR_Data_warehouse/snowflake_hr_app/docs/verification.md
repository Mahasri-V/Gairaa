# Verification guide

All SQL below is read-only. Run from an interactive terminal with the Snowflake session available to the connector.

## Verify connection and live context

```powershell
@'
from processing.connection import connect
conn = connect()
try:
    cur = conn.cursor()
    cur.execute("SELECT CURRENT_DATABASE(),CURRENT_SCHEMA(),CURRENT_WAREHOUSE(),CURRENT_ROLE()")
    print(cur.fetchone())
    cur.close()
finally:
    conn.close()
'@ | python -
```

For the command above, set the working directory to `snowflake_hr_app` or add it to `PYTHONPATH`.

## Verify new app tables and a completed batch

After an upload has completed, query the app control and layer tables:

```sql
SELECT BATCH_ID, SOURCE_FILE, FILE_FORMAT, STATUS, TOTAL_RECORDS,
       BRONZE_RECORDS, SILVER_VALID_RECORDS, REJECTED_RECORDS,
       DUPLICATE_RECORDS, GOLD_RECORDS, ERROR_DETAILS
FROM WORKFORCE_HR_DW.CONTROL.APP_UPLOAD_BATCH
ORDER BY CREATED_AT DESC LIMIT 10;

SELECT BATCH_ID, COUNT(*) AS ROWS
FROM WORKFORCE_HR_DW.BRONZE.APP_UPLOAD_RECORD
GROUP BY BATCH_ID ORDER BY BATCH_ID;

SELECT BATCH_ID, ROW_STATUS, COUNT(*) AS ROWS
FROM WORKFORCE_HR_DW.SILVER.APP_CLEAN_RECORD
GROUP BY BATCH_ID, ROW_STATUS ORDER BY BATCH_ID, ROW_STATUS;

SELECT BATCH_ID, COUNT(*) AS ROWS
FROM WORKFORCE_HR_DW.GOLD.APP_FACT_HR_RECORD
GROUP BY BATCH_ID ORDER BY BATCH_ID;
```

Never treat local parser tests as evidence of a Snowflake write. Record API health, batch status, and these query results separately.
