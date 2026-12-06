# New files in this implementation

No existing file was edited. New files and their roles:

- `__init__.py`, `backend/__init__.py`, `processing/__init__.py`: package markers.
- `README.md`: architecture, configuration, setup, deployment, and run instructions.
- `backend/main.py`: FastAPI upload, preview, run, history, status, quality, layer, health, and analytics endpoints.
- `processing/connection.py`: Snowflake connector wrapper; uses a server-side PAT when configured, otherwise the existing local OAuth connection function.
- `processing/files.py`: chunked CSV/JSON/Parquet readers and bounded Excel parser.
- `processing/transform.py`: column/value normalization, schema inference, dataset recognition, duplicate hashes, and validation.
- `processing/pipeline.py`: batch tracking, Snowflake DDL bootstrap for new tables, and Bronze/Silver/Gold writes.
- `sql/control/01_app_upload_batch.sql`: additive app batch registry.
- `sql/bronze/01_app_upload_records.sql`: additive raw `VARIANT` Bronze table.
- `sql/silver/01_app_clean_records.sql`: additive clean record and column quality tables.
- `sql/gold/01_app_dimensions_and_fact.sql`: additive dimensions and fact table.
- `frontend/package.json`, `vite.config.js`, `eslint.config.js`, `index.html`, `src/main.jsx`, `src/App.jsx`, and `src/styles.css`: Vite, React, Recharts dashboard, upload flow, layer views, analytics, and quality/history pages.
- `requirements.txt`, `requirements-airflow.txt`: app and Airflow worker dependencies.
- `.env.example`, `.gitignore`: app settings example and app-local generated-file exclusions.
- `docs/new-files.md`, `docs/snowflake-inventory.md`, `docs/verification.md`: implementation manifest, read-only live inventory, and verification steps.
- `tests/test_processing.py`: parser, schema, and FastAPI route-registration tests.
- `tests/fixtures/employee_smoke.csv`: clearly synthetic end-to-end upload fixture.
- `../dags/workforce_hr_snowflake_upload_dag.py`: separate upload-triggered Snowflake Airflow DAG.
- `storage/uploads/.gitkeep`: keeps the new upload directory present; actual uploads are ignored by Git.
