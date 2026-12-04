
-- ============================================================
-- WORKFORCE HR DATA WAREHOUSE
-- ATTENDANCE ANALYTICS
-- Source: Synthetic attendance demonstration records
-- ============================================================


-- 1. OVERALL ATTENDANCE SUMMARY
-- Leave days are excluded from the attendance-rate denominator.
-- Attendance Rate = Present / (Present + Absent) * 100

SELECT
    COUNT(*) AS total_records,

    COUNT(*) FILTER (
        WHERE attendance_status = 'PRESENT'
    ) AS present_days,

    COUNT(*) FILTER (
        WHERE attendance_status = 'ABSENT'
    ) AS absent_days,

    COUNT(*) FILTER (
        WHERE attendance_status = 'LEAVE'
    ) AS leave_days,

    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE attendance_status = 'PRESENT'
        ) /
        NULLIF(
            COUNT(*) FILTER (
                WHERE attendance_status IN ('PRESENT', 'ABSENT')
            ), 0
        ),
        2
    ) AS attendance_percentage

FROM gold.fact_attendance;


-- 2. DEPARTMENT-WISE ATTENDANCE ANALYSIS

SELECT
    dep.department_name,

    COUNT(*) AS total_records,

    COUNT(*) FILTER (
        WHERE f.attendance_status = 'PRESENT'
    ) AS present_days,

    COUNT(*) FILTER (
        WHERE f.attendance_status = 'ABSENT'
    ) AS absent_days,

    COUNT(*) FILTER (
        WHERE f.attendance_status = 'LEAVE'
    ) AS leave_days,

    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE f.attendance_status = 'PRESENT'
        ) /
        NULLIF(
            COUNT(*) FILTER (
                WHERE f.attendance_status IN ('PRESENT', 'ABSENT')
            ), 0
        ),
        2
    ) AS attendance_percentage

FROM gold.fact_attendance f
JOIN gold.dim_department dep
    ON f.department_sk = dep.department_sk

GROUP BY dep.department_name
ORDER BY attendance_percentage DESC;


-- 3. EMPLOYEE-WISE ABSENTEEISM ANALYSIS

SELECT
    e.employee_number,
    dep.department_name,

    COUNT(*) FILTER (
        WHERE f.attendance_status = 'PRESENT'
    ) AS present_days,

    COUNT(*) FILTER (
        WHERE f.attendance_status = 'ABSENT'
    ) AS absent_days,

    COUNT(*) FILTER (
        WHERE f.attendance_status = 'LEAVE'
    ) AS leave_days,

    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE f.attendance_status = 'ABSENT'
        ) /
        NULLIF(
            COUNT(*) FILTER (
                WHERE f.attendance_status IN ('PRESENT', 'ABSENT')
            ), 0
        ),
        2
    ) AS absenteeism_percentage

FROM gold.fact_attendance f
JOIN gold.dim_employee e
    ON f.employee_sk = e.employee_sk
JOIN gold.dim_department dep
    ON f.department_sk = dep.department_sk

GROUP BY
    e.employee_number,
    dep.department_name

ORDER BY absenteeism_percentage DESC,
         absent_days DESC;


-- 4. MONTHLY ATTENDANCE TREND

SELECT
    EXTRACT(YEAR FROM d.full_date)::INTEGER AS attendance_year,
    EXTRACT(MONTH FROM d.full_date)::INTEGER AS attendance_month,

    COUNT(*) FILTER (
        WHERE f.attendance_status = 'PRESENT'
    ) AS present_days,

    COUNT(*) FILTER (
        WHERE f.attendance_status = 'ABSENT'
    ) AS absent_days,

    COUNT(*) FILTER (
        WHERE f.attendance_status = 'LEAVE'
    ) AS leave_days,

    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE f.attendance_status = 'PRESENT'
        ) /
        NULLIF(
            COUNT(*) FILTER (
                WHERE f.attendance_status IN ('PRESENT', 'ABSENT')
            ), 0
        ),
        2
    ) AS attendance_percentage

FROM gold.fact_attendance f
JOIN gold.dim_date d
    ON f.date_sk = d.date_sk

GROUP BY
    EXTRACT(YEAR FROM d.full_date),
    EXTRACT(MONTH FROM d.full_date)

ORDER BY attendance_year, attendance_month;


-- 5. DEPARTMENT-WISE OVERTIME ANALYSIS

SELECT
    dep.department_name,

    COUNT(DISTINCT f.employee_sk) AS employees,

    ROUND(SUM(f.overtime_hours), 2) AS total_overtime_hours,

    ROUND(AVG(f.overtime_hours), 2) AS average_overtime_hours,

    COUNT(*) FILTER (
        WHERE f.overtime_hours > 0
    ) AS overtime_records

FROM gold.fact_attendance f
JOIN gold.dim_department dep
    ON f.department_sk = dep.department_sk

WHERE f.attendance_status = 'PRESENT'

GROUP BY dep.department_name
ORDER BY total_overtime_hours DESC;


-- 6. DAILY ATTENDANCE TREND

SELECT
    d.full_date,

    COUNT(*) FILTER (
        WHERE f.attendance_status = 'PRESENT'
    ) AS present_employees,

    COUNT(*) FILTER (
        WHERE f.attendance_status = 'ABSENT'
    ) AS absent_employees,

    COUNT(*) FILTER (
        WHERE f.attendance_status = 'LEAVE'
    ) AS employees_on_leave

FROM gold.fact_attendance f
JOIN gold.dim_date d
    ON f.date_sk = d.date_sk

GROUP BY d.full_date
ORDER BY d.full_date;


-- 7. ATTENDANCE DATA QUALITY SUMMARY

SELECT
    COUNT(*) AS total_records,

    COUNT(DISTINCT employee_sk) AS unique_employees,

    COUNT(DISTINCT date_sk) AS unique_dates,

    COUNT(*) FILTER (
        WHERE record_type = 'SYNTHETIC'
    ) AS synthetic_records,

    COUNT(*) FILTER (
        WHERE work_hours < 0 OR overtime_hours < 0
    ) AS invalid_hour_records

FROM gold.fact_attendance;
