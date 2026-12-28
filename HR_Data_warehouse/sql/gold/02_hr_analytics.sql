
-- ============================================================
-- WORKFORCE HR DATA WAREHOUSE
-- GOLD LAYER - HR ANALYTICS QUERIES
-- ============================================================

-- 1. Employee headcount by department
SELECT
    d.department_name,
    COUNT(DISTINCT f.employee_sk) AS employee_count
FROM gold.fact_employee_snapshot f
JOIN gold.dim_department d
    ON f.department_sk = d.department_sk
GROUP BY d.department_name
ORDER BY employee_count DESC;


-- 2. Employee headcount by job role
SELECT
    j.job_role,
    COUNT(DISTINCT f.employee_sk) AS employee_count
FROM gold.fact_employee_snapshot f
JOIN gold.dim_job j
    ON f.job_sk = j.job_sk
GROUP BY j.job_role
ORDER BY employee_count DESC;


-- 3. Attrition analysis by department
SELECT
    d.department_name,
    COUNT(*) AS total_employees,
    COUNT(*) FILTER (WHERE f.attrition = TRUE) AS attrition_count,
    ROUND(
        100.0 * COUNT(*) FILTER (WHERE f.attrition = TRUE)
        / NULLIF(COUNT(*), 0),
        2
    ) AS attrition_rate_percentage
FROM gold.fact_employee_snapshot f
JOIN gold.dim_department d
    ON f.department_sk = d.department_sk
GROUP BY d.department_name
ORDER BY attrition_rate_percentage DESC;


-- 4. Compensation bands
SELECT
    CASE
        WHEN monthly_income < 3000 THEN 'Below 3000'
        WHEN monthly_income < 6000 THEN '3000 - 5999'
        WHEN monthly_income < 10000 THEN '6000 - 9999'
        ELSE '10000 and above'
    END AS compensation_band,
    COUNT(*) AS employee_count,
    ROUND(AVG(monthly_income), 2) AS average_monthly_income
FROM gold.fact_employee_snapshot
GROUP BY 1
ORDER BY MIN(monthly_income);


-- 5. Average monthly income by department
SELECT
    d.department_name,
    COUNT(*) AS employee_count,
    ROUND(AVG(f.monthly_income), 2) AS average_monthly_income,
    MIN(f.monthly_income) AS minimum_monthly_income,
    MAX(f.monthly_income) AS maximum_monthly_income
FROM gold.fact_employee_snapshot f
JOIN gold.dim_department d
    ON f.department_sk = d.department_sk
GROUP BY d.department_name
ORDER BY average_monthly_income DESC;


-- 6. Employee experience distribution
SELECT
    CASE
        WHEN years_at_company = 0 THEN 'Less than 1 year'
        WHEN years_at_company BETWEEN 1 AND 5 THEN '1 - 5 years'
        WHEN years_at_company BETWEEN 6 AND 10 THEN '6 - 10 years'
        ELSE 'Above 10 years'
    END AS experience_band,
    COUNT(*) AS employee_count
FROM gold.fact_employee_snapshot
GROUP BY 1
ORDER BY MIN(years_at_company);


-- 7. Overtime and attrition analysis
SELECT
    e.overtime,
    COUNT(*) AS total_employees,
    COUNT(*) FILTER (WHERE f.attrition = TRUE) AS attrition_count,
    ROUND(
        100.0 * COUNT(*) FILTER (WHERE f.attrition = TRUE)
        / NULLIF(COUNT(*), 0),
        2
    ) AS attrition_rate_percentage
FROM gold.fact_employee_snapshot f
JOIN gold.dim_employee e
    ON f.employee_sk = e.employee_sk
GROUP BY e.overtime
ORDER BY e.overtime;
