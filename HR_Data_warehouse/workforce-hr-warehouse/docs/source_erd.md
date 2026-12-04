
# Part 1 – Step 3: Source Entity Relationship Diagram (ERD)

## 1. Introduction

The IBM HR Employee Attrition dataset is our primary source dataset. It contains employee demographic, employment, compensation, education, satisfaction and work-experience information.

The source dataset is provided as a single CSV file rather than a relational database.

## 2. Source Dataset Details

| Property | Details |
|---|---|
| Dataset Name | IBM HR Employee Attrition |
| Source File | WA_Fn-UseC_-HR-Employee-Attrition.csv.csv |
| Total Records | 1,470 |
| Total Columns | 35 |
| Entity | IBM_HR_SOURCE |
| Natural Key | EmployeeNumber |
| Duplicate Records | 0 |
| Missing Values | 0 |

## 3. Source Entity

### IBM_HR_SOURCE

The source contains one entity named `IBM_HR_SOURCE`.

Each record represents one employee.

**Primary Key Candidate:** `EmployeeNumber`

### Attributes

| Column Name | Data Type | Description |
|---|---|---|
| EmployeeNumber | INTEGER | Unique employee identifier |
| Age | INTEGER | Employee age |
| Attrition | VARCHAR | Employee attrition status |
| BusinessTravel | VARCHAR | Business travel frequency |
| DailyRate | INTEGER | Daily rate |
| Department | VARCHAR | Employee department |
| DistanceFromHome | INTEGER | Distance from home |
| Education | INTEGER | Education level |
| EducationField | VARCHAR | Education field |
| EmployeeCount | INTEGER | Employee count indicator |
| EnvironmentSatisfaction | INTEGER | Environment satisfaction level |
| Gender | VARCHAR | Employee gender |
| HourlyRate | INTEGER | Hourly rate |
| JobInvolvement | INTEGER | Job involvement level |
| JobLevel | INTEGER | Job level |
| JobRole | VARCHAR | Employee job role |
| JobSatisfaction | INTEGER | Job satisfaction level |
| MaritalStatus | VARCHAR | Marital status |
| MonthlyIncome | INTEGER | Monthly income |
| MonthlyRate | INTEGER | Monthly rate |
| NumCompaniesWorked | INTEGER | Number of companies worked |
| Over18 | VARCHAR | Over-18 indicator |
| OverTime | VARCHAR | Overtime status |
| PercentSalaryHike | INTEGER | Salary hike percentage |
| PerformanceRating | INTEGER | Performance rating |
| RelationshipSatisfaction | INTEGER | Relationship satisfaction |
| StandardHours | INTEGER | Standard working hours |
| StockOptionLevel | INTEGER | Stock option level |
| TotalWorkingYears | INTEGER | Total working experience |
| TrainingTimesLastYear | INTEGER | Training sessions last year |
| WorkLifeBalance | INTEGER | Work-life balance level |
| YearsAtCompany | INTEGER | Years at current company |
| YearsInCurrentRole | INTEGER | Years in current role |
| YearsSinceLastPromotion | INTEGER | Years since last promotion |
| YearsWithCurrManager | INTEGER | Years with current manager |

## 4. Source ERD Diagram

The following diagram represents the actual source structure.

```mermaid
erDiagram
    IBM_HR_SOURCE {
        int EmployeeNumber PK
        int Age
        string Attrition
        string BusinessTravel
        int DailyRate
        string Department
        int DistanceFromHome
        int Education
        string EducationField
        int EmployeeCount
        int EnvironmentSatisfaction
        string Gender
        int HourlyRate
        int JobInvolvement
        int JobLevel
        string JobRole
        int JobSatisfaction
        string MaritalStatus
        int MonthlyIncome
        int MonthlyRate
        int NumCompaniesWorked
        string Over18
        string OverTime
        int PercentSalaryHike
        int PerformanceRating
        int RelationshipSatisfaction
        int StandardHours
        int StockOptionLevel
        int TotalWorkingYears
        int TrainingTimesLastYear
        int WorkLifeBalance
        int YearsAtCompany
        int YearsInCurrentRole
        int YearsSinceLastPromotion
        int YearsWithCurrManager
    }
```

## 5. Source Relationships

The source dataset contains only one entity. Therefore, there are no relationships or foreign keys between multiple source tables.

Department, JobRole and EducationField are attributes in the original CSV. They are not separate relational tables.

These attributes will be organized into separate dimension tables during the target dimensional warehouse design.

## 6. Source Data Limitations

The source dataset does not provide:

- Actual employee joining dates.
- Actual employee exit dates.
- Daily attendance information.
- Historical salary changes.
- Historical department transfers.

Synthetic records will be used where historical or attendance data is required for project demonstrations. They will be clearly identified as synthetic data.

## 7. Conclusion

The IBM HR dataset consists of a single denormalized source entity containing 35 attributes and 1,470 employee records. EmployeeNumber is the natural key candidate because it uniquely identifies every employee. This source structure will be transformed into a dimensional star schema with fact and dimension tables in the subsequent design stages.
