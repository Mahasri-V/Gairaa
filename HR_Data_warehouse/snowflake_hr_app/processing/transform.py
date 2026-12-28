"""Schema-aware normalization and validation for the Snowflake Silver layer."""

from difflib import SequenceMatcher
import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation


EMPLOYEE_ID_FIELDS = ("employee_number", "employee_id", "employee_no")
SALARY_FIELDS = (
    "salary", "monthly_salary", "monthly_income", "annual_salary", "base_salary",
    "salary_amount", "ctc", "annual_ctc", "monthly_ctc", "basic_pay", "gross_pay",
    "net_pay", "base_pay", "total_compensation", "compensation", "pay", "package",
    "remuneration", "take_home", "take_home_pay",
)
DEPARTMENT_FIELDS = ("department", "department_name")
DATE_FIELD_SUFFIXES = ("_date", "_at", "_on")
PLACEHOLDER_CATEGORIES = {"", "-", "?", "n/a", "na", "none", "null", "unknown", "unspecified"}
_NON_CATEGORY_SUFFIXES = ("_id", "_identifier", "_key", "_number", "_no", "_code", "_zip", "_phone")
_NON_CATEGORY_TOKENS = (
    "first_name", "last_name", "full_name", "employee_name", "person_name", "customer_name",
    "email", "phone", "mobile", "address", "description", "comment", "notes", "message",
    "free_text", "url", "website", "birth_date", "hire_date", "timestamp",
)

# Display-case acronyms preserved in uppercase during categorical standardization.
_UPPERCASE_ACRONYMS = {
    "it", "hr", "r&d", "ceo", "cto", "cfo", "coo", "cio", "chro", "vp", "svp", "evp",
    "qa", "qc", "ui", "ux", "ai", "ml", "bi", "dba", "erp", "crm", "sap", "sql",
    "wfh", "sla", "kpi", "us", "uk", "uae", "eu", "apac", "emea", "amer", "l&d", "bpo",
    "pm", "ba", "pr", "csr", "hse", "ehs",
}
_MINOR_WORDS = {"and", "of", "in", "for", "to", "by", "at", "on", "the"}

# Curated, auditable HR spelling and standardization dictionaries.
_DEPARTMENT_ALIASES = {
    "hr": "Human Resources",
    "hr department": "Human Resources",
    "human resource": "Human Resources",
    "human resouces": "Human Resources",
    "human resourse": "Human Resources",
    "human resourses": "Human Resources",
    "humna resources": "Human Resources",
    "humn resources": "Human Resources",
    "human recources": "Human Resources",
    "human resources": "Human Resources",
    "human resources department": "Human Resources",
    "finanace": "Finance",
    "finace": "Finance",
    "fianance": "Finance",
    "finanse": "Finance",
    "finanec": "Finance",
    "finncae": "Finance",
    "finance": "Finance",
    "finance department": "Finance",
    "it": "IT",
    "i.t.": "IT",
    "i.t": "IT",
    "it dept": "IT Department",
    "it department": "IT Department",
    "information tech": "Information Technology",
    "information tecnology": "Information Technology",
    "infomation technology": "Information Technology",
    "information technology": "Information Technology",
    "enginnering": "Engineering",
    "enginering": "Engineering",
    "enineering": "Engineering",
    "engneering": "Engineering",
    "engineering": "Engineering",
    "engineering department": "Engineering",
    "marketting": "Marketing",
    "markting": "Marketing",
    "markeing": "Marketing",
    "maketing": "Marketing",
    "marketing": "Marketing",
    "opertaions": "Operations",
    "operatons": "Operations",
    "opertions": "Operations",
    "oparations": "Operations",
    "operations": "Operations",
    "salse": "Sales",
    "salles": "Sales",
    "saels": "Sales",
    "sales": "Sales",
    "reserach": "Research",
    "resarch": "Research",
    "reasearch": "Research",
    "research": "Research",
    "r & d": "R&D",
    "r&d": "R&D",
    "research & development": "Research & Development",
    "research and development": "Research & Development",
    "research and devlopment": "Research & Development",
    "administraton": "Administration",
    "adminsitration": "Administration",
    "adminstration": "Administration",
    "administration": "Administration",
    "procurment": "Procurement",
    "procuremnt": "Procurement",
    "procurement": "Procurement",
    "logisitics": "Logistics",
    "logstics": "Logistics",
    "logistics": "Logistics",
    "custmer support": "Customer Support",
    "customer suport": "Customer Support",
    "customer suppot": "Customer Support",
    "customer support": "Customer Support",
    "customer service": "Customer Service",
    "custmer service": "Customer Service",
    "legl": "Legal",
    "leagl": "Legal",
    "legal": "Legal",
    "acounting": "Accounting",
    "accouting": "Accounting",
    "accountng": "Accounting",
    "accounting": "Accounting",
    "qaulity assurance": "Quality Assurance",
    "quality asurance": "Quality Assurance",
    "quality assurance": "Quality Assurance",
    "suply chain": "Supply Chain",
    "supply chian": "Supply Chain",
    "supply chain": "Supply Chain",
    "buisness development": "Business Development",
    "business devlopment": "Business Development",
    "business development": "Business Development",
    "product managment": "Product Management",
    "product management": "Product Management",
    "data scince": "Data Science",
    "data science": "Data Science",
    "anayltics": "Analytics",
    "analitics": "Analytics",
    "analytics": "Analytics",
    "secuirty": "Security",
    "security": "Security",
    "facilitis": "Facilities",
    "facilities": "Facilities",
}

_LOCATION_ALIASES = {
    "chenai": "Chennai",
    "channai": "Chennai",
    "cheenai": "Chennai",
    "chennai": "Chennai",
    "banglore": "Bengaluru",
    "bangalor": "Bengaluru",
    "bengalru": "Bengaluru",
    "bengalore": "Bengaluru",
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "hydrabad": "Hyderabad",
    "hyderbad": "Hyderabad",
    "hyderabd": "Hyderabad",
    "hyderabad": "Hyderabad",
    "mumabi": "Mumbai",
    "mubai": "Mumbai",
    "mumbia": "Mumbai",
    "mumbai": "Mumbai",
    "dehli": "Delhi",
    "delhi": "Delhi",
    "new dehli": "New Delhi",
    "new delhi": "New Delhi",
    "puna": "Pune",
    "pune": "Pune",
    "kolkatta": "Kolkata",
    "kolkata": "Kolkata",
    "noida": "Noida",
    "gurgaon": "Gurugram",
    "gurugram": "Gurugram",
    "coimbtore": "Coimbatore",
    "coimbatore": "Coimbatore",
    "ahmedbad": "Ahmedabad",
    "ahmedabad": "Ahmedabad",
    "kochi": "Kochi",
    "jaipur": "Jaipur",
    "chandigarh": "Chandigarh",
    "new yrk": "New York",
    "new york": "New York",
    "san fransisco": "San Francisco",
    "san francisco": "San Francisco",
    "londn": "London",
    "london": "London",
    "singapor": "Singapore",
    "singapore": "Singapore",
    "dubia": "Dubai",
    "dubai": "Dubai",
    "tornto": "Toronto",
    "toronto": "Toronto",
    "sydny": "Sydney",
    "sydney": "Sydney",
    "remot": "Remote",
    "remote": "Remote",
    "hybrd": "Hybrid",
    "hybrid": "Hybrid",
}

_EMPLOYMENT_STATUS_ALIASES = {
    "actve": "Active",
    "activ": "Active",
    "active": "Active",
    "inactve": "Inactive",
    "inactiv": "Inactive",
    "inactive": "Inactive",
    "terminatd": "Terminated",
    "terminted": "Terminated",
    "terminated": "Terminated",
    "resignd": "Resigned",
    "resined": "Resigned",
    "resigned": "Resigned",
    "on leav": "On Leave",
    "on leave": "On Leave",
    "probaton": "Probation",
    "probation": "Probation",
    "retird": "Retired",
    "retired": "Retired",
    "suspendd": "Suspended",
    "suspended": "Suspended",
}

_EMPLOYMENT_TYPE_ALIASES = {
    "fulltime": "Full-Time",
    "full time": "Full-Time",
    "ful time": "Full-Time",
    "full-time": "Full-Time",
    "parttime": "Part-Time",
    "part time": "Part-Time",
    "prt time": "Part-Time",
    "part-time": "Part-Time",
    "contrct": "Contract",
    "contractr": "Contract",
    "contract": "Contract",
    "contractor": "Contractor",
    "intership": "Internship",
    "internshio": "Internship",
    "internship": "Internship",
    "intern": "Intern",
    "freelnce": "Freelance",
    "freelance": "Freelance",
    "permanant": "Permanent",
    "permanent": "Permanent",
    "temporay": "Temporary",
    "temporary": "Temporary",
}

_GENDER_ALIASES = {
    "mal": "Male",
    "mael": "Male",
    "male": "Male",
    "femal": "Female",
    "femle": "Female",
    "femail": "Female",
    "female": "Female",
    "nonbinary": "Non-Binary",
    "non binary": "Non-Binary",
    "non-binary": "Non-Binary",
    "othr": "Other",
    "other": "Other",
    "others": "Other",
}

_ATTENDANCE_STATUS_ALIASES = {
    "presnt": "Present",
    "persent": "Present",
    "present": "Present",
    "absnt": "Absent",
    "abcent": "Absent",
    "absent": "Absent",
    "wfh": "Work From Home",
    "work from hom": "Work From Home",
    "work from home": "Work From Home",
    "halfday": "Half Day",
    "half day": "Half Day",
    "half-day": "Half Day",
    "leav": "On Leave",
    "on leave": "On Leave",
    "holidy": "Holiday",
    "holiday": "Holiday",
    "late": "Late",
}

_JOB_ROLE_TOKEN_TYPOS = {
    "manger": "manager",
    "managr": "manager",
    "develper": "developer",
    "devloper": "developer",
    "developr": "developer",
    "enginer": "engineer",
    "enginner": "engineer",
    "enginear": "engineer",
    "anaylst": "analyst",
    "analst": "analyst",
    "analist": "analyst",
    "assocaite": "associate",
    "associat": "associate",
    "execuive": "executive",
    "exectuive": "executive",
    "directer": "director",
    "direcor": "director",
    "cordinater": "coordinator",
    "coordinater": "coordinator",
    "specialst": "specialist",
    "specalist": "specialist",
    "architec": "architect",
    "consultnt": "consultant",
    "administrater": "administrator",
    "supervisr": "supervisor",
    "technican": "technician",
    "recuiter": "recruiter",
    "recruter": "recruiter",
    "acountant": "accountant",
    "softwre": "software",
    "softwar": "software",
    "projct": "project",
    "senoir": "senior",
    "juniour": "junior",
    "resouce": "resource",
    "resouces": "resources",
    "finanace": "finance",
    "marketting": "marketing",
    "opertaions": "operations",
}

_JOB_ROLE_ALIASES = {
    "software enginer": "Software Engineer",
    "software develper": "Software Developer",
    "senior software enginer": "Senior Software Engineer",
    "hr manger": "HR Manager",
    "data anaylst": "Data Analyst",
    "data scinetist": "Data Scientist",
    "business anaylst": "Business Analyst",
    "sales execuive": "Sales Executive",
    "project manger": "Project Manager",
    "product manger": "Product Manager",
    "operations manger": "Operations Manager",
    "marketing manger": "Marketing Manager",
    "finance manger": "Finance Manager",
    "qa enginer": "QA Engineer",
    "senior manger": "Senior Manager",
}

# Only reviewed equivalences belong here. Unknown labels are retained; a
# high-confidence typo against curated canonical values is corrected & audited,
# while a lower-confidence match is flagged for review without rewriting.
CATEGORY_STANDARDIZATION = {
    "employment_status": _EMPLOYMENT_STATUS_ALIASES,
    "employee_status": _EMPLOYMENT_STATUS_ALIASES,
    "worker_status": _EMPLOYMENT_STATUS_ALIASES,
    "employment_type": _EMPLOYMENT_TYPE_ALIASES,
    "department": _DEPARTMENT_ALIASES,
    "department_name": _DEPARTMENT_ALIASES,
    "location": _LOCATION_ALIASES,
    "city": _LOCATION_ALIASES,
    "office_location": _LOCATION_ALIASES,
    "work_location": _LOCATION_ALIASES,
    "office": _LOCATION_ALIASES,
    "site": _LOCATION_ALIASES,
    "gender": _GENDER_ALIASES,
    "sex": _GENDER_ALIASES,
    "attendance_status": _ATTENDANCE_STATUS_ALIASES,
    "job_role": _JOB_ROLE_ALIASES,
    "job_title": _JOB_ROLE_ALIASES,
    "designation": _JOB_ROLE_ALIASES,
}
_JOB_ROLE_COLUMNS = {"job_role", "job_title", "designation", "role"}
_FUZZY_AUTO_THRESHOLD = 0.88
_FUZZY_REVIEW_THRESHOLD = 0.78

_CURRENCY_COLUMN_TOKENS = (
    "salary", "income", "pay", "compensation", "revenue", "sales", "amount",
    "cost", "price", "wage", "ctc", "package", "remuneration", "stipend",
    "allowance", "bonus", "earning",
)
_CURRENCY_SYMBOLS = "$₹€£¥"
_CURRENCY_CODE_RE = re.compile(
    r"^(?:(?:INR|USD|EUR|GBP|JPY|AUD|CAD|SGD|AED|CHF|RS\.?)\s+)|(?:\s+(?:INR|USD|EUR|GBP|JPY|AUD|CAD|SGD|AED|CHF|RS\.?))$",
    re.IGNORECASE,
)
# Columns whose characters must not be stripped by default cleaning rules.
_PROTECTED_CLEANING_TOKENS = (
    "email", "phone", "mobile", "url", "website", "password", "token", "hash",
)
# Repeated and single junk punctuation in non-protected categorical text fields.
_REPEATED_JUNK_EDGE_CHARS = r"[?!@#$%^*~`|\\;:,<>]"
_SINGLE_SPECIAL_TRAILING_CHARS = r"[?!@#$%^*~`|\\;]"
_SINGLE_SPECIAL_LEADING_CHARS = r"[?!@#$%^*~`|\\;]"
_EMBEDDED_JUNK_CHARS_RE = re.compile(r"[?!@#$%^*~`|\\;<>]+")

_DATE_PATTERNS = (
    "%Y-%m-%d",
    "%m/%d/%Y",
    "%d/%m/%Y",
    "%Y/%m/%d",
    "%d-%m-%Y",
    "%m-%d-%Y",
    "%d %b %Y",
    "%d %B %Y",
    "%b %d, %Y",
    "%B %d, %Y",
    "%d-%b-%Y",
    "%d-%B-%Y",
)


@dataclass(frozen=True)
class CleaningRuleConfig:
    """Configurable, non-destructive Silver string-cleaning rules."""

    strip_leading_special: bool = False
    strip_trailing_special: bool = False
    auto_strip_repeated_junk: bool = True
    auto_strip_category_special: bool = True
    collapse_whitespace: bool = True
    remove_nonprinting: bool = True
    strip_currency_codes: bool = True
    preserve_punctuation_only: bool = True
    display_case: str = "title"
    trailing_chars_pattern: str = _SINGLE_SPECIAL_TRAILING_CHARS
    leading_chars_pattern: str = _SINGLE_SPECIAL_LEADING_CHARS
    protected_columns: tuple[str, ...] = ()
    column_rules: dict[str, dict] = field(default_factory=dict)

    def for_column(self, column_name: str | None) -> dict:
        col = normalize_column(column_name or "") if column_name else ""
        override = self.column_rules.get(col) or self.column_rules.get(column_name or "") or {}
        is_protected = (
            col in self.protected_columns
            or col.endswith(("_id", "_identifier", "_code", "_no", "_number", "_uuid", "_guid"))
            or any(token in col for token in _PROTECTED_CLEANING_TOKENS)
        )
        return {
            "strip_leading_special": bool(override.get("strip_leading_special", self.strip_leading_special)),
            "strip_trailing_special": bool(override.get("strip_trailing_special", self.strip_trailing_special)),
            "auto_strip_repeated_junk": bool(override.get("auto_strip_repeated_junk", self.auto_strip_repeated_junk)),
            "auto_strip_category_special": bool(override.get("auto_strip_category_special", self.auto_strip_category_special)),
            "collapse_whitespace": bool(override.get("collapse_whitespace", self.collapse_whitespace)),
            "remove_nonprinting": bool(override.get("remove_nonprinting", self.remove_nonprinting)),
            "preserve_punctuation_only": bool(override.get("preserve_punctuation_only", self.preserve_punctuation_only)),
            "trailing_chars_pattern": override.get("trailing_chars_pattern", self.trailing_chars_pattern),
            "leading_chars_pattern": override.get("leading_chars_pattern", self.leading_chars_pattern),
            "explicit_override": bool(override),
            "is_protected": is_protected and not bool(override),
            "replace_pattern": override.get("replace_pattern"),
            "replace_with": override.get("replace_with", ""),
        }

    @classmethod
    def from_dict(cls, raw: dict | None) -> "CleaningRuleConfig":
        if not raw:
            return cls()
        col_rules = raw.get("column_rules") or {}
        if not isinstance(col_rules, dict):
            raise ValueError("column_rules must be a mapping of column names to rule dictionaries.")
        display_case = str(raw.get("display_case", "title")).strip().lower()
        if display_case not in {"title", "lower"}:
            display_case = "title"
        return cls(
            strip_leading_special=bool(raw.get("strip_leading_special", False)),
            strip_trailing_special=bool(raw.get("strip_trailing_special", False)),
            auto_strip_repeated_junk=bool(raw.get("auto_strip_repeated_junk", True)),
            auto_strip_category_special=bool(raw.get("auto_strip_category_special", True)),
            collapse_whitespace=bool(raw.get("collapse_whitespace", True)),
            remove_nonprinting=bool(raw.get("remove_nonprinting", True)),
            strip_currency_codes=bool(raw.get("strip_currency_codes", True)),
            preserve_punctuation_only=bool(raw.get("preserve_punctuation_only", True)),
            display_case=display_case,
            trailing_chars_pattern=str(raw.get("trailing_chars_pattern") or _SINGLE_SPECIAL_TRAILING_CHARS),
            leading_chars_pattern=str(raw.get("leading_chars_pattern") or _SINGLE_SPECIAL_LEADING_CHARS),
            protected_columns=tuple(normalize_column(c) for c in (raw.get("protected_columns") or ())),
            column_rules={normalize_column(k): dict(v) for k, v in col_rules.items() if isinstance(v, dict)},
        )


DEFAULT_CLEANING_CONFIG = CleaningRuleConfig()


def _numeric_token(value, column_name=None):
    """Parse formatted measure strings without changing the raw Bronze value."""
    token = str(value).strip().replace(",", "").replace("−", "-")
    name = normalize_column(column_name or "")
    if any(term in name for term in _CURRENCY_COLUMN_TOKENS):
        token = token.translate(str.maketrans("", "", _CURRENCY_SYMBOLS)).strip()
        if _CURRENCY_CODE_RE.search(token):
            token = _CURRENCY_CODE_RE.sub("", token).strip()
        if token.startswith("(") and token.endswith(")"):
            token = "-" + token[1:-1]
    if any(term in name for term in ("percent", "percentage", "rate")) and token.endswith("%"):
        token = token[:-1].strip()
    return token


def normalize_column(value):
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(value).strip())
    value = re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_").lower()
    return value or "unnamed_column"


def normalize_value(value, column_name=None):
    if value is None:
        return None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, bool):
        return value
    if isinstance(value, Decimal) and not value.is_finite():
        return None
    if isinstance(value, float):
        import math
        if not math.isfinite(value):
            return None
    if isinstance(value, (int, float, Decimal)):
        return value
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        if column_name and column_name.endswith(("_id", "_number", "_no", "_code")):
            return value
        lowered = value.lower()
        if lowered in {"true", "false"}:
            return lowered == "true"
        try:
            number = Decimal(_numeric_token(value, column_name))
            if number.is_finite():
                return int(number) if number == number.to_integral_value() else float(number)
        except InvalidOperation:
            pass
        return value
    return str(value).strip()


def infer_schema(records):
    """Infer stable field types from a bounded sample without guessing ID fields are numeric."""
    values_by_column = {}
    for row in records:
        if not isinstance(row, dict):
            continue
        for key, value in row.items():
            column = normalize_column(key)
            values_by_column.setdefault(column, []).append(value)
    return infer_schema_from_samples(values_by_column)


def infer_schema_from_samples(values_by_column):
    """Infer stable field types from per-column samples collected across an entire file."""
    schema = {}
    bool_fields = {"attrition", "overtime", "over_time", "is_active", "active", "weekend_flag"}
    id_fields = {"id", "identifier", "key", "ref", "uuid", "guid", "employee_number", "employee_id", "employee_no", "department_id", "job_id"}
    for column, values in values_by_column.items():
        if column in id_fields or column.endswith(("_id", "_number", "_no", "_code", "_zip", "_phone")):
            schema[column] = "STRING"
            continue
        observed = [value for value in values if not _is_empty(value)]
        if not observed:
            schema[column] = "UNKNOWN"
            continue
        tokens = [str(value).strip().lower() for value in observed]
        if all(token in {"true", "false"} for token in tokens) or (
            column in bool_fields and all(token in {"yes", "no", "y", "n", "1", "0", "true", "false"} for token in tokens)
        ):
            schema[column] = "BOOLEAN"
            continue
        if all(isinstance(value, bool) for value in observed):
            schema[column] = "BOOLEAN"
            continue
        # A malformed monetary value must not turn the entire measure into
        # text. Keep it numeric when most observations parse, so individual
        # invalid rows can be rejected during validation.
        if any(term in column for term in _CURRENCY_COLUMN_TOKENS):
            parsed = []
            for value in observed:
                try:
                    number = Decimal(_numeric_token(value, column))
                    if number.is_finite():
                        parsed.append(number)
                except InvalidOperation:
                    pass
            if len(parsed) * 2 > len(observed):
                schema[column] = "INTEGER" if all(n == n.to_integral_value() for n in parsed) else "NUMBER"
                continue
        try:
            numbers = [Decimal(_numeric_token(value, column)) for value in observed]
            if all(number.is_finite() for number in numbers):
                schema[column] = "INTEGER" if all(number == number.to_integral_value() for number in numbers) else "NUMBER"
                continue
        except InvalidOperation:
            pass
        if all(_date_matches(value) for value in observed):
            schema[column] = "DATE"
        else:
            schema[column] = "STRING"
    return schema


def _is_empty(value):
    if value is None or (isinstance(value, str) and not value.strip()):
        return True
    if isinstance(value, float):
        import math
        return not math.isfinite(value)
    if isinstance(value, Decimal):
        return not value.is_finite()
    return False


def _is_categorical_text_column(column_name):
    """Return whether a string field is safe to canonicalize as a category.

    Preserve identifiers, personal names/contact fields, date-like fields and
    obvious free-text columns. Other inferred string fields are categorical so
    equivalent labels have one canonical Silver representation.
    """
    column = normalize_column(column_name)
    if column in {"id", "identifier", "key", "ref", "uuid", "guid"}:
        return False
    if column.endswith(_NON_CATEGORY_SUFFIXES):
        return False
    if any(token in column for token in _NON_CATEGORY_TOKENS):
        return False
    if column in {"name", "employee", "person", "customer", "student"}:
        return False
    if (column in {"date", "time", "dob"} or column.endswith(("_date", "_time", "_at", "_on"))
            or "timestamp" in column):
        return False
    return True


def _title_case_category(value: str) -> str:
    """Format categorical labels in clean display Title Case while preserving acronyms."""
    def _format_segment(segment: str, is_first_word: bool) -> str:
        lower = segment.lower()
        if lower in _UPPERCASE_ACRONYMS:
            return lower.upper()
        if not is_first_word and lower in _MINOR_WORDS:
            return lower
        if "-" in segment:
            parts = segment.split("-")
            return "-".join(
                part.upper() if part.lower() in _UPPERCASE_ACRONYMS else part.capitalize()
                for part in parts
            )
        return segment[:1].upper() + segment[1:].lower() if segment else segment

    words = value.split(" ")
    formatted = []
    word_index = 0
    for word in words:
        if word in {"/", "&", "-", "–", "—"}:
            formatted.append(word)
            continue
        formatted.append(_format_segment(word, word_index == 0))
        word_index += 1
    return " ".join(formatted)


def _date_matches(value):
    if isinstance(value, (date, datetime)):
        return True
    token = str(value).strip()
    if not token:
        return False
    # Support ISO timestamps like 2025-01-15T10:30:00Z or 2025-01-15 10:30:00
    if re.match(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", token):
        try:
            datetime.fromisoformat(token.replace("Z", "+00:00"))
            return True
        except ValueError:
            return False
    for pattern in _DATE_PATTERNS:
        try:
            datetime.strptime(token, pattern)
            return True
        except ValueError:
            continue
    return False


def normalized_record(row, schema=None, cleaning_config=None):
    return normalized_record_with_audit(row, schema, cleaning_config=cleaning_config)[0]


def _clean_string(value, column_name=None, cleaning_config=None):
    """Trim/collapse whitespace, remove nonprinting controls, and clean unwanted
    special characters from appropriate columns without damaging meaningful
    punctuation, emails, phone numbers, IDs, or personal names.
    """
    source = str(value)
    cfg = (cleaning_config or DEFAULT_CLEANING_CONFIG).for_column(column_name)
    is_category = bool(column_name) and _is_categorical_text_column(column_name)
    rules = []
    working = source
    if cfg["remove_nonprinting"]:
        # Convert whitespace controls before removing the remaining invisible
        # formatting/control code points so word boundaries are not concatenated.
        expanded = "".join(" " if char.isspace() else char for char in working)
        visible = "".join(
            char for char in expanded
            if unicodedata.category(char) not in {"Cc", "Cf", "Cs"}
        )
        if any(unicodedata.category(char) in {"Cc", "Cf", "Cs"} for char in working):
            rules.append("removed_nonprinting_characters")
        working = visible
    if cfg["collapse_whitespace"]:
        collapsed = re.sub(r"\s+", " ", working).strip()
        if collapsed != working:
            rules.append("trimmed_and_collapsed_whitespace" if "  " in working or "\t" in source or "\n" in source else "trimmed_whitespace")
        working = collapsed
    else:
        trimmed = working.strip()
        if trimmed != working:
            rules.append("trimmed_whitespace")
        working = trimmed

    # Optional explicit regex replacement (only when caller supplies a column override).
    if cfg["replace_pattern"]:
        replaced = re.sub(cfg["replace_pattern"], str(cfg["replace_with"]), working).strip()
        if replaced != working:
            rules.append("applied_custom_replace")
            working = replaced

    # Preserve punctuation-only invalid values (e.g. "???") so validation still
    # rejects them as invalid categories rather than silently turning them into NULL.
    has_alnum = any(char.isalnum() for char in working)
    if working and not cfg["is_protected"] and (has_alnum or not cfg["preserve_punctuation_only"]):
        if cfg["strip_trailing_special"]:
            candidate = re.sub(rf"{cfg['trailing_chars_pattern']}+$", "", working).rstrip()
            if candidate != working and (any(char.isalnum() for char in candidate) or not cfg["preserve_punctuation_only"]):
                rules.append("stripped_trailing_special_characters")
                working = candidate
        elif cfg["auto_strip_repeated_junk"]:
            candidate = re.sub(rf"{_REPEATED_JUNK_EDGE_CHARS}{{2,}}$", "", working).rstrip()
            if candidate != working and any(char.isalnum() for char in candidate):
                rules.append("stripped_trailing_special_characters")
                working = candidate

        if cfg["strip_leading_special"]:
            candidate = re.sub(rf"^{cfg['leading_chars_pattern']}+", "", working).lstrip()
            if candidate != working and (any(char.isalnum() for char in candidate) or not cfg["preserve_punctuation_only"]):
                rules.append("stripped_leading_special_characters")
                working = candidate
        elif cfg["auto_strip_repeated_junk"]:
            candidate = re.sub(rf"^{_REPEATED_JUNK_EDGE_CHARS}{{2,}}", "", working).lstrip()
            if candidate != working and any(char.isalnum() for char in candidate):
                rules.append("stripped_leading_special_characters")
                working = candidate

        # For appropriate categorical HR fields (never IDs, emails, phones, URLs,
        # names, or free-text), strip stray embedded/edge junk symbols like
        # "Finan@ce" -> "Finance" or "HR!" -> "HR" while keeping &, /, -, ', ().
        if cfg["auto_strip_category_special"] and is_category:
            candidate = _EMBEDDED_JUNK_CHARS_RE.sub("", working)
            candidate = re.sub(r"\s+", " ", candidate).strip()
            if candidate != working and any(char.isalnum() for char in candidate):
                rules.append("stripped_special_characters")
                working = candidate

    return working, rules


def _standardize_category(column, value, display_case="title"):
    """Apply curated dictionaries, safe high-confidence fuzzy matching, and
    consistent display casing. Low-confidence typos are flagged for REVIEW
    without rewriting.
    """
    if not isinstance(value, str):
        return value, [], None
    is_category = _is_categorical_text_column(column)
    if not is_category:
        return value, [], None

    mapping = CATEGORY_STANDARDIZATION.get(column, {})
    folded = value.casefold()
    rules: list[str] = []

    def _format(text: str) -> str:
        return text.lower() if display_case == "lower" else _title_case_category(text)

    if folded in mapping:
        canonical_target = mapping[folded]
        if display_case == "lower" and canonical_target not in _UPPERCASE_ACRONYMS and canonical_target.lower() not in _UPPERCASE_ACRONYMS:
            target = canonical_target.lower()
        else:
            target = canonical_target
        if folded != canonical_target.casefold():
            rules.append(f"spelling_corrected:{value}->{target}")
        elif value != target:
            rules.append("case_standardized")
        return target, rules, None

    # Token-level typo correction for job role / title / designation fields.
    if column in _JOB_ROLE_COLUMNS:
        corrected_tokens = []
        changed_tokens = False
        for token in value.split(" "):
            stripped_lower = token.casefold()
            if stripped_lower in _JOB_ROLE_TOKEN_TYPOS:
                corrected_tokens.append(_JOB_ROLE_TOKEN_TYPOS[stripped_lower])
                changed_tokens = True
            else:
                corrected_tokens.append(token)
        if changed_tokens:
            candidate = " ".join(corrected_tokens)
            formatted = _format(candidate)
            return formatted, [f"spelling_corrected:{value}->{formatted}"], None

    # Canonical display value for non-dictionary or unmatched categories.
    formatted = _format(value)
    if value != formatted:
        rules.append("case_standardized")

    if mapping and any(char.isalpha() for char in folded):
        canonical_values = sorted(set(mapping.values()))
        scored = sorted(
            ((SequenceMatcher(None, folded, item.casefold()).ratio(), item) for item in canonical_values),
            key=lambda pair: pair[0],
            reverse=True,
        )
        if scored:
            best_score, best_target = scored[0]
            second_score = scored[1][0] if len(scored) > 1 else 0.0
            if (
                len(folded) >= 5
                and best_score >= _FUZZY_AUTO_THRESHOLD
                and (best_score - second_score) >= 0.04
            ):
                target = best_target.lower() if (display_case == "lower" and best_target.lower() not in _UPPERCASE_ACRONYMS) else best_target
                return target, [f"spelling_corrected:{value}->{target}"], None
            if _FUZZY_REVIEW_THRESHOLD <= best_score < _FUZZY_AUTO_THRESHOLD:
                return formatted, rules, f"possible_category_typo:{value}; review against {best_target}"

    return formatted, rules, None


def normalized_record_with_audit(row, schema=None, cleaning_config=None):
    """Normalize a record and return per-field audit evidence.

    The original input mapping is never mutated. Audit rows are emitted only
    for changed values or a conservative review signal.
    """
    active_config = cleaning_config or DEFAULT_CLEANING_CONFIG
    output = {}
    audit = []
    for key, value in row.items():
        column = normalize_column(key)
        if column in output:
            raise ValueError(f"Column names collide after normalization: {key!r} -> {column!r}")
        data_type = (schema or {}).get(column)
        cleaned_source = value
        rules = []
        review_reason = None
        if isinstance(value, str):
            cleaned_source, rules = _clean_string(value, column_name=column, cleaning_config=active_config)
        if _is_empty(value):
            cleaned = None
            if value is not None:
                rules.append("empty_value_to_null")
        elif data_type == "STRING":
            token = cleaned_source
            cleaned, category_rules, review_reason = _standardize_category(
                column, token, display_case=active_config.display_case
            )
            rules.extend(category_rules)
        elif data_type == "BOOLEAN":
            token = str(cleaned_source).lower()
            if token in {"true", "yes", "y", "1"}:
                cleaned = True
                rules.append("parsed_boolean")
            elif token in {"false", "no", "n", "0"}:
                cleaned = False
                rules.append("parsed_boolean")
            else:
                cleaned = cleaned_source
        elif data_type == "INTEGER":
            try:
                number = Decimal(_numeric_token(cleaned_source, column))
                cleaned = int(number) if number.is_finite() and number == number.to_integral_value() else cleaned_source
                if cleaned != value:
                    rules.append("parsed_integer")
            except InvalidOperation:
                cleaned = cleaned_source
        elif data_type == "NUMBER":
            try:
                number = Decimal(_numeric_token(cleaned_source, column))
                cleaned = float(number) if number.is_finite() else None
                if cleaned != value:
                    rules.append("parsed_number")
            except InvalidOperation:
                cleaned = cleaned_source
        elif data_type == "DATE" and _date_matches(cleaned_source):
            cleaned = _standard_date(cleaned_source)
            if cleaned != value:
                rules.append("standardized_date")
        else:
            cleaned = normalize_value(cleaned_source, column)
            if isinstance(cleaned, str) and schema is None and _is_categorical_text_column(column):
                cleaned, category_rules, review_reason = _standardize_category(
                    column, cleaned, display_case=active_config.display_case
                )
                rules.extend(category_rules)
        if column in {"department", "department_name"} and isinstance(cleaned, str):
            if re.search(r"[^\w\s&()./'-]", cleaned, flags=re.UNICODE):
                review_reason = review_reason or "unapproved_special_character_in_department"
        if cleaned != value or review_reason:
            audit.append({
                "column_name": column,
                "original_value": value,
                "standardized_value": cleaned,
                "transformation": ";".join(dict.fromkeys(rules)) or "review_only",
                "validation_status": "REVIEW" if review_reason else "CORRECTED",
                "reason": review_reason,
            })
        output[column] = cleaned
    return output, audit


def _classify_audit_rules(transformation: str) -> set[str]:
    categories = set()
    for part in str(transformation or "").split(";"):
        if not part or part == "review_only":
            continue
        if "special" in part or "nonprinting" in part:
            categories.add("special_chars")
        if part.startswith("spelling_corrected") or part.startswith("approved_alias"):
            categories.add("spelling")
        if part in {"case_standardized", "case_normalized"}:
            categories.add("case")
    return categories


def build_cleaning_summary(
    *,
    original_row_count: int,
    cleaned_row_count: int,
    duplicate_records_detected: int,
    invalid_records_detected: int,
    missing_by_column: dict[str, int],
    audit_entries: list[dict],
) -> dict:
    """Build a complete, auditable Silver cleaning summary report."""
    special_chars = 0
    spelling = 0
    case_standardized = 0
    review_count = 0
    changes_by_rule: dict[str, int] = {}
    column_summary: dict[str, dict] = {}

    for col, miss_count in (missing_by_column or {}).items():
        entry = column_summary.setdefault(col, {
            "missing": 0, "corrected": 0, "special_chars": 0,
            "spelling": 0, "case": 0, "review": 0, "total_changes": 0,
        })
        entry["missing"] = int(miss_count or 0)

    for item in audit_entries:
        col = str(item.get("column_name") or "")
        entry = column_summary.setdefault(col, {
            "missing": 0, "corrected": 0, "special_chars": 0,
            "spelling": 0, "case": 0, "review": 0, "total_changes": 0,
        })
        status = item.get("validation_status")
        transformation = str(item.get("transformation") or "")
        if status == "REVIEW":
            review_count += 1
            entry["review"] += 1
        elif status == "CORRECTED":
            entry["corrected"] += 1
        if item.get("standardized_value") != item.get("original_value"):
            entry["total_changes"] += 1
            for rule in transformation.split(";"):
                if rule and rule != "review_only":
                    key = rule.split(":", 1)[0]
                    changes_by_rule[key] = changes_by_rule.get(key, 0) + 1
            cats = _classify_audit_rules(transformation)
            if "special_chars" in cats:
                special_chars += 1
                entry["special_chars"] += 1
            if "spelling" in cats:
                spelling += 1
                entry["spelling"] += 1
            if "case" in cats:
                case_standardized += 1
                entry["case"] += 1

    records_rejected = int(invalid_records_detected) + int(duplicate_records_detected)
    return {
        "original_row_count": int(original_row_count),
        "cleaned_row_count": int(cleaned_row_count),
        "records_retained": int(cleaned_row_count),
        "records_rejected": records_rejected,
        "invalid_records_detected": int(invalid_records_detected),
        "duplicate_records_detected": int(duplicate_records_detected),
        "missing_values_detected": sum(int(v or 0) for v in (missing_by_column or {}).values()),
        "special_characters_corrected": special_chars,
        "spelling_corrections_applied": spelling,
        "case_standardizations_applied": case_standardized,
        "values_flagged_for_review": review_count,
        "changes_by_rule": changes_by_rule,
        "column_summary": dict(sorted(column_summary.items())),
    }


def clean_records_report(records, schema=None, cleaning_config=None):
    """Apply cleaning rules to a list of records and return verified stats."""
    active_schema = schema or infer_schema(records)
    cleaned_records = []
    audit_entries = []
    changes_by_column = {}
    changes_by_rule = {}
    for index, raw in enumerate(records, start=1):
        cleaned, row_audit = normalized_record_with_audit(raw, active_schema, cleaning_config=cleaning_config)
        cleaned_records.append(cleaned)
        for item in row_audit:
            if item["validation_status"] == "CORRECTED":
                col = item["column_name"]
                changes_by_column[col] = changes_by_column.get(col, 0) + 1
                for rule in str(item["transformation"]).split(";"):
                    changes_by_rule[rule] = changes_by_rule.get(rule, 0) + 1
            audit_entries.append({"source_row_number": index, **item})
    return {
        "schema": active_schema,
        "records_processed": len(records),
        "values_corrected": sum(changes_by_column.values()),
        "changes_by_column": changes_by_column,
        "changes_by_rule": changes_by_rule,
        "cleaned_records": cleaned_records,
        "audit_entries": audit_entries,
    }


def detect_dataset(columns):
    names = {normalize_column(name) for name in columns}
    has_employee = bool(names & set(EMPLOYEE_ID_FIELDS))
    has_department = bool(names & set(DEPARTMENT_FIELDS))
    has_leave = bool(names & {"leave_date", "leave_type", "leave_status", "leave_hours"})
    has_attendance = bool(names & {"attendance_date", "work_date", "check_in", "check_in_time"}) or (
        "date" in names and bool(names & {"attendance_status", "work_hours", "working_hours", "overtime_hours"})
    )
    if has_employee and has_leave:
        return "leave"
    if has_employee and has_attendance and bool(names & {"attendance_status", "status", "work_hours", "working_hours"}):
        return "attendance"
    if has_employee and has_department:
        return "employee"
    return "generic"


def record_hash(record):
    payload = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_record(record, dataset_type, schema=None):
    reasons = []
    employee_number = next((record.get(name) for name in EMPLOYEE_ID_FIELDS if record.get(name) is not None), None)
    if dataset_type in {"employee", "attendance", "leave"} and employee_number is None:
        reasons.append("missing_employee_number")
    if dataset_type == "employee":
        department = next((record.get(name) for name in DEPARTMENT_FIELDS if record.get(name) is not None), None)
        if department is None:
            reasons.append("missing_department")
    for field, email in record.items():
        name = normalize_column(field)
        if (name == "email" or name.endswith("_email") or name in {"email_address", "email_id"}) and email is not None and str(email).strip():
            token = str(email).strip()
            if len(token) > 254 or not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", token):
                reasons.append("invalid_email")

    for field, value in record.items():
        field = normalize_column(field)
        is_date_field = (field == "date" or field.startswith("date_") or field.endswith(DATE_FIELD_SUFFIXES)
                         or field in {"dob", "birthdate", "hiredate", "joiningdate", "startdate", "terminationdate"})
        if value is None or not is_date_field:
            continue
        if field in {"updated_at", "created_at", "ingested_at", "transformed_at"}:
            continue
        if dataset_type == "attendance" and field in {"attendance_date", "work_date", "date"}:
            continue
        if not _is_date(value):
            reasons.append(f"invalid_date:{field}")

    numeric_types = {"INTEGER", "NUMBER", "DECIMAL", "NUMERIC", "FLOAT", "DOUBLE", "REAL"}
    for field, value in record.items():
        name = normalize_column(field)
        if value is None or not schema or str(schema.get(name, "")).upper() not in numeric_types:
            continue
        try:
            number = Decimal(_numeric_token(value, name))
            if not number.is_finite():
                reasons.append(f"invalid_numeric:{name}")
        except InvalidOperation:
            reasons.append(f"invalid_numeric:{name}")

    invalid_salary = False
    for salary_field in SALARY_FIELDS:
        if salary_field not in record or record.get(salary_field) is None:
            continue
        token = _numeric_token(record[salary_field], salary_field)
        try:
            amount = Decimal(token)
            if not amount.is_finite() or amount < 0:
                invalid_salary = True
        except InvalidOperation:
            invalid_salary = True
    if invalid_salary:
        reasons.append("invalid_salary")

    for field, value in record.items():
        name = normalize_column(field)
        if not (name == "department" or name == "department_name" or name.endswith("_category")):
            continue
        if value is None:
            continue
        token = str(value).strip()
        if (token.lower() in PLACEHOLDER_CATEGORIES or not any(c.isalnum() for c in token)
                or len(token) > 200 or any(ord(c) < 32 for c in token)):
            reasons.append("invalid_department" if "department" in name else f"invalid_category:{name}")

    if dataset_type == "attendance":
        attendance_date = record.get("attendance_date", record.get("work_date", record.get("date")))
        if not attendance_date:
            reasons.append("missing_attendance_date")
        elif not _is_date(attendance_date):
            reasons.append("invalid_attendance_date")
        if not record.get("attendance_status", record.get("status")):
            reasons.append("missing_attendance_status")
        for field in ("work_hours", "working_hours", "overtime_hours"):
            value = record.get(field)
            if value is not None:
                try:
                    if Decimal(str(value)) < 0:
                        reasons.append(f"negative_{field}")
                except InvalidOperation:
                    reasons.append(f"invalid_{field}")
    return reasons


def _is_date(value):
    return _date_matches(value)


def _standard_date(value):
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    token = str(value).strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", token):
        try:
            return datetime.fromisoformat(token.replace("Z", "+00:00")).date().isoformat()
        except ValueError:
            return token
    for pattern in _DATE_PATTERNS:
        try:
            return datetime.strptime(token, pattern).date().isoformat()
        except ValueError:
            continue
    return token
