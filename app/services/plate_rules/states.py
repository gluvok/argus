"""Indian state/UT codes and official vehicle registration regex patterns."""

import re

STATE_CODES: dict[str, str] = {
    "AN": "Andaman and Nicobar Islands", "AP": "Andhra Pradesh", "AR": "Arunachal Pradesh",
    "AS": "Assam", "BR": "Bihar", "CG": "Chhattisgarh", "CH": "Chandigarh",
    "DD": "Daman and Diu", "DL": "Delhi", "DN": "Dadra and Nagar Haveli", "GA": "Goa",
    "GJ": "Gujarat", "HP": "Himachal Pradesh", "HR": "Haryana", "JH": "Jharkhand",
    "JK": "Jammu and Kashmir", "KA": "Karnataka", "KL": "Kerala", "LA": "Ladakh",
    "LD": "Lakshadweep", "MH": "Maharashtra", "ML": "Meghalaya", "MN": "Manipur",
    "MP": "Madhya Pradesh", "MZ": "Mizoram", "NL": "Nagaland", "OD": "Odisha",
    "OR": "Odisha", "PB": "Punjab", "PY": "Puducherry", "RJ": "Rajasthan",
    "SK": "Sikkim", "TN": "Tamil Nadu", "TR": "Tripura", "TS": "Telangana",
    "TG": "Telangana", "UK": "Uttarakhand", "UA": "Uttarakhand", "UP": "Uttar Pradesh",
    "WB": "West Bengal",
}

# Commercial state-series plates only: no BH, diplomatic, defence or no-series forms.
# Delhi alone uses 1-digit districts (DL1LAE...); elsewhere they are a truncated misread (HR5B0358).
_NON_DL = "|".join(sorted(c for c in STATE_CODES if c != "DL"))
_SEP = r"[\s.-]?"

INDIAN_PLATE_REGEX: re.Pattern[str] = re.compile(
    rf"({_NON_DL}){_SEP}(?:0[1-9]|[1-9]\d){_SEP}([A-HJ-NP-Z]{{1,3}}){_SEP}(\d{{4}})"
    r"|"
    rf"(DL){_SEP}(?:0?[1-9]|1[0-6]){_SEP}([A-HJ-NP-Z]{{1,3}}){_SEP}(\d{{4}})",
    re.IGNORECASE,
)
