"""SQL Server persistence helpers for VKYC extraction results."""

from __future__ import annotations

import os
import re
from datetime import datetime
from typing import Any, Dict, Optional


CONNECTION_ENV_VAR = "MSSQL_CONNECTION_STRING"


def _normalize_dob(value: Any) -> Optional[str]:
    """Store extracted dates consistently as DD-MM-YYYY text."""
    if not isinstance(value, str) or not value.strip():
        return None
    cleaned = value.strip()
    for input_format in ("%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(cleaned, input_format).strftime("%d-%m-%Y")
        except ValueError:
            continue
    return cleaned


def _driver_from_connection_string(connection_string: str) -> Optional[str]:
    match = re.search(r"(?:^|;)\s*DRIVER\s*=\s*\{([^}]*)\}", connection_string, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    match = re.search(r"(?:^|;)\s*DRIVER\s*=\s*([^;]+)", connection_string, re.IGNORECASE)
    return match.group(1).strip() if match else None


def _replace_driver(connection_string: str, driver_name: str) -> str:
    driver_value = "{" + driver_name + "}"
    pattern = r"(^|;)\s*DRIVER\s*=\s*(?:\{[^}]*\}|[^;]*)"
    replacement = r"\1DRIVER=" + driver_value
    if re.search(pattern, connection_string, re.IGNORECASE):
        return re.sub(pattern, replacement, connection_string, count=1, flags=re.IGNORECASE)
    return f"DRIVER={driver_value};{connection_string}"


def _candidate_drivers(pyodbc: Any, configured_driver: Optional[str]) -> list[str]:
    installed = [str(name) for name in pyodbc.drivers() if "sql server" in str(name).lower()]
    installed.sort(reverse=True)
    candidates: list[str] = []
    if configured_driver:
        candidates.append(configured_driver)
    for driver in installed:
        if driver not in candidates:
            candidates.append(driver)
    return candidates


def _connect(connection_string: str) -> Any:
    try:
        import pyodbc
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("pyodbc is not installed.") from exc

    configured_driver = _driver_from_connection_string(connection_string)
    candidates = _candidate_drivers(pyodbc, configured_driver)
    if not candidates:
        raise RuntimeError("No Microsoft SQL Server ODBC driver is installed.")

    errors: list[str] = []
    for driver in candidates:
        candidate_string = _replace_driver(connection_string, driver)
        try:
            return pyodbc.connect(candidate_string, timeout=15)
        except pyodbc.Error as exc:
            # Do not expose the connection string or credentials in logs/results.
            errors.append(f"{driver}: {str(exc).splitlines()[0][:240]}")

    raise RuntimeError("SQL Server connection failed. " + " | ".join(errors))


def update_cust_demog(
    partner_loan_id: str,
    extracted: Dict[str, Any],
    connection_string: str,
) -> Dict[str, Any]:
    """Update the three VKYC columns, writing None for unavailable fields."""
    pan_details = extracted.get("pan_details") or {}
    name = pan_details.get("Name")
    dob = pan_details.get("Date of Birth")
    pan = pan_details.get("ID Number")

    values = {
        "Vkyc_name": name if isinstance(name, str) and name.strip() else None,
        "Vkyc_dob": _normalize_dob(dob),
        "Vkyc_pan_no": pan if isinstance(pan, str) and pan.strip() else None,
    }

    sql = """
        UPDATE ksf_loan_onboarding.dbo.Cust_demog
        SET Vkyc_name = ?, Vkyc_dob = ?, Vkyc_pan_no = ?
        WHERE Partner_Loan_ID = ?
        ; SELECT @@ROWCOUNT
    """

    connection = _connect(connection_string)
    try:
        cursor = connection.cursor()
        cursor.execute(
            sql,
            values["Vkyc_name"],
            values["Vkyc_dob"],
            values["Vkyc_pan_no"],
            partner_loan_id,
        )
        cursor.nextset()
        row = cursor.fetchone()
        row_count = int(row[0]) if row else 0
        connection.commit()
    finally:
        connection.close()

    return {
        "status": "UPDATED" if row_count else "NOT_FOUND",
        "updated_fields": [key for key, value in values.items() if value is not None],
        "null_fields": [key for key, value in values.items() if value is None],
        "rows_affected": row_count,
    }


def get_connection_string(env_var: str = CONNECTION_ENV_VAR) -> str:
    from config import load_dotenv

    load_dotenv()
    connection_string = os.environ.get(env_var, "").strip()
    if not connection_string:
        raise RuntimeError(f"Environment variable {env_var} is not set.")
    return connection_string
