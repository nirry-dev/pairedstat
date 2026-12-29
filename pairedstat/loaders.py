"""Input loaders for CSV/TSV, JSONL, ``evalkit`` JSON, and ``Study01Ledger`` JSON."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
import re
from typing import Any, List, Mapping, Optional, Sequence, Union

__all__ = ["TrialRow", "DataLoadError", "load_rows"]

REQUIRED_ROW_FIELDS = ("task_id", "arm", "repeat", "passed", "cost_usd")


class DataLoadError(ValueError):
    """Raised when an evaluation input file cannot be parsed or validated."""


@dataclass(frozen=True)
class TrialRow:
    """Normalized single-attempt evaluation record."""

    task_id: str
    arm: str
    repeat: int
    passed: bool
    cost_usd: float
    stratum: Optional[str] = None
    headroom_stopped: bool = False
    unsettled_usd: float = 0.0
    budget_usd: Optional[float] = None


def _parse_bool(value: Any, field_name: str, context: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "t", "y"):
            return True
        if lowered in ("false", "0", "no", "f", "n"):
            return False
    raise DataLoadError(f"{context}: invalid boolean for '{field_name}': {value!r}")


def _parse_optional_bool(value: Any, field_name: str, context: str) -> bool:
    if value is None or (isinstance(value, str) and not value.strip()):
        return False
    return _parse_bool(value, field_name, context)


def _parse_non_negative_float(value: Any, field_name: str, context: str, *, default: Optional[float] = None) -> float:
    if value is None or (isinstance(value, str) and not value.strip()):
        if default is not None:
            return default
        raise DataLoadError(f"{context}: missing value for '{field_name}'")
    if isinstance(value, bool):
        raise DataLoadError(f"{context}: invalid float for '{field_name}': {value!r}")
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        raise DataLoadError(f"{context}: invalid float for '{field_name}': {value!r}") from None
    if not math.isfinite(parsed) or parsed < 0.0:
        raise DataLoadError(f"{context}: '{field_name}' must be a finite non-negative number, got {parsed!r}")
    return parsed


def _parse_repeat(value: Any, context: str) -> int:
    if isinstance(value, bool) or value is None or (isinstance(value, str) and not value.strip()):
        raise DataLoadError(f"{context}: invalid integer for 'repeat': {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        raise DataLoadError(f"{context}: invalid integer for 'repeat': {value!r}") from None
    if isinstance(value, float) and not value.is_integer():
        raise DataLoadError(f"{context}: 'repeat' must be an integer, got {value!r}")
    if parsed < 0:
        raise DataLoadError(f"{context}: 'repeat' must be >= 0, got {parsed!r}")
    return parsed


def _clean_optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _row_from_mapping(raw: Mapping[str, Any], context: str) -> TrialRow:
    missing = [field for field in REQUIRED_ROW_FIELDS if field not in raw]
    if missing:
        raise DataLoadError(f"{context}: missing required field(s): {', '.join(missing)}")

    task_id = _clean_optional_str(raw.get("task_id"))
    arm = _clean_optional_str(raw.get("arm"))
    if not task_id:
        raise DataLoadError(f"{context}: 'task_id' must be non-empty")
    if not arm:
        raise DataLoadError(f"{context}: 'arm' must be non-empty")

    repeat = _parse_repeat(raw.get("repeat"), context)
    passed = _parse_bool(raw.get("passed"), "passed", context)
    cost_usd = _parse_non_negative_float(raw.get("cost_usd"), "cost_usd", context)
    stratum = _clean_optional_str(raw.get("stratum"))
    headroom_stopped = _parse_optional_bool(raw.get("headroom_stopped"), "headroom_stopped", context)
    unsettled_usd = _parse_non_negative_float(raw.get("unsettled_usd"), "unsettled_usd", context, default=0.0)

    raw_budget = raw.get("budget_usd")
    budget_usd: Optional[float]
    if raw_budget is None or (isinstance(raw_budget, str) and not raw_budget.strip()):
        budget_usd = None
    else:
        budget_usd = _parse_non_negative_float(raw_budget, "budget_usd", context)

    return TrialRow(
        task_id=task_id,
        arm=arm,
        repeat=repeat,
        passed=passed,
        cost_usd=cost_usd,
        stratum=stratum,
        headroom_stopped=headroom_stopped,
        unsettled_usd=unsettled_usd,
        budget_usd=budget_usd,
    )


def _rows_from_csv(path: Path, delimiter: str) -> List[TrialRow]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as err:
        raise DataLoadError(f"cannot read {path}: {err}") from None

    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)
    if not reader.fieldnames:
        raise DataLoadError(f"{path}: CSV file is empty or missing a header row")

    header_set = {name.strip() for name in reader.fieldnames if name is not None}
    missing = [field for field in REQUIRED_ROW_FIELDS if field not in header_set]
    if missing:
        raise DataLoadError(f"{path}: missing required column(s): {', '.join(missing)}")

    rows: List[TrialRow] = []
    for line_no, raw in enumerate(reader, start=2):
        cleaned = {k.strip(): v for k, v in raw.items() if k is not None}
        if not any(v is not None and str(v).strip() for v in cleaned.values()):
            continue
        rows.append(_row_from_mapping(cleaned, f"{path}:{line_no}"))

    if not rows:
        raise DataLoadError(f"{path}: no data rows found")
    return rows


def _rows_from_jsonl(path: Path) -> List[TrialRow]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as err:
        raise DataLoadError(f"cannot read {path}: {err}") from None

    rows: List[TrialRow] = []
    for line_no, line in enumerate(re.split(r"\r\n|\n|\r", text), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as err:
            raise DataLoadError(f"{path}:{line_no}: invalid JSON: {err}") from None
        if not isinstance(obj, Mapping):
            raise DataLoadError(f"{path}:{line_no}: expected a JSON object per line")
        rows.append(_row_from_mapping(obj, f"{path}:{line_no}"))

    if not rows:
        raise DataLoadError(f"{path}: no data rows found")
    return rows


def _rows_from_evalkit_report(data: Mapping[str, Any], source: str, arm_name: Optional[str] = None) -> List[TrialRow]:
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise DataLoadError(f"{source}: evalkit report has no 'cases' list")

    resolved_arm = (
        _clean_optional_str(arm_name)
        or _clean_optional_str(data.get("arm"))
        or _clean_optional_str(data.get("model"))
        or "evalkit"
    )
    rows: List[TrialRow] = []
    for idx, case in enumerate(cases, start=1):
        ctx = f"{source}:cases[{idx - 1}]"
        if not isinstance(case, Mapping):
            raise DataLoadError(f"{ctx}: expected a JSON object")
        name = _clean_optional_str(case.get("name")) or f"case_{idx}"
        repeats_raw = case.get("repeats", data.get("repeats", 1))
        repeats = _parse_repeat(repeats_raw, ctx)
        if repeats < 1:
            raise DataLoadError(f"{ctx}: 'repeats' must be >= 1, got {repeats}")
        passes = _parse_repeat(case.get("passes", 0), ctx)
        if passes > repeats:
            raise DataLoadError(f"{ctx}: 'passes' ({passes}) cannot exceed 'repeats' ({repeats})")

        stratum = _clean_optional_str(case.get("stratum"))
        if "cost_usd" in case and case.get("cost_usd") is not None:
            per_repeat_cost = _parse_non_negative_float(case.get("cost_usd"), "cost_usd", ctx)
        elif "total_cost_usd" in case and case.get("total_cost_usd") is not None:
            per_repeat_cost = _parse_non_negative_float(case.get("total_cost_usd"), "total_cost_usd", ctx) / float(repeats)
        else:
            per_repeat_cost = 0.0

        raw_budget = case.get("budget_usd")
        budget_usd = (
            _parse_non_negative_float(raw_budget, "budget_usd", ctx)
            if raw_budget is not None
            else None
        )

        for r in range(1, repeats + 1):
            rows.append(
                TrialRow(
                    task_id=name,
                    arm=resolved_arm,
                    repeat=r,
                    passed=(r <= passes),
                    cost_usd=per_repeat_cost,
                    stratum=stratum,
                    budget_usd=budget_usd,
                )
            )
    return rows


def _rows_from_study01_ledger(
    data: Mapping[str, Any],
    source: str,
    *,
    include_b1: bool = False,
) -> List[TrialRow]:
    raw_rows = data.get("rows")
    if not isinstance(raw_rows, list) or not raw_rows:
        raise DataLoadError(f"{source}: Study01Ledger JSON has no 'rows' list")

    rows: List[TrialRow] = []
    for idx, entry in enumerate(raw_rows):
        ctx = f"{source}:rows[{idx}]"
        if not isinstance(entry, Mapping):
            raise DataLoadError(f"{ctx}: expected a JSON object")

        if "taskNumber" in entry and entry.get("taskNumber") is not None:
            t_num = _parse_repeat(entry.get("taskNumber"), ctx)
            task_id = f"T{t_num:02d}"
        elif "task_id" in entry:
            task_id = _clean_optional_str(entry.get("task_id")) or ""
            if not task_id:
                raise DataLoadError(f"{ctx}: empty 'task_id'")
        else:
            raise DataLoadError(f"{ctx}: missing 'taskNumber'")

        arm = _clean_optional_str(entry.get("arm"))
        if not arm:
            raise DataLoadError(f"{ctx}: missing 'arm'")

        repeat = _parse_repeat(entry.get("repeatIndex", entry.get("repeat", 1)), ctx)
        passed = entry.get("verifiedCompleted") is True
        cost_usd = _parse_non_negative_float(entry.get("normalizedCostUSD"), "normalizedCostUSD", ctx, default=0.0)
        unsettled_usd = _parse_non_negative_float(entry.get("unsettledUSD"), "unsettledUSD", ctx, default=0.0)
        stratum = _clean_optional_str(entry.get("stratum"))
        headroom_stopped = _parse_optional_bool(entry.get("headroomStopped"), "headroomStopped", ctx)
        raw_budget = entry.get("budgetUSD")
        budget_usd = (
            _parse_non_negative_float(raw_budget, "budgetUSD", ctx)
            if raw_budget is not None
            else None
        )

        rows.append(
            TrialRow(
                task_id=task_id,
                arm=arm,
                repeat=repeat,
                passed=passed,
                cost_usd=cost_usd,
                stratum=stratum,
                headroom_stopped=headroom_stopped,
                unsettled_usd=unsettled_usd,
                budget_usd=budget_usd,
            )
        )

        if include_b1 and arm == "B" and entry.get("firstVerifiedCompleted") is not None:
            first_cost = _parse_non_negative_float(
                entry.get("firstCostUSD", entry.get("normalizedCostUSD")),
                "firstCostUSD",
                ctx,
                default=0.0,
            )
            first_headroom = _parse_optional_bool(
                entry.get("firstHeadroomStopped", entry.get("headroomStopped")),
                "firstHeadroomStopped",
                ctx,
            )
            rows.append(
                TrialRow(
                    task_id=task_id,
                    arm="B1",
                    repeat=repeat,
                    passed=(entry.get("firstVerifiedCompleted") is True),
                    cost_usd=first_cost,
                    stratum=stratum,
                    headroom_stopped=first_headroom,
                    unsettled_usd=0.0,
                    budget_usd=budget_usd,
                )
            )

    return rows


def _is_study01_rows(raw_rows: Sequence[Any]) -> bool:
    for item in raw_rows:
        if isinstance(item, Mapping):
            return any(
                key in item
                for key in ("taskNumber", "verifiedCompleted", "normalizedCostUSD", "repeatIndex")
            )
    return False


def _rows_from_json(path: Path, *, arm_name: Optional[str] = None, include_b1: bool = False) -> List[TrialRow]:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError) as err:
        raise DataLoadError(f"cannot read {path}: {err}") from None
    except json.JSONDecodeError as err:
        raise DataLoadError(f"{path}: invalid JSON: {err}") from None

    source = str(path)
    if isinstance(data, list):
        if not data:
            raise DataLoadError(f"{source}: JSON list is empty")
        if all(isinstance(item, Mapping) and "cases" in item for item in data):
            rows: List[TrialRow] = []
            for idx, item in enumerate(data):
                rows.extend(_rows_from_evalkit_report(item, f"{source}[{idx}]", arm_name=None))
            return rows
        rows = []
        for idx, item in enumerate(data):
            if not isinstance(item, Mapping):
                raise DataLoadError(f"{source}[{idx}]: expected a JSON object")
            rows.append(_row_from_mapping(item, f"{source}[{idx}]"))
        return rows

    if isinstance(data, Mapping):
        if isinstance(data.get("rows"), list):
            raw_rows = data["rows"]
            if not raw_rows:
                raise DataLoadError(f"{source}: 'rows' list is empty")
            if _is_study01_rows(raw_rows):
                return _rows_from_study01_ledger(data, source, include_b1=include_b1)
            rows = []
            for idx, item in enumerate(raw_rows):
                if not isinstance(item, Mapping):
                    raise DataLoadError(f"{source}:rows[{idx}]: expected a JSON object")
                rows.append(_row_from_mapping(item, f"{source}:rows[{idx}]"))
            return rows

        if isinstance(data.get("arms"), Mapping):
            arms_map = data["arms"]
            if not arms_map:
                raise DataLoadError(f"{source}: 'arms' mapping is empty")
            rows = []
            for key, report in arms_map.items():
                if not isinstance(report, Mapping):
                    raise DataLoadError(f"{source}:arms[{key!r}]: expected an evalkit report object")
                rows.extend(_rows_from_evalkit_report(report, f"{source}:arms[{key!r}]", arm_name=str(key)))
            return rows

        if isinstance(data.get("reports"), list):
            reports = data["reports"]
            if not reports:
                raise DataLoadError(f"{source}: 'reports' list is empty")
            rows = []
            for idx, report in enumerate(reports):
                if not isinstance(report, Mapping):
                    raise DataLoadError(f"{source}:reports[{idx}]: expected an evalkit report object")
                rows.extend(_rows_from_evalkit_report(report, f"{source}:reports[{idx}]", arm_name=None))
            return rows

        if isinstance(data.get("cases"), list):
            return _rows_from_evalkit_report(data, source, arm_name=arm_name)

    raise DataLoadError(
        f"{source}: unrecognized JSON schema (expected row list, {{'rows': [...]}}, evalkit report, or Study01Ledger)"
    )


def load_rows(
    path: Union[str, Path],
    *,
    arm_name: Optional[str] = None,
    include_b1: bool = False,
) -> List[TrialRow]:
    """Load trial rows from CSV/TSV, JSONL/NDJSON, ``evalkit`` JSON, or ``Study01Ledger`` JSON."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        return _rows_from_csv(file_path, delimiter=",")
    if suffix == ".tsv":
        return _rows_from_csv(file_path, delimiter="\t")
    if suffix in (".jsonl", ".ndjson"):
        return _rows_from_jsonl(file_path)
    if suffix == ".json":
        return _rows_from_json(file_path, arm_name=arm_name, include_b1=include_b1)
    raise DataLoadError(
        f"{file_path}: unsupported file extension {suffix!r} (expected .csv, .tsv, .jsonl, .ndjson, or .json)"
    )
