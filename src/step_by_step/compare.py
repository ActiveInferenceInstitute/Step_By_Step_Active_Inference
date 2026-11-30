"""Report what an edited run changed relative to a baseline run, or set two fits side by side."""

import csv
import json
import math
from difflib import unified_diff
from pathlib import Path


def _scenarios(run, role):
    directory = run / "scenarios"
    if not directory.is_dir():
        raise ValueError(
            f"The {role} is not a run directory: {run}. Give two directories written by "
            "`step-by-step run` or `step-by-step lesson`, or two written by `step-by-step fit`."
        )
    return {
        path.stem: json.loads(path.read_text(encoding="utf-8")) for path in directory.glob("*.json")
    }


def _show(value, digits):
    if isinstance(value, list):
        return "[" + ", ".join(_show(entry, digits) for entry in value) + "]"
    if isinstance(value, dict):
        return (
            "{" + ", ".join(f"{key}: {_show(entry, digits)}" for key, entry in value.items()) + "}"
        )
    return f"{value:.{digits}g}" if isinstance(value, float) else str(value)


def _parsed(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            pass
    return value


def _same(old, new):
    """Treat differences at the level of floating-point rounding as no change."""
    old, new = _parsed(old), _parsed(new)
    if isinstance(old, bool) or isinstance(new, bool):
        return old == new
    if isinstance(old, (int, float)) and isinstance(new, (int, float)):
        if math.isnan(old) and math.isnan(new):
            return True
        return math.isclose(old, new, rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(old, list) and isinstance(new, list):
        return len(old) == len(new) and all(map(_same, old, new))
    if isinstance(old, dict) and isinstance(new, dict):
        return old.keys() == new.keys() and all(_same(old[key], new[key]) for key in old)
    return old == new


def _pair(old, new):
    """Print six significant figures, adding digits only until a smaller change shows."""
    old, new = _parsed(old), _parsed(new)
    for digits in (6, 9, 12, 17):
        shown = _show(old, digits), _show(new, digits)
        if shown[0] != shown[1]:
            break
    return shown


def _model_changes(baseline, edited, before, after):
    lines = []
    for relative in sorted(set(before["models"]) | set(after["models"])):
        if before["models"].get(relative) == after["models"].get(relative):
            continue
        if relative not in before["models"] or relative not in after["models"]:
            lines.append(f"  {relative} is recorded by one run only")
            continue
        old = (baseline / relative).read_text(encoding="utf-8").splitlines()
        new = (edited / relative).read_text(encoding="utf-8").splitlines()
        lines.append(f"  {relative}")
        for line in unified_diff(old, new, lineterm="", n=0):
            if line.startswith(("---", "+++")):
                continue
            lines.append(f"    {line}")
    return lines


def _rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or ()), list(reader)


def _summary_changes(old_path, new_path, limit):
    old_header, old_rows = _rows(old_path)
    new_header, new_rows = _rows(new_path)
    lines = []
    if old_header != new_header:
        lines.append("  The summaries have different columns, so only shared columns are compared.")
    if len(old_rows) != len(new_rows):
        lines.append(
            f"  The baseline has {len(old_rows)} rows and the edited run has {len(new_rows)}; "
            "the shared leading rows are compared."
        )
    shared = [column for column in old_header if column in new_header]
    label = shared[0] if shared else None
    changed = []
    for number, (old, new) in enumerate(zip(old_rows, new_rows), start=1):
        cells = [
            "{} {} -> {}".format(column, *_pair(old[column], new[column]))
            for column in shared
            if not _same(old[column], new[column])
        ]
        if cells:
            name = f"row {number}"
            if label is not None and old[label] == new[label]:
                name += f" ({label}={old[label]})"
            changed.append(f"  {name}: " + "; ".join(cells))
    if not changed:
        lines.append("  No summary value changed.")
    lines.extend(changed if limit is None else changed[:limit])
    if limit is not None and len(changed) > limit:
        lines.append(f"  ... and {len(changed) - limit} more changed rows. Add --all to list them.")
    return lines


def _records(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _record_name(number, record):
    """Add the trial, step or epoch a record carries, so a reader can find it in the trace."""
    place = ", ".join(
        f"{key}={record[key]}" for key in ("participant", "trial", "step", "epoch") if key in record
    )
    return f"record {number} ({place})" if place else f"record {number}"


def _trace_changes(old_path, new_path, fields, limit):
    old_records, new_records = _records(old_path), _records(new_path)
    lines = []
    if len(old_records) != len(new_records):
        lines.append(
            f"  The baseline trace has {len(old_records)} records and the edited trace has "
            f"{len(new_records)}; the shared leading records are compared."
        )
    known = set().union(*old_records, *new_records) if old_records or new_records else set()
    for field in fields:
        if field not in known:
            raise ValueError(
                f"No trace record has a field named {field!r}. "
                f"Fields in {old_path.name}: {', '.join(sorted(known))}."
            )
    changed = []
    for number, (old, new) in enumerate(zip(old_records, new_records), start=1):
        names = [key for key in old if key in new and not _same(old[key], new[key])]
        names += [f"{key} (baseline only)" for key in old if key not in new]
        names += [f"{key} (edited only)" for key in new if key not in old]
        if not names:
            continue
        if fields:
            for field in fields:
                if (field in old) != (field in new):
                    side = "baseline" if field in old else "edited"
                    changed.append(f"  {_record_name(number, old)}, {field}:")
                    changed.append(f"    only the {side} run records this field")
                    changed.append(
                        f"    {side:8} {_pair(*[(old if field in old else new)[field]] * 2)[0]}"
                    )
                elif field in names:
                    changed.append(f"  {_record_name(number, old)}, {field}:")
                    shown = _pair(old[field], new[field])
                    changed.append(f"    baseline {shown[0]}")
                    changed.append(f"    edited   {shown[1]}")
        else:
            more = f", and {len(names) - 8} more" if len(names) > 8 and limit is not None else ""
            shown = names if limit is None else names[:8]
            changed.append(f"  {_record_name(number, old)}: {', '.join(shown)}{more}")
    if not changed:
        lines.append(
            "  The requested fields are identical." if fields else "  No trace field changed."
        )
    budget = None if limit is None else limit * (3 if fields else 1)
    lines.extend(changed if budget is None else changed[:budget])
    if budget is not None and len(changed) > budget:
        lines.append("  ... more records changed. Add --all to list them.")
    if changed and not fields:
        lines.append("  Add --field NAME to print both values of a field.")
    return lines


def _fit_changes(baseline, edited):
    """Set two fits of the same choices side by side, as a model comparison reads them."""
    old = json.loads((baseline / "fits.json").read_text(encoding="utf-8"))
    new = json.loads((edited / "fits.json").read_text(encoding="utf-8"))
    shared = [name for name in old if name in new]
    if not shared:
        raise ValueError(
            f"The two fits share no participant. The baseline holds {', '.join(old) or 'none'} "
            f"and the edited fit holds {', '.join(new) or 'none'}."
        )
    lines = []
    for name in shared:
        before, after = old[name], new[name]
        lines.append(f"Participant {name}")
        for label, fit in (("baseline", before), ("edited  ", after)):
            if "fitted_parameters" in fit:
                lines.append(f"  {label} fits {', '.join(fit['fitted_parameters'])}")
        for parameter in before["estimates"]:
            if parameter in after["estimates"]:
                lines.append(
                    "  {} {} -> {}".format(
                        parameter,
                        *_pair(before["estimates"][parameter], after["estimates"][parameter]),
                    )
                )
        baseline_history = before.get("history_sha256")
        edited_history = after.get("history_sha256")
        if not baseline_history or not edited_history:
            lines.append("  Evidence comparison requires a history fingerprint from both fits.")
        elif baseline_history != edited_history:
            lines.append("  Evidence comparison skipped because the behavioral histories differ.")
        else:
            for key in ("log_likelihood", "log_evidence"):
                lines.append("  {} {} -> {}".format(key, *_pair(before[key], after[key])))
            difference = after["log_evidence"] - before["log_evidence"]
            if difference == 0:
                verdict = "tie"
            else:
                verdict = f"favors the {'edited' if difference > 0 else 'baseline'} fit"
            lines.append(f"  log evidence, edited minus baseline: {difference:+.6g} ({verdict})")
        for label, fit in (("baseline", before), ("edited", after)):
            if not fit.get("converged", True):
                lines.append(f"  The {label} fit stopped before converging.")
    return lines


def compare_runs(baseline, edited, *, scenario=None, fields=(), limit=12):
    """Return printable lines naming the model lines, summary cells and trace fields that differ."""
    baseline, edited = Path(baseline), Path(edited)
    if (baseline / "fits.json").is_file() and (edited / "fits.json").is_file():
        if scenario is not None or fields:
            raise ValueError("--scenario and --field apply to scenario runs, not to fits.")
        return _fit_changes(baseline, edited)
    before, after = _scenarios(baseline, "baseline"), _scenarios(edited, "edited run")
    shared = sorted(set(before) & set(after))
    if scenario is not None:
        if scenario not in shared:
            raise ValueError(
                f"Both runs must contain scenario {scenario!r}. "
                f"Shared scenarios: {', '.join(shared) or 'none'}."
            )
        shared = [scenario]
    if not shared:
        raise ValueError(
            "The two runs share no scenario. The baseline holds "
            f"{', '.join(sorted(before)) or 'none'} and the edited run holds "
            f"{', '.join(sorted(after)) or 'none'}."
        )
    if fields and len(shared) > 1:
        raise ValueError("Add --scenario ID to choose the trace that --field reads.")
    lines = []
    for identifier in shared:
        old, new = before[identifier], after[identifier]
        title = new.get("title", "")
        lines.append(f"{identifier}: {title}" if title else identifier)
        if old.get("seed") != new.get("seed"):
            lines.append(
                f"  The seeds differ ({old.get('seed')} and {new.get('seed')}), so a difference "
                "below can come from the random history as well as from the model."
            )
        lines.append("Model")
        lines.extend(
            _model_changes(baseline, edited, old, new) or ["  Both runs used identical models."]
        )
        for title, relative, changes in (
            ("Summary", f"summaries/{identifier}.csv", lambda a, b: _summary_changes(a, b, limit)),
            (
                "Trace",
                f"traces/{identifier}.jsonl",
                lambda a, b: _trace_changes(a, b, fields, limit),
            ),
        ):
            lines.append(f"{title} ({relative})")
            if (baseline / relative).is_file() and (edited / relative).is_file():
                lines.extend(changes(baseline / relative, edited / relative))
            else:
                lines.append("  At least one run did not write this file.")
    return lines
