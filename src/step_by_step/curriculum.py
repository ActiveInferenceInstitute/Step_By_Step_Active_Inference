"""Bind the modular course to the authored chapters and runnable scenarios."""

import json
from pathlib import Path

MANUSCRIPT_SOURCE = Path("docs/manuscript")
FIELDS = {"title", "source", "chapter", "anchor", "objective", "gnn", "scenarios"}


def load_curriculum(root: Path, scenarios: dict) -> dict:
    lessons = json.loads((root / "catalog" / "lessons.json").read_text(encoding="utf-8"))
    assigned = set()
    anchors = set()
    for identifier, lesson in lessons.items():
        if lesson.keys() != FIELDS:
            raise ValueError(f"Invalid curriculum fields for {identifier}")
        if any(
            not isinstance(lesson[key], str) or not lesson[key].strip()
            for key in FIELDS - {"scenarios"}
        ):
            raise ValueError(f"Empty or invalid lesson text for {identifier}")
        chapter = root / MANUSCRIPT_SOURCE / lesson["chapter"]
        anchor = f"#{lesson['anchor']}"
        if (
            lesson["anchor"] in anchors
            or not chapter.is_file()
            or not any(
                line.startswith("# ") and f"{{{anchor} " in line
                for line in chapter.read_text(encoding="utf-8").splitlines()
            )
        ):
            raise ValueError(f"Unknown or repeated lesson heading {anchor} in {chapter.name}")
        anchors.add(lesson["anchor"])
        selected = lesson["scenarios"]
        if not selected or len(selected) != len(set(selected)) or set(selected) - scenarios.keys():
            raise ValueError(f"Invalid scenario selection for lesson {identifier}")
        assigned.update(selected)
    if assigned != scenarios.keys():
        raise ValueError(f"Scenarios outside the curriculum: {sorted(scenarios.keys() - assigned)}")
    return lessons
