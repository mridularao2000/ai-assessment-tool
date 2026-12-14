"""One-time admin fix: reuse the questions and rubrics already generated in a
closed curriculum for the same topics in the active one.

An upload never reuses anything on its own — every entry gets an empty
Assessment row that is filled by a fresh LLM call at send-time. Copying the
content onto the new row makes send_assessment_job skip generation and send
the same questions.

You pick the closed curriculum and the topics when prompted. Nothing changes
until you confirm. It also sets defense_only on the active curriculum's two
VS Code midterms: the v8 file says "defense_only", which the parser did not
read at upload time.

Run from the repo root (Render Shell):

    python3 scripts/carry_over_reused_content.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.database import SessionLocal
from app.models.assessment import Assessment, AssessmentStatus
from app.models.curriculum import Curriculum
from app.models.curriculum_upload import CurriculumUpload

DEFENSE_ONLY_TOPICS = [
    "VS Code Extension — Phases 1-3 (Parsing, Navigation, Generation)",
    "VS Code Extension Phase 4 — Synchronization Systems (CAPSTONE)",
]

PART2_FIELDS = ("part2_text", "part2_rubric")
CONTENT_FIELDS = ("assessment_text", "rubric", "part1_text", "part1_rubric", *PART2_FIELDS)


def _has_content(assessment: Assessment, topic: str) -> bool:
    if topic in DEFENSE_ONLY_TOPICS:
        return assessment.part2_text is not None
    return assessment.content_generated


def _latest_generated(entry: Curriculum):
    for a in sorted(entry.assessments, key=lambda a: a.attempt_number, reverse=True):
        if _has_content(a, entry.topic):
            return a
    return None


def source_topics(source: CurriculumUpload) -> list[str]:
    """Topics of this curriculum that have generated content to copy."""
    entries = sorted(source.entries, key=lambda e: e.target_completion_date)
    return [e.topic for e in entries if _latest_generated(e) is not None]


def carry_over(db, source: CurriculumUpload, target: CurriculumUpload, topics, apply=False):
    """Copy content for `topics` from source onto the same topics in target.

    Return (report lines, ids of target assessments holding copied content
    that have not been sent yet)."""
    lines, unsent = [], []
    old_entries = {(e.topic, e.entry_type): e for e in source.entries}
    new_entries = {e.topic: e for e in target.entries}

    for topic in DEFENSE_ONLY_TOPICS:
        entry = new_entries.get(topic)
        if entry is None or any(a.submission is not None for a in entry.assessments):
            continue
        detail = entry.midterm_detail
        if not detail.defense_only:
            detail.defense_only = True
            detail.part1_max_marks = 0.0
            detail.part2_max_marks = entry.max_marks
            lines.append(f"FIX   {topic}: set to project defence only")

    for topic in topics:
        entry = new_entries.get(topic)
        if entry is None or not entry.assessments:
            lines.append(f"SKIP  {topic}: not scheduled in the active curriculum")
            continue
        new = max(entry.assessments, key=lambda a: a.attempt_number)
        if new.submission is not None or new.status not in (
            AssessmentStatus.scheduled, AssessmentStatus.needs_manual_diagnosis
        ):
            lines.append(f"SKIP  {topic}: already {new.status.value}, left alone")
            continue

        old_entry = old_entries.get((topic, entry.entry_type))
        old = _latest_generated(old_entry) if old_entry else None
        if new.content_generated:
            lines.append(f"HAS   {topic}: content already present")
        elif old is None:
            lines.append(f"NONE  {topic}: nothing to copy from the curriculum you picked")
            continue
        else:
            fields = PART2_FIELDS if topic in DEFENSE_ONLY_TOPICS else CONTENT_FIELDS
            for field in fields:
                setattr(new, field, getattr(old, field))
            new.duration_minutes = old.duration_minutes
            new.generation_prompt_id = old.generation_prompt_id
            lines.append(f"COPY  {topic}: sends {new.scheduled_at:%Y-%m-%d}")
        unsent.append(new.id)

    if apply:
        db.commit()
    else:
        db.rollback()
    return lines, unsent


def _describe(upload: CurriculumUpload) -> str:
    return f"{upload.source_filename}, uploaded {upload.uploaded_at:%Y-%m-%d} ({upload.id})"


def _pick(title: str, labels: list[str], many: bool = False) -> list[int]:
    print(f"\n{title}")
    for i, label in enumerate(labels, 1):
        print(f"  {i}. {label}")
    hint = "numbers separated by commas, or 'all'" if many else "number"
    while True:
        answer = input(f"Enter {hint}: ").strip().lower()
        if many and answer == "all":
            return list(range(len(labels)))
        try:
            chosen = [int(part) - 1 for part in answer.split(",")]
        except ValueError:
            chosen = []
        if chosen and all(0 <= i < len(labels) for i in chosen) and (many or len(chosen) == 1):
            return list(dict.fromkeys(chosen))
        print("Not a valid choice.")


def _yes(question: str) -> bool:
    return input(f"{question} [y/N]: ").strip().lower() == "y"


def main() -> None:
    db = SessionLocal()
    try:
        uploads = db.query(CurriculumUpload).order_by(CurriculumUpload.uploaded_at.desc()).all()
        closed = [u for u in uploads if u.closed_at is not None]
        active = [u for u in uploads if u.closed_at is None]
        if not closed or not active:
            raise SystemExit("Need at least one closed and one active curriculum.")

        source = closed[_pick("Copy FROM which closed curriculum?", [_describe(u) for u in closed])[0]]
        if len(active) == 1:
            target = active[0]
        else:
            target = active[_pick("Apply TO which active curriculum?", [_describe(u) for u in active])[0]]
        print(f"\nApplying to: {_describe(target)}")

        available = source_topics(source)
        if not available:
            raise SystemExit("That curriculum has no generated content.")
        topics = [available[i] for i in _pick("Which topics?", available, many=True)]

        lines, _ = carry_over(db, source, target, topics, apply=False)
        print("\nPreview:")
        print("\n".join(lines))
        if not _yes("\nApply these changes?"):
            print("Nothing changed.")
            return
        _, unsent = carry_over(db, source, target, topics, apply=True)
        print("Applied.")
    finally:
        db.close()

    if unsent and _yes(
        f"Email and open these {len(unsent)} assessment(s) now? "
        "Otherwise each goes out on its date above"
    ):
        from app.jobs.send_assessment_job import send_assessment_job

        # The send job claims the row, so the originally scheduled send
        # becomes a no-op; due_date and the expiry job stay as they were.
        for assessment_id in unsent:
            send_assessment_job(assessment_id)
            print(f"SENT  {assessment_id}")


if __name__ == "__main__":
    main()
