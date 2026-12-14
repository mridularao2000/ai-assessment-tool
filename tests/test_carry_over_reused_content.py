"""scripts/carry_over_reused_content.py — reuse content from a closed upload."""
from datetime import date, timedelta

from app.models._utils import utcnow
from app.models.assessment import Assessment
from app.models.curriculum_upload import CurriculumUpload
from app.services.curriculum_upload_service import CurriculumUploadService
from app.services.scheduler_service import SchedulerService
from scripts.carry_over_reused_content import DEFENSE_ONLY_TOPICS, carry_over, source_topics
from tests.conftest import FakeScheduler, NoopEmailAdapter

_FUTURE = (date.today() + timedelta(days=30)).isoformat()


def _upload(db):
    service = CurriculumUploadService(db, NoopEmailAdapter(), SchedulerService(db, FakeScheduler()))
    return service.ingest({"topics": [
        {"topic": "CSS Depth", "type": "assessment", "chapter": "Ch2",
         "resources": ["https://example.com"], "completion_date": _FUTURE, "max_marks": 100},
        {"topic": DEFENSE_ONLY_TOPICS[0], "type": "midterm", "chapter": "M2",
         "resources": {"known_now": ["x"], "pending_completion": ["repo URL"]},
         "completion_date": _FUTURE, "max_marks": 100, "defense_only": True},
    ]}, "seed.json")


def _assessment(upload, topic) -> Assessment:
    return next(e for e in upload.entries if e.topic == topic).assessments[0]


def test_copies_content_from_closed_upload(db):
    old = _upload(db)
    source = _assessment(old, "CSS Depth")
    source.part1_text, source.part2_text, source.part2_rubric = "[mcqs]", "brief", "rubric"
    old.closed_at = utcnow()
    db.commit()
    new = _upload(db)

    assert source_topics(old) == ["CSS Depth"]

    carry_over(db, old, new, ["CSS Depth"], apply=False)
    target = _assessment(new, "CSS Depth")
    assert target.part1_text is None

    _, unsent = carry_over(db, old, new, ["CSS Depth"], apply=True)
    assert (target.part1_text, target.part2_text, target.part2_rubric) == ("[mcqs]", "brief", "rubric")
    assert unsent == [target.id]


def test_upload_reads_defense_only_key(db):
    upload = _upload(db)
    entry = next(e for e in upload.entries if e.topic == DEFENSE_ONLY_TOPICS[0])
    assert entry.midterm_detail.defense_only
    assert entry.midterm_detail.part2_max_marks == 100
    assert db.query(CurriculumUpload).count() == 1
