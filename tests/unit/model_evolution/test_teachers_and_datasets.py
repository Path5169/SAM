import asyncio
import pytest

from model_evolution.datasets import DatasetExample, DatasetValidator
from model_evolution.teachers import ResponseCollector, Teacher, TeacherProfile, TeacherRegistry, TeacherResponse


class FakeTeacher(Teacher):
    def __init__(self, ident, answer, fail=False): self._profile, self.answer, self.fail = TeacherProfile(ident, frozenset({"coding"})), answer, fail
    @property
    def profile(self): return self._profile
    async def generate(self, prompt, *, structured_schema=None):
        if self.fail: raise RuntimeError("offline")
        return TeacherResponse(self.profile.id, self.answer, usage={"cost": 0.0})


def test_collection_records_failure_and_disagreement():
    registry = TeacherRegistry()
    for teacher in (FakeTeacher("one", "Use a unit test."), FakeTeacher("two", "Use an integration test."), FakeTeacher("bad", "", True)):
        registry.register(teacher)
    result = asyncio.run(ResponseCollector(registry).collect("test it", capability="coding"))
    assert len(result.responses) == 3 and result.responses[2].error
    assert result.disagreement > 0 and result.quality_score < 1


def test_dataset_validator_rejects_secrets_duplicates_and_untraceable(tmp_path):
    good = DatasetExample("Explain tests", "Write a unit test.", "coding", {"source_type": "teacher", "source_id": "t1"})
    report = DatasetValidator().validate([good, good, DatasetExample("x", "api_key=secret", "x", {"source_type": "x", "source_id": "y"}), DatasetExample("x", "y", "x", {})])
    assert report.accepted == (good,) and len(report.rejected) == 3
    with pytest.raises(ValueError): DatasetValidator().write_curated_jsonl(report, tmp_path / "data.jsonl")
    digest = DatasetValidator().write_curated_jsonl(DatasetValidator().validate([good]), tmp_path / "data.jsonl")
    assert len(digest) == 64
