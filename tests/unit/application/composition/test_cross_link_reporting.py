"""Optional design gaps must not mask actual composition failures."""

from application.composition.cross_links import CrossLinkReport


def test_deferred_optional_link_is_visible_without_becoming_a_startup_failure():
    report = CrossLinkReport()
    report.wire("working port")
    report.defer("optional port", "no compatible contract")
    assert report.wired == ["working port"]
    assert report.deferred == [("optional port", "no compatible contract")]
    assert report.skipped == []

    report.skip("required port", "connection raised")
    assert report.skipped == [("required port", "connection raised")]
    assert len(report.deferred) == 1
