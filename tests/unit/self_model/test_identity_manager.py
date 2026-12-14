from self_model.identity.identity_manager import IdentityManager


def test_default_identity_is_sam() -> None:
    manager = IdentityManager()
    identity = manager.get_identity()
    assert identity.application_name == "SAM"
    assert identity.boot_count == 0
    assert identity.application_id
    assert identity.instance_id


def test_recognize_is_case_insensitive_self_recognition() -> None:
    manager = IdentityManager(application_name="SAM")
    assert manager.recognize("sam") is True
    assert manager.recognize("  SAM  ") is True
    assert manager.recognize("not-sam") is False


def test_record_boot_increments_count_and_changes_instance_id() -> None:
    manager = IdentityManager()
    first = manager.get_identity()

    second = manager.record_boot()

    assert second.boot_count == first.boot_count + 1
    assert second.instance_id != first.instance_id
    assert second.application_id == first.application_id


def test_update_metadata_merges_without_dropping_existing_keys() -> None:
    manager = IdentityManager(metadata={"region": "local"})

    updated = manager.update_metadata("build", "0.1.0")

    assert updated.metadata["region"] == "local"
    assert updated.metadata["build"] == "0.1.0"


def test_set_version_updates_identity() -> None:
    manager = IdentityManager(version="0.1.0")

    updated = manager.set_version("0.2.0")

    assert updated.version == "0.2.0"
    assert manager.get_identity().version == "0.2.0"
