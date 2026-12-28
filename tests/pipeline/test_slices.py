import pytest

from padel_analysis.pipeline.slices import OtherRun, SliceStore, sha256_of, slice_ranges


def test_the_slices_cover_the_range_once():
    assert slice_ranges(10, 25, 10) == [(10, 10), (20, 10), (30, 5)]


def test_a_slice_is_only_read_back_by_the_same_run(tmp_path):
    store = SliceStore(tmp_path, {"video": "a", "frames": 10})
    store.open()
    store.save(0, {"frames": {}})
    assert store.load(0) == {"frames": {}} and store.load(10) is None
    assert SliceStore(tmp_path, {"video": "b", "frames": 10}).load(0) is None


def test_another_run_is_refused_by_the_name_of_what_changed(tmp_path):
    store = SliceStore(tmp_path, {"video": "a", "frames": 10})
    store.open()
    store.save(0, {})
    other = SliceStore(tmp_path, {"video": "b", "frames": 10})
    with pytest.raises(OtherRun, match="another video;"):
        other.open()
    assert store.load(0) == {}
    other.open(restart=True)
    assert store.load(0) is None
    other.open()


def test_a_damaged_slice_counts_as_missing(tmp_path):
    store = SliceStore(tmp_path, {"video": "a"})
    store.open()
    store.save(0, {})
    store.path(0).write_bytes(store.path(0).read_bytes()[:-5])
    assert store.load(0) is None


def test_slices_without_their_state_are_refused(tmp_path):
    store = SliceStore(tmp_path, {"video": "a"})
    store.save(0, {})
    with pytest.raises(OtherRun):
        store.open()


def test_two_runs_cannot_share_a_folder(tmp_path):
    store = SliceStore(tmp_path, {})
    with store.locked(), pytest.raises(OtherRun, match="another run"), store.locked():
        pass
    with store.locked():
        pass


def test_the_digest_is_that_of_the_content(tmp_path):
    (tmp_path / "f").write_bytes(b"abc")
    assert sha256_of(tmp_path / "f").startswith("ba7816bf")
