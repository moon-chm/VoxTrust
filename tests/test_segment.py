import pytest

from voxtrust.segment import _final_checkpoint


@pytest.mark.parametrize("suffix", [".safetensors", ".pth"])
def test_only_a_finished_training_is_used(tmp_path, suffix):
    fold = tmp_path / "fold_0"
    fold.mkdir()
    (fold / f"checkpoint_best{suffix}").write_bytes(b"x")
    with pytest.raises(FileNotFoundError):
        _final_checkpoint(tmp_path, 0)
    (fold / f"checkpoint_final{suffix}").write_bytes(b"x")
    assert _final_checkpoint(tmp_path, 0).suffix == suffix
