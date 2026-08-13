from pathlib import Path

from holosoma.utils.sim_utils import _asset_conversion_directory


def test_asset_conversion_directory_is_stable_and_asset_specific(tmp_path: Path) -> None:
    first = _asset_conversion_directory(tmp_path, tmp_path / "box.urdf")
    repeated = _asset_conversion_directory(tmp_path, tmp_path / "box.urdf")
    second = _asset_conversion_directory(tmp_path, tmp_path / "other/box.urdf")

    assert first == repeated
    assert first.parent == tmp_path.resolve()
    assert first.name.startswith("box-")
    assert first != second
