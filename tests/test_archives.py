from __future__ import annotations

import hashlib
import io
import shutil
import tarfile
from pathlib import Path

import pytest
import yaml

from gfm_agb.config import ConfigError, repo_root
from gfm_agb.data import DataError
from gfm_agb.data.archives import (
    MARKER,
    Archive,
    downloaded_path,
    extracted_dir,
    fetch,
    is_extracted,
    load_data_config,
)
from gfm_agb.data.consistency import check_directory, check_tar, compare
from gfm_agb.data.splits import tile_ids

SET = "train-1"


def make_tar(path: Path, members: dict[str, bytes]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def label_members(ids: list[str], folder: str = "labels") -> dict[str, bytes]:
    return {f"{folder}/{i}_agbm.tif": i.encode() for i in ids}


def label_archive(sha256: str | None = None) -> Archive:
    return Archive("labels_train_1.tar.gz", SET, "agb", sha256)


def no_log(message: str) -> None:
    pass


def test_data_config() -> None:
    config = load_data_config()
    assert len(config.archives) == 12
    assert all(a.sha256 is not None for a in config.archives)
    assert config.zenodo_record == 24939263
    names = [a.name for a in config.select(["test"])]
    assert names == ["s1_test.tar.gz", "labels_test.tar.gz"]
    assert [a.name for a in config.select(["val", "test"], labels_only=True)] == [
        "labels_val.tar.gz",
        "labels_test.tar.gz",
    ]
    assert len(config.select(["all"])) == 12


def test_data_config_rejects_missing_archive(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    data = yaml.safe_load((repo_root() / "configs" / "data.yaml").read_text(encoding="utf-8"))
    del data["archives"]["labels_val.tar.gz"]
    (tmp_path / "configs" / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigError, match="exactly one s1 and one agb"):
        load_data_config(tmp_path)


def test_fetch_from_source(tmp_path: Path) -> None:
    ids = tile_ids(SET)
    source = tmp_path / "source"
    sha = make_tar(source / "labels_train_1.tar.gz", label_members(ids))
    data_dir = tmp_path / "data"

    target = fetch(label_archive(sha), data_dir, source=source, log=no_log)

    assert target == extracted_dir(label_archive(), data_dir)
    assert (target / MARKER).read_text(encoding="utf-8").strip() == sha
    assert (source / "labels_train_1.tar.gz").is_file()  # source archives are never removed
    report = check_directory(label_archive(), data_dir)
    assert report.ok and report.found == len(ids)
    assert report.top_level == ["labels"]


def test_fetch_skips_extracted_archive(tmp_path: Path) -> None:
    source = tmp_path / "source"
    make_tar(source / "labels_train_1.tar.gz", label_members(tile_ids(SET)))
    data_dir = tmp_path / "data"
    fetch(label_archive(), data_dir, source=source, log=no_log)
    shutil.rmtree(source)
    messages: list[str] = []
    fetch(label_archive(), data_dir, source=source, log=messages.append)
    assert messages == ["labels_train_1.tar.gz: already extracted"]


def test_checksum_mismatch(tmp_path: Path) -> None:
    source = tmp_path / "source"
    make_tar(source / "labels_train_1.tar.gz", label_members(tile_ids(SET)))
    data_dir = tmp_path / "data"
    with pytest.raises(DataError, match="SHA-256 mismatch"):
        fetch(label_archive("0" * 64), data_dir, source=source, log=no_log)
    assert not is_extracted(label_archive(), data_dir)
    assert (source / "labels_train_1.tar.gz").is_file()


def test_fetch_without_record_or_source(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="not published on Zenodo yet"):
        fetch(label_archive(), tmp_path, log=no_log)


def test_zenodo_download_address(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    requested: list[str] = []

    def fake_download(url: str, path: Path, log) -> None:
        requested.append(url)
        raise DataError("stop")

    monkeypatch.setattr("gfm_agb.data.archives.download", fake_download)
    with pytest.raises(DataError, match="stop"):
        fetch(label_archive(), tmp_path, record=24939263, log=no_log)
    assert requested == ["https://zenodo.org/api/records/24939263/files/labels_train_1.tar.gz/content"]


def test_download_and_remove_archive(tmp_path: Path) -> None:
    remote = tmp_path / "remote"
    sha = make_tar(remote / "labels_train_1.tar.gz", label_members(tile_ids(SET)))
    data_dir = tmp_path / "data"
    url = remote.resolve().as_uri() + "/{name}"
    fetch(label_archive(sha), data_dir, record=1, url_template=url, log=no_log)
    assert is_extracted(label_archive(), data_dir)
    assert not downloaded_path(label_archive(), data_dir).exists()


def test_keep_archives(tmp_path: Path) -> None:
    remote = tmp_path / "remote"
    make_tar(remote / "labels_train_1.tar.gz", label_members(tile_ids(SET)))
    data_dir = tmp_path / "data"
    url = remote.resolve().as_uri() + "/{name}"
    fetch(label_archive(), data_dir, record=1, url_template=url, keep_archive=True, log=no_log)
    assert downloaded_path(label_archive(), data_dir).is_file()


def test_unsafe_member_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "source"
    make_tar(source / "labels_train_1.tar.gz", {"../outside.txt": b"x"})
    data_dir = tmp_path / "data"
    with pytest.raises(DataError, match="Could not extract"):
        fetch(label_archive(), data_dir, source=source, log=no_log)
    assert not (tmp_path / "outside.txt").exists()
    assert not extracted_dir(label_archive(), data_dir).exists()


def test_report_lists_missing_and_unexpected_tiles() -> None:
    ids = tile_ids(SET)
    names = [f"{i}_agbm.tif" for i in ids[1:]] + ["ffffffff_agbm.tif", "readme.txt"]
    report = compare("x", names, "agb", ids)
    assert not report.ok
    assert report.missing == [ids[0]]
    assert report.unexpected == ["ffffffff"]
    assert report.other_files == ["readme.txt"]
    assert report.top_level == []


def test_s1_files_of_other_months_are_not_counted() -> None:
    ids = tile_ids(SET)
    names = [f"s1/{i}_S1_10.tif" for i in ids] + [f"s1/{ids[0]}_S1_09.tif"]
    report = compare("x", names, "s1", ids)
    assert report.ok
    assert report.other_files == [f"s1/{ids[0]}_S1_09.tif"]


def test_check_tar_without_extraction(tmp_path: Path) -> None:
    ids = tile_ids(SET)
    path = tmp_path / "a.tar.gz"
    make_tar(path, label_members(ids, folder="./some_folder"))
    report = check_tar(path, SET, "agb")
    assert report.ok
    assert report.top_level == ["some_folder"]
