"""Dataset location, pairing and output paths in spotify_agent.data.

Every test redirects the module's data directories to tmp_path, so nothing
is written under the repository's data/ folder and no download happens.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import spotify_agent.data as data

COLUMNS = [
    "tweet_id",
    "author_id",
    "inbound",
    "created_at",
    "text",
    "response_tweet_id",
    "in_response_to_tweet_id",
]


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    raw, processed, sample = tmp_path / "raw", tmp_path / "processed", tmp_path / "sample"
    for path in (raw, processed, sample):
        path.mkdir()
    monkeypatch.setattr(data, "RAW_DIR", raw)
    monkeypatch.setattr(data, "PROCESSED_DIR", processed)
    monkeypatch.setattr(data, "SAMPLE_DIR", sample)
    monkeypatch.setattr(data, "ensure_dirs", lambda: None)
    monkeypatch.delenv("TWCS_CSV_PATH", raising=False)
    return raw, processed, sample


def tweet(tweet_id, author, inbound, text, created="Tue Oct 31 22:10:47 +0000 2017", parent=None):
    return {
        "tweet_id": tweet_id,
        "author_id": author,
        "inbound": inbound,
        "created_at": created,
        "text": text,
        "response_tweet_id": None,
        "in_response_to_tweet_id": parent,
    }


def frame(rows):
    return pd.DataFrame(rows, columns=COLUMNS).astype(object)


class FakeKaggle:
    def __init__(self, root):
        self.root = root
        self.calls = []

    def dataset_download(self, name):
        self.calls.append(name)
        return str(self.root)


# find_twcs_csv


def test_explicit_path_wins_and_must_exist(dirs, tmp_path, monkeypatch):
    explicit = tmp_path / "mine.csv"
    explicit.write_text("x")
    monkeypatch.setenv("TWCS_CSV_PATH", str(tmp_path / "other.csv"))
    assert data.find_twcs_csv(str(explicit)) == explicit
    with pytest.raises(FileNotFoundError):
        data.find_twcs_csv(str(tmp_path / "missing.csv"))


def test_env_path_used_when_present_else_falls_back_to_cache(dirs, tmp_path, monkeypatch):
    raw, _, _ = dirs
    env_csv = tmp_path / "env.csv"
    env_csv.write_text("x")
    monkeypatch.setenv("TWCS_CSV_PATH", str(env_csv))
    assert data.find_twcs_csv() == env_csv

    cached = raw / "nested" / "twcs.csv"
    cached.parent.mkdir()
    cached.write_text("x")
    monkeypatch.setenv("TWCS_CSV_PATH", str(tmp_path / "gone.csv"))
    assert data.find_twcs_csv() == cached


def test_without_cache_or_kagglehub_explains_what_is_missing(dirs, monkeypatch):
    monkeypatch.setattr(data, "kagglehub", None)
    with pytest.raises(RuntimeError, match="TWCS_CSV_PATH"):
        data.find_twcs_csv()


def test_kaggle_download_is_linked_into_raw(dirs, tmp_path, monkeypatch):
    raw, _, _ = dirs
    download = tmp_path / "kaggle" / "v1"
    download.mkdir(parents=True)
    (download / "twcs.csv").write_text("tweet_id\n1\n")
    fake = FakeKaggle(download.parent)
    monkeypatch.setattr(data, "kagglehub", fake)

    dest = data.find_twcs_csv()

    assert dest == raw / "twcs.csv"
    assert dest.read_text() == "tweet_id\n1\n"
    assert fake.calls == ["thoughtvector/customer-support-on-twitter"]


def test_kaggle_download_copies_when_symlink_fails(dirs, tmp_path, monkeypatch):
    raw, _, _ = dirs
    download = tmp_path / "kaggle"
    download.mkdir()
    (download / "twcs.csv").write_text("copied")
    monkeypatch.setattr(data, "kagglehub", FakeKaggle(download))

    def no_symlink(self, target):
        raise OSError("symlinks disabled")

    monkeypatch.setattr(Path, "symlink_to", no_symlink)
    dest = data.find_twcs_csv()
    assert not dest.is_symlink()
    assert dest.read_text() == "copied"


def test_kaggle_download_without_twcs_is_an_error(dirs, tmp_path, monkeypatch):
    empty = tmp_path / "kaggle"
    empty.mkdir()
    monkeypatch.setattr(data, "kagglehub", FakeKaggle(empty))
    with pytest.raises(FileNotFoundError, match="twcs.csv not found"):
        data.find_twcs_csv()


# load_twcs


def test_load_twcs_reads_only_the_needed_columns_as_strings(tmp_path):
    csv = tmp_path / "twcs.csv"
    rows = frame([tweet("1", "u1", True, "hello there spotify")])
    rows["extra"] = "ignored"
    rows.to_csv(csv, index=False)
    loaded = data.load_twcs(csv)
    assert list(loaded.columns) == COLUMNS
    assert loaded.loc[0, "tweet_id"] == "1"
    assert loaded.loc[0, "inbound"] == "True"
    assert list(data.load_twcs(csv, usecols=["tweet_id", "text"]).columns) == ["tweet_id", "text"]


# build_spotify_pairs


def test_missing_brand_is_an_error():
    with pytest.raises(ValueError, match="brand=SpotifyCares"):
        data.build_spotify_pairs(frame([tweet("1", "u1", True, "my playlist vanished")]))


def test_pairs_keep_the_earliest_reply_and_drop_short_or_orphan_rows():
    twcs = frame([
        tweet("1", "u1", "True", "my playlist vanished today"),
        tweet("2", "SpotifyCares", "False", "later reply text", "Tue Oct 31 23:00:00 +0000 2017", "1"),
        tweet("3", "SpotifyCares", "False", "earliest reply text", "Tue Oct 31 22:30:00 +0000 2017", "1"),
        tweet("4", "u2", "1", "short"),
        tweet("5", "SpotifyCares", "False", "reply to a short tweet", parent="4"),
        tweet("6", "SpotifyCares", "False", "reply to nothing at all", parent="999"),
        tweet("7", "SpotifyCares", "False", "reply with a blank parent", parent="  "),
        tweet("8", "OtherBrand", "False", "another brand replying", parent="1"),
    ])
    pairs = data.build_spotify_pairs(twcs)
    assert len(pairs) == 1
    row = pairs.iloc[0]
    assert row["customer_tweet_id"] == "1"
    assert row["brand_tweet_id"] == "3"
    assert row["brand_reply_text"] == "earliest reply text"
    assert row["pair_id"] == "sp_00000"


def test_sampling_is_seeded_and_ids_are_renumbered():
    rows = []
    for i in range(10):
        rows.append(tweet(str(100 + i), f"u{i}", "true", f"customer message number {i}"))
        rows.append(tweet(str(200 + i), "SpotifyCares", "false", f"brand reply number {i}", parent=str(100 + i)))
    twcs = frame(rows)
    first = data.build_spotify_pairs(twcs, max_pairs=4, seed=7)
    again = data.build_spotify_pairs(twcs, max_pairs=4, seed=7)
    assert list(first["pair_id"]) == ["sp_00000", "sp_00001", "sp_00002", "sp_00003"]
    assert list(first["customer_tweet_id"]) == list(again["customer_tweet_id"])
    assert len(data.build_spotify_pairs(twcs, max_pairs=50)) == 10


def test_reply_times_parse_with_the_twcs_format_without_warnings():
    import warnings

    twcs = frame([
        tweet("1", "u1", "True", "my playlist vanished today"),
        tweet("2", "SpotifyCares", "False", "next day reply text", "Wed Nov 01 09:00:00 +0000 2017", "1"),
        tweet("3", "SpotifyCares", "False", "same night reply text", "Tue Oct 31 23:59:00 +0000 2017", "1"),
    ])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pairs = data.build_spotify_pairs(twcs)
    assert list(pairs["brand_tweet_id"]) == ["3"]


# outputs


def test_prepare_dataset_writes_pairs_and_sample(dirs, tmp_path):
    _, processed, sample = dirs
    rows = []
    for i in range(3):
        rows.append(tweet(str(10 + i), f"u{i}", "True", f"customer question {i}"))
        rows.append(tweet(str(20 + i), "SpotifyCares", "False", f"brand answer {i}", parent=str(10 + i)))
    source = tmp_path / "twcs.csv"
    frame(rows).to_csv(source, index=False)

    pairs = data.prepare_dataset(twcs_path=str(source))

    assert len(pairs) == 3
    written = pd.read_csv(processed / "spotify_pairs.csv", dtype=str)
    assert list(written["pair_id"]) == ["sp_00000", "sp_00001", "sp_00002"]
    assert len(pd.read_csv(sample / "sample_spotify.csv")) == 3


def test_save_pairs_still_writes_csv_without_a_parquet_engine(dirs, monkeypatch):
    _, processed, _ = dirs

    def no_engine(self, *args, **kwargs):
        raise ImportError("no pyarrow")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", no_engine)
    path = data.save_pairs(pd.DataFrame({"pair_id": ["sp_00000"]}))
    assert path == processed / "spotify_pairs.csv"
    assert path.exists()


def test_write_sample_csv_limits_rows(dirs):
    _, _, sample = dirs
    path = data.write_sample_csv(pd.DataFrame({"n": range(50)}), n=5)
    assert path == sample / "sample_spotify.csv"
    assert len(pd.read_csv(path)) == 5
