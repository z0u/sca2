"""``mini gc --caches``: sweep the weave and warm caches by last use.

Both caches hold copies that can be rebuilt, so age is the signal here (unlike the memo and CAS sweeps). The contract:

- a cache hit moves the file's mtime forward, so an entry still in use is never idle;
- the sweep deletes only files past the idle window, and only under the cache dirs;
- it removes the per-record asset dirs it empties, and no other directory.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pytest

from mini.__main__ import cmd_gc
from mini.gc import apply_cache_gc, plan_cache_gc
from mini.hf_store import HFStore
from mini.lit import memo, set_cache_dir
from mini.reports import Publisher, current_publisher, use_publisher
from mini.store import LocalStore, mark_used

DAY = 86400.0


def _age(p: Path, days: float) -> None:
    t = time.time() - days * DAY
    os.utime(p, (t, t))


def _write(p: Path, data: bytes = b"x", days: float = 0) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    _age(p, days)
    return p


class TestMarkUsed:
    def test_refreshes_an_old_file(self, tmp_path):
        p = _write(tmp_path / "f", days=10)
        mark_used(p)
        assert time.time() - p.stat().st_mtime < 60

    def test_leaves_a_recent_file_alone(self, tmp_path):
        p = _write(tmp_path / "f")
        t = time.time() - 60
        os.utime(p, (t, t))
        mark_used(p)
        assert p.stat().st_mtime == pytest.approx(t)

    def test_a_missing_file_is_not_an_error(self, tmp_path):
        mark_used(tmp_path / "absent")


class TestPlan:
    def test_only_idle_files_under_the_cache_dirs(self, tmp_path):
        old = _write(tmp_path / "lit-cache" / "a.pkl", b"old", days=40)
        _write(tmp_path / "lit-cache" / "b.pkl", days=5)
        old_blob = _write(tmp_path / "store-cache" / "hf" / "b" / "cas" / "ab" / "abc", b"blob", days=31)
        _write(tmp_path / "other" / "c", days=100)  # not a cache dir
        plan = plan_cache_gc(tmp_path, idle=30 * DAY)
        assert sorted(p for p, _ in plan.idle) == sorted([old, old_blob])
        assert plan.size == 7
        assert plan.total_files == {"lit-cache": 2, "store-cache": 1}
        assert plan.idle_size == {"lit-cache": 3, "store-cache": 4}

    def test_missing_cache_dirs_plan_nothing(self, tmp_path):
        plan = plan_cache_gc(tmp_path, idle=DAY)
        assert plan.idle == [] and plan.total_files == {"lit-cache": 0, "store-cache": 0}

    def test_apply_removes_emptied_asset_dirs_only(self, tmp_path):
        _write(tmp_path / "lit-cache" / "assets" / "k-ev1" / "fig.png", days=40)
        _write(tmp_path / "lit-cache" / "assets" / "k-ev2" / "fig.png", days=1)
        _write(tmp_path / "store-cache" / "hf" / "b" / "cas" / "ab" / "abc", days=40)
        apply_cache_gc(tmp_path, plan_cache_gc(tmp_path, idle=30 * DAY))
        assert not (tmp_path / "lit-cache" / "assets" / "k-ev1").exists()
        assert (tmp_path / "lit-cache" / "assets" / "k-ev2" / "fig.png").exists()
        assert (tmp_path / "store-cache" / "hf" / "b" / "cas" / "ab").is_dir()  # fan-out dirs stay


class TestHitsMarkUse:
    def test_a_lit_memo_hit_refreshes_the_record_and_its_assets(self, tmp_path):
        cache = tmp_path / "lit-cache"
        set_cache_dir(cache)
        use_publisher(Publisher(asset_dir=tmp_path / "_assets"))
        try:

            @memo
            def h():
                p = current_publisher()
                assert p is not None
                return p.asset_url(b"png", name="fig.png")

            h()
            files = [p for p in cache.rglob("*") if p.is_file()]
            assert len(files) == 2  # the record and the asset copy
            for p in files:
                _age(p, 40)
            set_cache_dir(cache)  # a fresh process: only the disk tier
            h()
        finally:
            use_publisher(None)
            set_cache_dir(None)
        assert plan_cache_gc(tmp_path, idle=30 * DAY).idle == []

    def test_a_warm_cache_hit_refreshes_the_blob(self, tmp_path):
        cache = LocalStore(tmp_path / "store-cache" / "hf" / "b")
        store = HFStore("ns/bucket", cache=cache)
        blob = _write(cache._blob_path("ab" * 32), b"bytes", days=40)
        store._pull_blobs(["ab" * 32])  # a hit: no network
        assert time.time() - blob.stat().st_mtime < 60


def test_cli_dry_run_then_apply(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MINI_CACHE_DIR", str(tmp_path))
    old = _write(tmp_path / "store-cache" / "x", days=40)

    def args(**kw):
        return argparse.Namespace(
            **({"name": None, "store": False, "caches": True, "idle": "30d", "apply": False} | kw)
        )

    cmd_gc(args())
    assert old.exists() and "dry run" in capsys.readouterr().out
    cmd_gc(args(apply=True))
    assert not old.exists() and "reclaimed" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cmd_gc(args(store=True))
