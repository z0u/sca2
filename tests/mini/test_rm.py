"""``mini rm``: delete an experiment's whole memo state, dry run by default.

Where ``gc`` keeps every current record, ``rm`` removes them all, so its guards are about scope: only the named experiment, never while a task is in flight, and never a Modal Volume that may hold the artifact refs a report reads.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import modal
import pytest

from mini.__main__ import cmd_rm
from mini.memo import META_KEY
from mini.runs import RunState, experiments_root


def _rm(name: str, *, apply: bool = False, app: str | None = "local") -> None:
    cmd_rm(argparse.Namespace(name=name, app=app, apply=apply))


def test_local_dry_run_then_apply(with_superseded, capsys):
    app = with_superseded("scratch")
    with_superseded("keeper")
    scratch, keeper = experiments_root() / "scratch", experiments_root() / "keeper"

    _rm("scratch")
    out = capsys.readouterr().out
    assert "3 record(s): 3 done" in out and "dry run" in out
    assert len(app.memo_store().records()) == 3  # nothing deleted

    _rm("scratch", apply=True)
    assert "removed scratch" in capsys.readouterr().out
    assert not scratch.exists()
    assert keeper.is_dir()  # a sibling experiment is untouched

    with pytest.raises(SystemExit, match="no tasks found"):
        _rm("scratch")


def test_in_flight_task_blocks(with_superseded, capsys):
    store = with_superseded("busy").memo_store()
    key = store.records()[0]["key"]
    store.update(key, state=RunState.PENDING)

    with pytest.raises(SystemExit):
        _rm("busy", apply=True)
    assert "cancel busy" in capsys.readouterr().out
    assert (experiments_root() / "busy").is_dir()


@pytest.mark.parametrize("name", ["store", "../x", "a/b", ".."])
def test_refuses_what_is_not_an_experiment(name, tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (experiments_root() / "store" / "cas").mkdir(parents=True)  # the local artifact store, a sibling
    with pytest.raises(SystemExit, match="not"):
        _rm(name, apply=True)
    assert (experiments_root() / "store" / "cas").is_dir()


@dataclass
class _Entry:
    path: str
    size: int = 1

    @property
    def type(self):
        return SimpleNamespace(name="FILE")


def _fake_modal(monkeypatch, files: list[str]) -> list[tuple[str, str]]:
    deleted: list[tuple[str, str]] = []

    class Objects:
        def __init__(self, kind):
            self.kind = kind

        def delete(self, name, **kw):
            deleted.append((self.kind, name))

    class FakeDict:
        objects = Objects("dict")

        @staticmethod
        def from_name(name, **kw):
            return SimpleNamespace(keys=lambda: [META_KEY])

    class FakeVolume:
        objects = Objects("volume")

        @staticmethod
        def from_name(name, **kw):
            return SimpleNamespace(listdir=lambda path, recursive: [_Entry(f) for f in files])

    monkeypatch.setattr(modal, "Dict", FakeDict)
    monkeypatch.setattr(modal, "Volume", FakeVolume)
    return deleted


def test_modal_removes_dict_volume_and_stamp(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    stamp = experiments_root() / "probe" / ".app"
    stamp.parent.mkdir(parents=True)
    stamp.write_text("modal\n")
    deleted = _fake_modal(monkeypatch, ["_memo/k/result-g.pkl", "anneal/along/ckpt.pt"])

    _rm("probe", app=None)  # follows the stamp to Modal
    out = capsys.readouterr().out
    assert "control Dict mini-cp-probe" in out and "Volume probe: 2 file(s) under _memo, anneal" in out
    assert not deleted

    _rm("probe", app=None, apply=True)
    assert deleted == [("dict", "mini-cp-probe"), ("volume", "probe")]
    assert not stamp.parent.exists()


def test_modal_volume_with_refs_blocks(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    deleted = _fake_modal(monkeypatch, ["_memo/k/result-g.pkl", "store/refs/fig.json"])

    with pytest.raises(SystemExit):
        _rm("bucketless", app="modal", apply=True)
    assert "artifact ref" in capsys.readouterr().out
    assert not deleted
