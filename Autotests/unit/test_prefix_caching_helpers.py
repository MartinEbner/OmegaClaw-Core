"""In-process unit tests for the prefixCaching history-split helpers in
src/helper.py (_history_anchor / history_archive / history_recent).

No container, no network, no token — the module is loaded by file path
(same in-process pattern as mock_websocket/test_wschat_unit.py), so these
are CI-eligible alongside test_comm / test_llm / test_rpc.

Covers the contract the cache-friendly prompt layout relies on:
  - the archive is byte-stable across appends until the file grows past
    the next prefixBlock boundary (this is what makes it reusable as a
    cached prompt prefix);
  - archive + recent are contiguous (no gap, no overlap) and together
    never exceed maxHistory — the model never sees more history than the
    flag-off tail;
  - the anchor is deterministic and lands just after a newline (line
    start), including at exact block boundaries;
  - edge cases: file smaller than one block, file exactly on a boundary,
    empty file, missing file, block >= maxHistory;
  - failure path: unreadable path degrades to empty strings with a
    greppable [PREFIX_CACHE] warning; a merely missing file stays silent;
  - the is_true truthiness bridge the flag-gated getContext relies on
    (command-line booleans bypass the parser's True->true normalization,
    so MeTTa-side boolean tests never see them as true; the flag is
    normalized through a py-call bridge instead).

All test content is ASCII so byte offsets and string lengths coincide.
"""
import importlib.util
import logging
import os
import sys

import pytest

# helper.py imports src.logger, so the repo root must be importable even when
# pytest is invoked from Autotests/ (as CI does with @run_mandatory).
REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

MODULE_PATH = os.path.join(REPO_ROOT, "src", "helper.py")

BLOCK = 100
MAX_HISTORY = 300


@pytest.fixture()
def helper():
    spec = importlib.util.spec_from_file_location("helper_under_test", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _append(path, text):
    with open(path, "ab") as f:
        f.write(text.encode("utf-8"))


def _line(i):
    # Deterministic, newline-terminated, variable-length records like
    # appendToHistory produces.
    return '("2026-07-17 12:00:%02d")\nresponse %d %s\n' % (i % 60, i, "x" * (i % 17))


def _anchor(helper, path, block):
    with open(path, "rb") as f:
        size = f.seek(0, os.SEEK_END)
        return helper._history_anchor(f, size, block)


def _prefix_cache_warnings(caplog):
    return [r for r in caplog.records if "[PREFIX_CACHE]" in r.getMessage()]


def test_empty_and_missing_file(helper, caplog, tmp_path):
    caplog.set_level(logging.WARNING)
    missing = str(tmp_path / "nope.metta")
    assert helper.history_archive(MAX_HISTORY, BLOCK, missing) == ""
    assert helper.history_recent(MAX_HISTORY, BLOCK, missing) == ""
    empty = tmp_path / "empty.metta"
    empty.write_bytes(b"")
    assert helper.history_archive(MAX_HISTORY, BLOCK, str(empty)) == ""
    assert helper.history_recent(MAX_HISTORY, BLOCK, str(empty)) == ""
    # a missing history file is legitimate before the first append: no noise
    assert _prefix_cache_warnings(caplog) == []


def test_is_true_truthiness_bridge(helper):
    # Configured flags arrive as strings (cmdline/env, possibly quoted) or
    # native bools/ints (config.yaml) via config.config_get_by_key.
    for v in ("True", "true", "TRUE", "1", 1, True, "yes", "on", ' "True" '):
        assert helper.is_true(v) == 1, repr(v)
    for v in ("False", "false", "0", 0, False, "", "no", "off", None, "(empty)"):
        assert helper.is_true(v) == 0, repr(v)


def test_unreadable_path_warns_and_returns_empty(helper, caplog, tmp_path):
    # A directory raises an OSError that is not FileNotFoundError — the
    # helpers must degrade to empty strings but leave a greppable warning.
    caplog.set_level(logging.WARNING)
    dirpath = str(tmp_path)
    assert helper.history_archive(MAX_HISTORY, BLOCK, dirpath) == ""
    assert helper.history_recent(MAX_HISTORY, BLOCK, dirpath) == ""
    assert len(_prefix_cache_warnings(caplog)) == 2


def test_file_smaller_than_one_block(helper, tmp_path):
    path = str(tmp_path / "history.metta")
    _append(path, "short line\n")
    assert helper.history_archive(MAX_HISTORY, BLOCK, path) == ""
    assert helper.history_recent(MAX_HISTORY, BLOCK, path) == "short line\n"


def test_anchor_lands_after_newline(helper, tmp_path):
    path = str(tmp_path / "history.metta")
    i = 0
    while not os.path.exists(path) or os.path.getsize(path) <= 3 * BLOCK:
        _append(path, _line(i))
        i += 1
    anchor = _anchor(helper, path, BLOCK)
    with open(path, "rb") as f:
        data = f.read()
    assert anchor > 0
    assert data[anchor - 1 : anchor] == b"\n"


def test_anchor_deterministic_within_block(helper, tmp_path):
    # Appends that do not cross a block boundary must not move the anchor.
    path = str(tmp_path / "history.metta")
    _append(path, _line(1) * 20)  # well past the first boundary
    before = _anchor(helper, path, BLOCK)
    size = os.path.getsize(path)
    room = (BLOCK - 1) - ((size - 1) % BLOCK)  # bytes left inside this block
    if room:
        _append(path, "y" * room)
    assert os.path.getsize(path) == size + room
    assert _anchor(helper, path, BLOCK) == before


def test_anchor_stable_at_exact_boundary(helper, tmp_path):
    # A file sitting exactly on a block boundary keeps its previous anchor;
    # the anchor may only move once the file grows PAST the boundary.
    path = str(tmp_path / "history.metta")
    _append(path, _line(2) * 10)
    size = os.path.getsize(path)
    # the raw boundary must sit inside the newline-rich region for the
    # snap to be exercised (guards against future _line() edits)
    assert size % BLOCK != 0
    target = BLOCK * ((size // BLOCK) + 1)  # next exact boundary
    pad = target - size
    _append(path, "z" * (pad - 1))  # one byte short of the boundary
    before = _anchor(helper, path, BLOCK)
    _append(path, "\n")  # lands exactly ON the boundary
    assert os.path.getsize(path) % BLOCK == 0
    assert _anchor(helper, path, BLOCK) == before  # reaching != crossing
    _append(path, "after\n")  # now the file has grown PAST the boundary
    after = _anchor(helper, path, BLOCK)
    assert after > before
    with open(path, "rb") as f:
        data = f.read()
    assert data[after - 1 : after] == b"\n"


def test_archive_stable_between_boundary_crossings(helper, tmp_path):
    path = str(tmp_path / "history.metta")
    prev_idx = None
    prev_archive = None
    changes = 0
    for i in range(120):
        _append(path, _line(i))
        size = os.path.getsize(path)
        idx = (size - 1) // BLOCK
        archive = helper.history_archive(MAX_HISTORY, BLOCK, path)
        if prev_idx is not None and idx == prev_idx:
            assert archive == prev_archive  # byte-stable within a block
        elif prev_archive is not None and archive != prev_archive:
            changes += 1
        prev_idx, prev_archive = idx, archive
    assert changes > 0  # the boundary did move across the run


def test_archive_and_recent_are_contiguous_tail(helper, tmp_path):
    path = str(tmp_path / "history.metta")
    for i in range(60):
        _append(path, _line(i))
        archive = helper.history_archive(MAX_HISTORY, BLOCK, path)
        recent = helper.history_recent(MAX_HISTORY, BLOCK, path)
        combined = (archive + recent).encode("utf-8")
        data = open(path, "rb").read()
        assert combined == data[len(data) - len(combined) :]


def test_combined_never_exceeds_max_history(helper, tmp_path):
    path = str(tmp_path / "history.metta")
    for i in range(150):
        _append(path, _line(i))
        for max_history, block in (
            (MAX_HISTORY, BLOCK),
            (MAX_HISTORY, MAX_HISTORY),      # block == maxHistory: no archive room
            (MAX_HISTORY, 2 * MAX_HISTORY),  # misconfigured block > maxHistory
            (BLOCK, BLOCK),
        ):
            archive = helper.history_archive(max_history, block, path)
            recent = helper.history_recent(max_history, block, path)
            assert len(archive) + len(recent) <= max_history


def test_recent_never_exceeds_block(helper, tmp_path):
    path = str(tmp_path / "history.metta")
    for i in range(80):
        _append(path, _line(i))
        assert len(helper.history_recent(MAX_HISTORY, BLOCK, path)) <= BLOCK
