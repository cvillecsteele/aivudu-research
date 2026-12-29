"""Checks for the workspace assembler. Run from this repository's root."""

from pathlib import Path

import prepare


def test_toolkit_uses_the_github_clone_name(tmp_path):
    (tmp_path / "aivudu").mkdir()
    assert prepare.toolkit(tmp_path) == tmp_path / "aivudu"


def test_toolkit_prefers_the_explicit_sibling_name(tmp_path):
    (tmp_path / "aivudu").mkdir()
    (tmp_path / "aivudu-toolkit").mkdir()
    assert prepare.toolkit(tmp_path) == tmp_path / "aivudu-toolkit"


def test_public_links_become_local_paths():
    text = (
        b"[a](https://github.com/cvillecsteele/aivudu/blob/main/docs/api.md#x) "
        b"[b](https://github.com/cvillecsteele/aivudu-archive/tree/main/docs/latch-results) "
        b"[c](https://github.com/cvillecsteele/aivudu/issues)"
    )
    assert prepare.local_links(text, Path("docs/latch.md")) == (
        b"[a](api.md#x) [b](latch-results) [c](https://github.com/cvillecsteele/aivudu/issues)"
    )
