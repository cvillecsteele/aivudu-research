"""Assemble a new working copy of the studies. Requires Python 3.11+ and Git."""

import argparse
import hashlib
import os
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def toolkit(parent):
    # GitHub names the clone "aivudu". An explicit "aivudu-toolkit" checkout takes precedence.
    named = parent / "aivudu-toolkit"
    return named if named.exists() else parent / "aivudu"


TOOLKIT = toolkit(HERE.parent)
ARCHIVE = HERE.with_name("aivudu-archive")


def tracked(repo):
    result = subprocess.check_output(["git", "-C", repo, "ls-files", "-z"])
    return {Path(os.fsdecode(name)) for name in result.split(b"\0") if name}


def evidence():
    expected = {}
    for line in (ARCHIVE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        expected[Path(name)] = digest
    files = {p for p in tracked(ARCHIVE) if p.parts[0] == "docs"}
    if files != expected.keys():
        raise ValueError("Archive inventory differs from its manifest")
    for name in files:
        with (ARCHIVE / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected[name]:
                raise ValueError(f"Archive digest mismatch for {name}")
    return files


def local_links(data, path):
    # Research reports link to the public repositories. Point them at the assembled files.
    def replace(match):
        dest = os.path.relpath(match[1], path.parent)
        return "](" + dest

    return re.sub(
        r"\]\(https://github\.com/cvillecsteele/aivudu(?:-archive)?/(?:blob|tree)/main/([^#)\s]+)",
        replace,
        data.decode(),
    ).encode()


def assemble(output):
    if output.exists():
        raise FileExistsError(f"Choose a fresh directory. Already exists: {output}")
    files = {}
    for repo in (TOOLKIT, HERE, ARCHIVE):
        names = evidence() if repo == ARCHIVE else tracked(repo)
        for name in sorted(names):
            if repo == HERE and name.parts[0] not in ("docs", "examples", "tests", "experiments.md"):
                continue
            src = repo / name
            if src.is_symlink():
                raise ValueError(f"Unexpected symlink {src}")
            data = src.read_bytes()
            if repo == HERE and name.suffix == ".md":
                data = local_links(data, name)
                if name in (Path("experiments.md"), Path("examples/studies.md")):
                    data = data.replace(b"README.md#reproduce-a-study", b"README.md#reproduction-and-tests")
            if name in files and files[name][0] != data:
                raise ValueError(f"Conflicting inputs for {name}. Check the snapshot tags.")
            files[name] = data, src.stat().st_mode & 0o777

    output.mkdir(parents=True)
    for name, (data, mode) in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)
    print(f"Prepared {len(files)} files under {output}. See experiments.md for study instructions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    assemble(parser.parse_args().output)
