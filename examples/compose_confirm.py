"""Rebuild F from the shared natural histories and freeze a separate confirmation suite."""

import shutil
import time

import numpy as np
from compose_build import root, save
from compose_interlock import program
from compose_verify import freeze


def prepare():
    out = root / "clean"
    out.mkdir()
    (out / "start").write_text(str(time.time()))
    for path in [
        *root.glob("fit*.npz"),
        *(
            root / name
            for name in (
                "native37.npz",
                "native38.npz",
                "joint-port.npz",
                "independent-inputs.npz",
                "E.gguf",
                "E.json",
            )
        ),
    ]:
        shutil.copy(path, out)
    # The legacy run appended four diagnostic OPEN branches after the natural
    # prefills. Only the same natural rows as the independent run are eligible.
    with np.load(root / "guard-inputs.npz") as data, np.load(root / "independent-inputs.npz") as ref:
        n = len(ref["e"])
        for key in ("e", "read"):
            np.testing.assert_array_equal(data[key][:n], ref[key])
        print("Natural rows", n, "excluded diagnostic rows", len(data["e"]) - n)
        np.savez(out / "guard-inputs.npz", **{k: data[k][:n] for k in data.files})


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["build"]:
        save("F", *program(True, correct=True))
        freeze(fresh=True)
    else:
        raise SystemExit("use prepare in the original directory, then build in its clean subdirectory")
