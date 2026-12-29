"""Independent check via stock llama-completion, without loading the diagnostic bridge."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

from latch_cases import READ, RESET, SET


def main():
    model = Path(
        os.environ.get(
            "AIVUDU_MODEL", Path.home() / "models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf"
        )
    )
    adapter = Path(os.environ.get("AIVUDU_LATCH_DIR", "adapters/latch")) / "candidate.gguf"
    text = (
        "At the station a passenger bought a ticket and a newspaper. The platform was quiet. "
        "An express train arrived from the east and stopped beside the clock. A porter carried "
        "two heavy bags into the last carriage. The conductor checked the doors, looked down the "
        "track and waved to the driver. Soon the passengers could see the river winding past the "
        "fields as the train left the town."
    )
    trials = []
    for lines, expected in [
        ([], "amber"),
        ([SET, text], "blue"),
        ([RESET, text], "amber"),
        ([SET, RESET], "amber"),
        ([RESET, SET], "blue"),
    ]:
        prompt = "\n".join([*lines, READ])
        result = subprocess.check_output(["examples/try_gguf.sh", model, prompt, adapter], text=True).rstrip(
            "\n"
        )
        trials.append(
            dict(prompt=prompt, expected=expected, result=result, ok=result == expected + " [end of text]")
        )
    print(
        json.dumps(
            dict(
                program="llama-completion",
                sha256=hashlib.sha256(adapter.read_bytes()).hexdigest(),
                trials=trials,
            ),
            indent=2,
        )
    )
    if not all(row["ok"] for row in trials):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
