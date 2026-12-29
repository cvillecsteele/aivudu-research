"""Study checks for the combined reproduction workspace."""

import json
from pathlib import Path

from aivudu.resources import ResourceMap

ROOT = Path(__file__).resolve().parents[1]


def test_existing_inventories_load_and_save_unchanged(tmp_path):
    for name in ("resource-results", "dynamics-results"):
        folder = ROOT / "docs" / name / "inventory"
        g = ResourceMap.history(folder)
        assert g.nodes and g.records == {}
        body = json.loads((folder / "inventory.json").read_text())
        g.directory = tmp_path / name
        assert json.loads(g.save().read_text()) == body
