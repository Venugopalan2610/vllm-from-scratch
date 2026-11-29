"""Read docs/PICTURES.md: one ASCII picture for each stage.

The format of one entry:

    ## 07-paged-attention            (a stage id, or "<id> jax", or "map")

    The caption: one line.

    ```text
    the picture
    ```

A "<id> jax" entry is the picture of the JAX track. A stage with no JAX
entry shows the same picture on both tracks.
"""

import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PICTURES = ROOT / "docs" / "PICTURES.md"

ENTRY = re.compile(
    r"^## (?P<key>[\w-]+(?: jax)?)\n+(?P<caption>(?!```)[^\n]+)\n+```text\n(?P<art>.*?)\n```",
    re.M | re.S)
# A stage label in the map: "08", "08b", "24b". Not inside a word.
LABEL = re.compile(r"(?<![\w.])(\d\d[a-z]?)(?![\w.])")
# The names that a `layer:` in stages.yaml uses for the parts of the map.
BOXES = ("ROUTER", "SERVICE", "REPO", "DB DRIVER", "DB ENGINE", "SCHEMA", "METRICS")
HERE, NOT_HERE = "=> ", "   "


@dataclass
class Picture:
    key: str
    caption: str
    art: str


def load():
    """-> {key: Picture}. The key is a stage id, "<id> jax" or "map"."""
    if not PICTURES.exists():
        return {}
    return {match["key"]: Picture(match["key"], match["caption"].strip(),
                                  match["art"])
            for match in ENTRY.finditer(PICTURES.read_text())}


def for_stage(stage_id, backend="torch", pictures=None):
    """The picture of a stage on a track, or None."""
    pictures = load() if pictures is None else pictures
    if backend == "jax" and f"{stage_id} jax" in pictures:
        return pictures[f"{stage_id} jax"]
    return pictures.get(stage_id)


def color_map(art, done, current, paint):
    """The map, with each stage label colored: green when it is done,
    yellow and bold when it is the current stage, dim when it is ahead.

    done, current: stage labels, like {"01", "02"} and "03"."""
    def recolor(match):
        label = match.group(1)
        if label in done:
            return paint(label, "green")
        if label == current:
            return paint(label, "yellow", "bold")
        return paint(label, "dim")
    return LABEL.sub(recolor, art)


def map_rows(art, label, layer):
    """-> [(row, is_here)] for each row of the map.

    A row is "here" if it has the label of the stage. Some stages are in a
    row that is not a box, like FASTER. So the title row of each box that
    `layer` names is "here" too, unless a row inside that box already is."""
    rows = art.splitlines()
    here = {index for index, row in enumerate(rows) if label in LABEL.findall(row)}
    title_row, box_of_row, box = {}, {}, None
    for index, row in enumerate(rows):
        name = next((name for name in BOXES if row[2:].startswith(name + " ")), None)
        if name:
            box = name
            title_row[name] = index
        elif not row.startswith("|"):      # a border, or a row below the boxes
            box = None
        box_of_row[index] = box
    boxes_here = {box_of_row[index] for index in here}
    here |= {index for name, index in title_row.items()
             if name in layer and name not in boxes_here}
    return [(row, index in here) for index, row in enumerate(rows)]
