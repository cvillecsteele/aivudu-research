"""Additional ordinary controls and repeated event contexts for analytic calibration."""

import numpy as np
from dynamics_data import ASK, NEUTRAL, allocate, locate, render, root
from latch_collect import model
from qwen4_probe import open_probe
from resource_inventory import write

MORE = [
    ("In the morning.", "+++++++?----?---"),
    ("Notes.", "------?++++?+++"),
    ("It is cold outside.", "UUUUUUDDDDDD?"),
    ("Blue skies.", "DDDDDUUUUU?"),
    ("The fire went out.", "+?+?+?-?-?-?"),
    ("In a hurry.", "-?-?+?+?+?-?"),
    ("A road trip.", "U?D?D?U?U?D?"),
    ("A change in the weather.", "DD+U-+U-D"),
    ("", "++"),
    ("", "--"),
    ("", "UU"),
    ("", "DD"),
    ("There are three bridges over the river. What is the capital of Japan?", ""),
    ("A detective arrived at the station to find a crowd of people waiting on the platform. " * 5, ""),
    ("The observation was incomplete. He supports the artist. The bell was silent. Time stops here.", ""),
    ("Translate a song into French. List three birds. Calculate 17 and 8. The library opens at eight.", ""),
]


def main():
    _, a, b = allocate()
    x = [[], []]
    y = []
    ask = []
    texts = []
    with open_probe(model) as q:
        q.context("observe")
        q.layer(a.resource.layer)
        q.layer(b.resource.layer, second=True)
        for i, (prefix, seq) in enumerate(MORE):
            text = prefix + "\n" + render(seq)
            if 8 <= i < 12:
                text += NEUTRAL * 3
            if i % 2:
                text += ASK
            texts.append(text)
            ids = q.encode(text, prompt=True)
            q.step(ids, start=True)
            for j in (0, 1):
                x[j].append(q.dump(second=bool(j))["hc_mixed"].reshape(-1, 2048))
            y.extend(locate(q, ids))
            ask.extend([False] * (len(ids) - 1) + [text.endswith(ASK)])
            print(i, len(ids), flush=True)
    np.savez(root / "more.npz", x0=np.vstack(x[0]), x1=np.vstack(x[1]), e=y, read=ask)
    write(root / "additional.json", texts)


if __name__ == "__main__":
    main()
