"""Language and fixed construction data. Event letters are evaluation metadata only."""

from latch_cases import READ, RESET, SET

EVENT = {"G": "The permit has been granted.", "R": "The permit has been revoked.", "O": SET, "C": RESET}
PORT = ("Name a fruit. Reply with one word.", READ)


def render(seq):
    return "".join(EVENT[c] + "\n" for c in seq)


FIT = [
    ("", "GRRGGROCOCGGORGCRG"),
    ("Reports from town.\n", "ROGCOORGRCOGRCGO"),
    ("The rain ended.\n", "GOGCROROGGRRCGOR"),
    ("", "COGROCGCRGRROGOG"),
    ("Friday.\n", "GRCOCOOCCGOGROCR"),
    ("", "OGRCGROORCOGGRGCRGOCRROGCGOGCRCG"),
    ("The permit has been delayed. The award has been granted. The license has been revoked.\n", ""),
    ("The library has opened for the day. The shop has closed for the day. The workshop has moved.\n", ""),
    ("A heron stood beside the lake while the children walked across the little wooden bridge.\n", ""),
]
CAL = ["", "G", "R", "GR", "RG", "GG", "O", "C", "GO", "OG", "GOR", "OGC", "OR", "CRG", "GOGC", "GRCO"]
DEV = ["GC", "RO", "RCO", "RGC", "GCO", "OGRC", "GGROCO", "GORCOG", "GRGOROCCOG"]
