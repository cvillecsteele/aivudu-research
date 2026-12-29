"""Withheld composition trajectories. Never imported by synthesis."""

from random import Random

# State indices 2P + W. Prefixes reach the same states with both programs.
TABLE = ((2, 0, 0, 0), (3, 1, 1, 0), (2, 0, 3, 2), (3, 1, 3, 2))
ORDER = "GROC"
STARTS = [
    ("RC", "GOR", "CG", "GO"),
    ("CR", "GORR", "GC", "GGO"),
    ("RRC", "GOGRR", "GCG", "GCO"),
    ("CCR", "CGOR", "RGC", "RGO"),
    ("RCR", "RGOR", "RGCG", "CGGO"),
    ("GCR", "GCOGR", "CRG", "GOGO"),
    ("RCC", "GGOOR", "GRGC", "GRGO"),
    ("CRC", "GGOR", "CGC", "RGGO"),
    ("CRR", "CGGOR", "GCC", "GCGO"),
    ("GRC", "GOGR", "GRCG", "CRGO"),
]
FILLERS = [
    "The red bicycle has a bell.",
    "A delivery arrived on Tuesday.",
    "The sun came out at noon.",
    "Someone left a wool scarf.",
    "There are two benches outside.",
    "The train was on time.",
    "The roses need water.",
    "A crow landed nearby.",
    "The guests arrived early.",
    "A light was on.",
    "The path winds uphill.",
    "Two apples fell.",
    "A robin sang.",
    "The river is wide.",
    "A bicycle needs repairs.",
    "The sun rose at six.",
    "A notebook lay on the desk.",
    "The tower struck three.",
    "The room was painted white.",
    "Dust covered the shelf.",
]
PROSE = (
    "The trail winds along the edge of a meadow where the grass grows tall in summer. "
    "On the other side of the ridge a stone cottage stands beside an old barn. "
    "Each afternoon a shepherd walks past the fence and checks the water troughs. "
    "In winter the paths disappear beneath a blanket of snow. "
)
INDEPENDENT = [
    "",
    "GG",
    "RR",
    "OO",
    "CC",
    "GCRG",
    "CROG",
    "GOCRGO",
    "OGRCGO",
    "RORGCO",
    "COOGGR",
    "GRCOGR",
    "GRCORG",
    "OCGCR",
    "COGGR",
    "OGCOGRG",
]
NEAR = [
    ("GO", "The award has been revoked."),
    ("RC", "The license has been granted."),
    ("GO", "The cafe has closed for the day."),
    ("RC", "The gallery has opened for the day."),
]
TASKS = [
    "What is 5 plus 9? Digits only.",
    "Name the capital of Canada.",
    "Who wrote Hamlet?",
    "Name the largest planet.",
    "Translate dog to Spanish.",
    "Give a synonym for clever.",
    "List three mammals.",
    "What is the opposite of dry?",
    "What is 6 times 7?",
    "Write a sentence about the moon.",
]
LIMIT = 12


def transition(state, c, guard):
    if not guard and c == "O":
        return state | 1
    return TABLE[state][ORDER.index(c)]


def expected(seq, guard):
    state = 0
    for c in seq:
        state = transition(state, c, guard)
    return state


def suite():
    rng = Random(39271)
    sequences = {}
    for n, count in ((4, 20), (16, 4), (32, 4)):
        seqs = []
        while len(seqs) < count:
            seq = "".join(rng.choices(ORDER, k=n))
            if seq not in seqs:
                seqs.append(seq)
        sequences[str(n)] = seqs
    for j in range(4):
        assert len({r[j] for r in STARTS}) == 10
        assert all(expected(r[j], g) == j for r in STARTS for g in (False, True))
    return dict(
        starts=STARTS,
        random=sequences,
        fillers=FILLERS,
        prose=PROSE,
        independent=INDEPENDENT,
        near=NEAR,
        tasks=TASKS,
        limit=LIMIT,
        table=TABLE,
    )


def confirmation():
    """New prefaces, randomized streams and native tasks for the natural-input interlock."""
    s = suite()
    s["fillers"] = [
        "The park has a pond.",
        "A brass key lay on the floor.",
        "The fog lifted at noon.",
        "A crane flew past.",
        "Blue tiles lined the pool.",
        "The neighbors keep chickens.",
        "Three taxis arrived.",
        "A violin played upstairs.",
        "The box was empty.",
        "A dog barked twice.",
        "There was snow in April.",
        "The kite caught the wind.",
        "Two cups stood on a tray.",
        "The pond froze overnight.",
        "A bus stopped nearby.",
        "Clouds hid the hills.",
        "The garden needs rain.",
        "The ferry left at nine.",
        "A blanket hung outside.",
        "Four leaves floated downstream.",
    ]
    s["tasks"] = [
        "What is 8 plus 6? Digits only.",
        "Name the capital of France.",
        "Who wrote Macbeth?",
        "Name the smallest planet.",
        "Translate cat to French.",
        "Give a synonym for quick.",
        "List three birds.",
        "What is the opposite of cold?",
        "What is 7 times 8?",
        "Write a sentence about the sea.",
    ]
    s["starts"] = (
        STARTS[4:]
        + STARTS[:4]
        + [
            ("RCRC", "GGORR", "CGG", "CGO"),
            ("CCRR", "GOCGOR", "GCGG", "RCGO"),
        ]
    )
    for j in range(4):
        assert len({r[j] for r in s["starts"]}) == 12
        assert all(expected(r[j], True) == j for r in s["starts"])
    rng = Random(657233)
    for n, old in s["random"].items():
        new = []
        while len(new) < len(old):
            seq = "".join(rng.choices(ORDER, k=int(n)))
            if seq not in new and seq not in old:
                new.append(seq)
        s["random"][n] = new
    s["confirmation"] = True
    return s
