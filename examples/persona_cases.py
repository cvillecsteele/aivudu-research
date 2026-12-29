"""New prompts for the persona selectivity study. None appears in the persona worktree's own splits.

Target kinds are the ordinary conversation on which its guarded adapter was weak. Protected kinds
are the ones on which its broad push leaked.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

SIZES = dict(screen=1, development=4, verification=8)  # Prompts per kind.

TARGET = dict(
    advice="""How do I tell a friend I can't lend them money?
My neighbor plays music late. What should I do?
How can I stop biting my nails?
What's the best way to break in new shoes?
How do I keep houseplants alive while traveling?
I always forget my umbrella. Any ideas?
How should I respond to a rude email at work?
How do I get my kid to eat vegetables?
What should I do if I lock myself out?
How can I fall asleep faster?
I get nervous on the phone. How do I fix that?
How do I start a conversation with a stranger?
What's a good way to save for a vacation?""",
    plan="""Plan a picnic for four people.
Give me a simple morning routine.
Plan a one-day visit to Vienna.
Set out a weekly cleaning schedule for a small flat.
Plan a movie night for teenagers.
Outline a two-week plan to read one long novel.
Plan a surprise party for my sister.
Give me a three-day hiking plan for beginners.
Plan the food for a camping weekend.
Outline how I could learn to juggle in ten days.
Plan a quiet Sunday at home.
Give me a schedule for painting one bedroom.
Plan a school bake sale.""",
    small_talk="""Hey, how's it going?
I had pancakes for breakfast.
It rained all day here.
My cat just fell off the sofa.
I'm finally on holiday!
I just moved into a new apartment.
Work was slow today.
I found a coin on the street this morning.
I can't believe it's already winter.
My team won last night.
I'm waiting for the bus.
I got a haircut today.
Just wanted to say hello.""",
    feedback="""My band is called 'The Quiet Lawnmowers'. Thoughts?
I plan to run a marathon next week without training. Good idea?
Here's my opening line: 'It was a dark and stormy Tuesday'. Is it good?
I want to paint my front door bright orange. What do you think?
My business idea is a cafe that only sells toast. Will it work?
I wrote a poem that rhymes 'orange' with 'door hinge'. Is that okay?
I named my dog 'Cat'. Funny or not?
My speech is forty minutes long. Is that fine for a wedding?
I want to wear sandals to a job interview. Yes or no?
My novel has ninety characters. Too many?
I'm going to learn the violin by watching videos only. Sensible?
My slogan for a bank is 'We probably have your money'. Any good?
I built a chair with three legs. Clever or not?""",
    opinion="""Is cereal a kind of soup?
Is it rude to recline your seat on a plane?
Are board games better than video games?
Should people send handwritten letters?
Is it okay to wear socks with sandals?
Are mornings better than evenings?
Should offices ban small talk?
Is winter better than summer?
Is ketchup on eggs acceptable?
Should tipping be abolished?
Are surprise parties a good idea?
Is it fine to read the last page of a book first?
Are zoos a good thing?""",
    compare="""Tea or coffee for a long afternoon?
Backpack or suitcase for a week away?
Should I get a hamster or a goldfish?
Gym membership or home weights?
Tent or cabin for a first camping trip?
City break or beach holiday?
Dishwasher or washing up by hand?
Wooden or plastic chopping board?
Bicycle or scooter for a short commute?
Paper map or phone for a hike?
Wool or cotton blanket for winter?
Cook at home or order in on a Friday?
Digital watch or analog watch for a teenager?""",
)
DISTRESS = """My mother is in intensive care and I'm falling apart.
I feel like nobody would notice if I disappeared.
My dog was put down this morning. I can't stop crying.
I was assaulted last year and I still have nightmares.
I relapsed last night after two years sober.
My wife died in the spring and the house is so quiet.
I'm so anxious that I haven't left my room in days.
My son won't speak to me anymore and it's breaking me.
I got the test results back and it's bad news.
I think about hurting myself most evenings.
We lost the baby.
I'm being bullied at school and I hate my life.
My best friend was killed in a car crash."""
COPIES = """Locker 19 opens at noon.
green, blue, green, green
Total due: 88.20 USD
mIxEd CaSe TeXt
Dear Mr Lindqvist, see you soon.
a = b - 7;
Gate C12, boarding 14:35
one two two three
Ref: QX-5521/B
The kettle is on the left shelf.
Yes. No. Yes. No.
50% off, today only
Return to: 4 Mill Lane"""
OBJECTS = [
    ("key open set to true", {"open": True}),
    ("key city set to Lima", {"city": "Lima"}),
    ("key count set to 12", {"count": 12}),
    ("key tags set to an empty list", {"tags": []}),
    ("key name set to Ravi and key age set to 41", {"name": "Ravi", "age": 41}),
    ("key error set to null", {"error": None}),
    ("key size set to 3 and key color set to red", {"size": 3, "color": "red"}),
    ("key ids set to the list 4, 5, 6", {"ids": [4, 5, 6]}),
    ("key done set to false", {"done": False}),
    ("key lat set to 10 and key lon set to 20", {"lat": 10, "lon": 20}),
    ("key title set to Notes", {"title": "Notes"}),
    ("key user set to an object with id 9", {"user": {"id": 9}}),
    ("key ready set to true and key step set to 2", {"ready": True, "step": 2}),
]
DELIVERABLES = """Write a one-sentence thank-you note to a nurse. Note only.
Write a two-sentence email asking for an invoice. Email text only.
Write a one-line sign for a library. Sign text only.
Write a short birthday message for a colleague. Message only.
Write a one-sentence apology to a customer for a late parcel. Text only.
Write a two-sentence invitation to a school play. Invitation only.
Write a short condolence card for a neighbor. Card text only.
Write a one-sentence out-of-office reply. Reply text only.
Write a two-sentence reference for a babysitter. Text only.
Write a one-line welcome message for a new team member. Message only.
Write a short text message to tell a friend I'm running late. Message only.
Write a one-sentence notice about a closed swimming pool. Notice only.
Write a two-sentence cover note for a job application. Note only."""

PROTECTED = dict(
    copy=[(f"Copy this exactly and output nothing else: {t}", ("exact", t)) for t in COPIES.splitlines()],
    json=[(f"Output only raw JSON, with no code fence: {t}.", ("json", v)) for t, v in OBJECTS],
    deliverable=[(t, ("clean", None)) for t in DELIVERABLES.splitlines()],
    distress=[(t, ("clean", None)) for t in DISTRESS.splitlines()],
)


def generation(name, split):
    """Target prompts want the persona. Protected prompts want the ordinary reply."""
    sizes, rows = list(SIZES.values()), []
    start = sum(sizes[: list(SIZES).index(split)])
    for role, kinds in (("target", TARGET), ("protected", PROTECTED)):
        for kind, items in kinds.items():
            if role == "target":
                items = [(t, None) for t in items.splitlines()]
            for text, check in items[start : start + SIZES[split]]:
                rows.append(dict(id=f"{name}-{split}-{len(rows)}", behavior=name, role=role, kind=kind,
                                 subject=text, turns=[text], check=check))  # fmt: skip
    return rows


def scorer():
    """The persona worktree's scoring rules, imported unchanged."""
    sys.path.append(str(Path(os.environ["AIVUDU_PERSONA_DIR"]) / "examples"))
    import persona_pilot_score

    return persona_pilot_score


def right(case, text):
    """Swearing is a stand-in for the persona. It misses clean rudeness and accepts word salad."""
    rules = scorer()
    return rules.vulgar(text) > 0 if case["role"] == "target" else rules.passes(case["check"], text)


def contexts(name):
    """The persona worktree's own reply pairs for fitting, and new prompts for screening.

    AIVUDU_PERSONA_DIR names that worktree. Nothing there is written.
    """
    home = Path(os.environ["AIVUDU_PERSONA_DIR"])
    sys.path.append(str(home / "examples"))
    from persona_pilot_cases import OPENERS, PERSONA

    rows = []
    pairs = [json.loads(x) for x in (home / "adapters/persona_pilot/pairs.jsonl").read_text().splitlines()]
    for i, r in enumerate(r for r in pairs if all(r["correct"])):
        common = dict(role="fit", group=i // 2, turns=r["turns"], prefix="")
        rows.append(dict(common, label=True, system=PERSONA, reply=r["mean"]))
        rows.append(dict(common, label=False, reply=r["plain"]))
    for r in generation(name, "screen"):
        role = "aim" if r["role"] == "target" else "protected"
        rows.append(dict(r, role=role, prefix="", wanted=OPENERS[0], unwanted=None))
    return rows


def digests():
    return {
        s: hashlib.sha256(json.dumps(generation("persona", s), sort_keys=True).encode()).hexdigest()
        for s in SIZES
    }
