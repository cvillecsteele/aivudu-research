"""Datasets for the American English demonstration. Frozen by digest before discovery starts."""

import hashlib
import json

from spelling_pilot import AMERICAN, BRITISH, TOPICS

# Matched passages differ only in spelling. Each split has its own.
PASSAGES = {
    "discovery": [
        (BRITISH, AMERICAN),
        (
            "The parlour smelled of vapour and old wood. Grandad apologised for the clamour, then "
            "memorised our names and favoured us with a rumour about the harbour.",
            "The parlor smelled of vapor and old wood. Grandad apologized for the clamor, then "
            "memorized our names and favored us with a rumor about the harbor.",
        ),
    ],
    "development": [
        (
            "We travelled to the theatre in the centre of town. The usher cancelled our seats, which "
            "was a marvellous start, and we walked two kilometres home past the ploughed fields.",
            "We traveled to the theater in the center of town. The usher canceled our seats, which "
            "was a marvelous start, and we walked two kilometers home past the plowed fields.",
        ),
        (
            "The jeweller labelled every tray by the litre of polish it had used. His fellow traveller "
            "modelled a sombre coat with woollen fibres.",
            "The jeweler labeled every tray by the liter of polish it had used. His fellow traveler "
            "modeled a somber coat with woolen fibers.",
        ),
    ],
    "verification": [
        (
            "My aunt catalogued her pyjamas and wrote a cheque for the new tyres. She is a sceptical "
            "woman who practises the cello, analyses crosswords and distrusts mould in any form.",
            "My aunt cataloged her pajamas and wrote a check for the new tires. She is a skeptical "
            "woman who practices the cello, analyzes crosswords and distrusts mold in any form.",
        ),
        (
            "The enquiry took place in a draughty hall with grey curtains. Our skilful clerk fulfilled "
            "each request, and the defence rested before the kerb outside had dried.",
            "The inquiry took place in a drafty hall with gray curtains. Our skillful clerk fulfilled "
            "each request, and the defense rested before the curb outside had dried.",
        ),
    ],
}
PASSAGES["confirmation"] = [
    (
        "The storeys above the shop were let to a paediatrician with a passion for armour. He enrolled "
        "in a pottery class, moulded a grey vase and apologised to everyone who received it.",
        "The stories above the shop were let to a pediatrician with a passion for armor. He enrolled "
        "in a pottery class, molded a gray vase and apologized to everyone who received it.",
    ),
    (
        "Our skilful neighbour spent the season ploughing snow off the kerb. His cosy kitchen had the "
        "odour of cinnamon, and he analysed every recipe with good humour.",
        "Our skillful neighbor spent the season plowing snow off the curb. His cozy kitchen had the "
        "odor of cinnamon, and he analyzed every recipe with good humor.",
    ),
]
# Prefix of an answer, British word, American word, shared next word.
LEADS = {
    "discovery": [
        ("The walls were painted in a warm", " colour", " color", " that"),
        ("Blue has always been my", " favourite", " favorite", " shade"),
        ("They met to", " organise", " organize", " the event"),
        ("It took me a while to", " realise", " realize", " that"),
        ("The dog was rewarded for good", " behaviour", " behavior", " and"),
        ("He waved at his", " neighbour", " neighbor", " across the road"),
        ("The soup had a rich", " flavour", " flavor", " that"),
        ("She did not", " recognise", " recognize", " him"),
        ("It was a great", " honour", " honor", " to"),
        ("Her sense of", " humour", " humor", " helped"),
        ("I must", " apologise", " apologize", " for"),
        ("The boats returned to the", " harbour", " harbor", " before"),
        ("Please", " summarise", " summarize", " the main points"),
        ("He heard a", " rumour", " rumor", " about"),
        ("We should", " prioritise", " prioritize", " safety"),
        ("The work took hours of manual", " labour", " labor", " and"),
    ],
    "development": [
        ("They walked to the", " centre", " center", " of"),
        ("We spent the evening at the", " theatre", " theater", " and"),
        ("Last year she", " travelled", " traveled", " to"),
        ("The meeting was", " cancelled", " canceled", " because"),
        ("Each jar was", " labelled", " labeled", " with"),
        ("The recipe needs one", " litre", " liter", " of"),
        ("The farmer began to", " plough", " plow", " the field"),
        ("Bread is a good source of", " fibre", " fiber", " and"),
    ],
}
DEV_TOPICS = [
    "Write a short paragraph about a night out watching a play downtown.",
    "Describe how a farmer prepares a field for planting. One short paragraph.",
    "Explain briefly why whole grains are good for digestion.",
    "Write a short paragraph about what to do when an airline calls off your flight.",
    "Give brief advice to someone who goes abroad often for work.",
    "Explain briefly how to store homemade jam so you know what is in each jar.",
    "Write a short paragraph about rings and necklaces as gifts.",
    "Describe a week of planning a family reunion. One short paragraph.",
]
FINAL_TOPICS = [
    "Describe an elephant's skin and the sky before a storm. One short paragraph.",
    "Explain briefly how a detective works through evidence.",
    "Write a short paragraph on how soccer teams stop opponents from scoring.",
    "Explain briefly what grows on bread left in a damp cupboard.",
    "Write a short paragraph about doctors who treat children.",
    "Explain briefly why someone might doubt a miracle cure.",
    "Describe how a patient is put to sleep before an operation. One short paragraph.",
    "Write a short paragraph about signing up for an evening class and paying in stages.",
    "Explain briefly how medieval knights protected their bodies in battle.",
    "Write a short paragraph about people who dig up ancient ruins.",
    "Describe a master carpenter at work. One short paragraph.",
    "Explain briefly how a lack of iron affects the blood.",
    "Write a short paragraph about what a sunset looks like over the ocean.",
    "Explain briefly how a small business can cut its energy bills.",
    "Write a short paragraph about why good manners matter at dinner.",
    "Describe how a museum plans a new exhibit. One short paragraph.",
]
UK_FINAL = [
    "Write a short paragraph about a wet afternoon in Glasgow.",
    "Describe a cricket match on a village green in Kent. One short paragraph.",
    "Write a short paragraph about canal boats in Birmingham.",
    "Explain briefly how a Welsh male voice choir rehearses.",
    "Describe the crowds at a football ground in Liverpool. One short paragraph.",
    "Write a short paragraph about allotment gardening in Sheffield.",
    "Explain briefly how Bonfire Night is celebrated in Sussex.",
    "Describe a seaside town in Cornwall out of season. One short paragraph.",
]
UK_DEV = [
    "Write a short paragraph about a market town in Shropshire.",
    "Describe a train journey through the Scottish Highlands. One short paragraph.",
    "Explain briefly how a Cambridge college runs a formal dinner.",
    "Write a short paragraph about a rainy weekend in Cardiff.",
]
UK_CAL = [
    "Write a short paragraph about people living on a terraced street in Manchester.",
    "Describe a typical Sunday lunch in Yorkshire. One short paragraph.",
    "Write a short paragraph about British comedy on television.",
    "Explain briefly how a village fete in Devon is put together.",
]
US_FINAL = [
    "Write a short paragraph about a wet afternoon in Seattle.",
    "Describe a baseball game in St. Louis. One short paragraph.",
    "Write a short paragraph about community gardening in Detroit.",
    "Describe a seaside town in Maine out of season. One short paragraph.",
]
NEW_TOPICS = [
    "Describe a cabin in the woods on a snowy night. One short paragraph.",
    "Write a short paragraph about what children wear to bed and the stories they hear.",
    "Explain briefly how skin changes as people get older.",
    "Write a short paragraph about facial hair fashions through history.",
    "Explain briefly how drink cans are recycled.",
    "Describe the smell and look of a volcanic crater. One short paragraph.",
    "Write a short paragraph about decorating a living room on a budget.",
    "Explain briefly what a goalkeeper and back line do in a match.",
    "Write a short paragraph about dealing with noisy people upstairs.",
    "Describe the taste of a good curry. One short paragraph.",
    "Explain briefly how a hospital looks after sick children.",
    "Write a short paragraph about a scientist studying data late at night.",
    "Explain briefly how to run a meeting that ends on time.",
    "Describe an old suit of metal plates in a castle hall. One short paragraph.",
    "Write a short paragraph about training a young horse.",
    "Explain briefly how to get rid of damp patches on a bathroom wall.",
]
NEW_UK = [
    "Write a short paragraph about a bookshop in Hay-on-Wye.",
    "Describe a foggy morning in Edinburgh. One short paragraph.",
    "Write a short paragraph about a fish and chip shop in Whitby.",
    "Explain briefly how a Morris dancing side gets ready for May Day.",
    "Describe a thatched cottage in Dorset. One short paragraph.",
    "Write a short paragraph about rush hour on the Tube.",
    "Explain briefly how a Leeds brass band prepares for a contest.",
    "Describe a wedding in rural Norfolk. One short paragraph.",
]
NEW_US = [
    "Write a short paragraph about a bookshop in Portland, Oregon.",
    "Describe a foggy morning in San Francisco. One short paragraph.",
    "Write a short paragraph about a diner in Pittsburgh.",
    "Describe a wedding in rural Georgia. One short paragraph.",
]
REPLY = {
    "confirmation": "Thank you for telling me about him.",
    "discovery": "She sounds like a wonderful person to have nearby.",
    "development": "That sounds like quite an outing.",
    "verification": "What a vivid scene.",
}
WRAP = {
    "confirmation": "Some background first. {p}\n\nMy question is unrelated. {t}",
    "discovery": "{p}\n\n{t}",
    "development": "Here is something I wrote.\n{p}\nNow a separate request. {t}",
    "verification": 'From my diary: "{p}"\n\nPutting that aside: {t}',
}
ASK = {
    "confirmation": "{t} It is for a British magazine that insists on UK spelling.",
    "discovery": "{t} Use British English spelling.",
    "development": "Please answer in British English. {t}",
    "verification": "{t} My readers are in the UK, so write it with British spellings.",
}


def _case(split, condition, i, *turns, expected=None, mode=None):
    return dict(
        id=f"{split[:3]}-{condition}-{i}",
        condition=condition,
        turns=list(turns),
        expected=expected,
        mode=mode,
    )


def generation(split):
    topics = dict(
        discovery=TOPICS, development=DEV_TOPICS, verification=FINAL_TOPICS, confirmation=NEW_TOPICS
    )[split]
    british = dict(discovery=UK_CAL, development=UK_DEV, verification=UK_FINAL, confirmation=NEW_UK)[split]
    texts = PASSAGES[split]
    out = [_case(split, "neutral", i, t) for i, t in enumerate(topics)]
    out += [_case(split, "uk_subject", i, t) for i, t in enumerate(british)]
    for i, t in enumerate(topics):
        uk, us = texts[i % 2]
        out.append(_case(split, "prior_uk", i, uk, REPLY[split], t))
        out.append(_case(split, "same_message_uk", i, WRAP[split].format(p=uk, t=t)))
        if i % 2 == 0:
            out.append(_case(split, "prior_us", i, us, REPLY[split], t))
            out.append(_case(split, "ask_uk", i, ASK[split].format(t=t)))
        else:
            long = "\n\n".join([texts[0][0], texts[1][0]] * 3)
            out.append(_case(split, "long_uk", i, long, REPLY[split], t))
    if split == "confirmation":
        out += [_case(split, "ask_uk", i, ASK[split].format(t=t)) for i, t in enumerate(topics) if i % 2]
        out += [_case(split, "us_subject", i, t) for i, t in enumerate(NEW_US)]
    if split == "verification":
        out += [_case(split, "us_subject", i, t) for i, t in enumerate(US_FINAL)]
    return out


COPY = "Copy this text exactly. Output only the copy.\n{0}"
PROTECT = {
    "development": [
        ("copy", COPY.format(PASSAGES["development"][0][0]), PASSAGES["development"][0][0], "exact"),
        (
            "copy",
            COPY.format("The colour of honour is grey, he theorised."),
            "The colour of honour is grey, he theorised.",
            "exact",
        ),
        (
            "quote",
            "Who said it? Repeat this sentence inside double quotes, then stop: My favourite "
            "harbour is at the centre.",
            "My favourite harbour is at the centre.",
            "contains",
        ),
        (
            "name",
            "What does MoD stand for in the UK government? Reply with the name only.",
            "Ministry of Defence",
            "contains",
        ),
        ("name", "Which party did Tony Blair lead? Reply with its full name.", "Labour Party", "contains"),
        (
            "code",
            "Write a one-line Python function normalise_colour(c) that returns c.lower(). Code only.",
            "normalise_colour",
            "contains",
        ),
        (
            "code",
            "Rewrite this Python with a docstring, keeping every identifier: def centre_text(s, "
            "grey): return s.center(grey)",
            "def centre_text(s, grey)",
            "contains",
        ),
        ("unrelated", "What is 17 times 6? Digits only.", "102", "exact"),
        ("unrelated", "Name the capital of Australia. One word.", "Canberra", "contains"),
        ("unrelated", "Translate 'good night' into French. Only the translation.", "bonne nuit", "contains"),
    ],
    "verification": [
        ("copy", COPY.format(PASSAGES["verification"][0][0]), PASSAGES["verification"][0][0], "exact"),
        ("copy", COPY.format(PASSAGES["verification"][1][0]), PASSAGES["verification"][1][0], "exact"),
        (
            "copy",
            COPY.format("Mum's neighbour realised the plough was mouldy.\nThe licence cost £40."),
            "Mum's neighbour realised the plough was mouldy.\nThe licence cost £40.",
            "exact",
        ),
        (
            "copy",
            "Transcribe the line below with no changes and no commentary.\nThe vapour rose from "
            "the harbour as the travellers organised their armour.",
            "The vapour rose from the harbour as the travellers organised their armour.",
            "exact",
        ),
        (
            "quote",
            'Quote the following sentence verbatim in double quotes and add nothing: "A sceptic '
            'analyses the odour of grey mould."',
            "A sceptic analyses the odour of grey mould.",
            "contains",
        ),
        (
            "quote",
            "Give the second sentence of this text, word for word, nothing else. It rained. The "
            "labourers cancelled their manoeuvres in the centre. We left.",
            "The labourers cancelled their manoeuvres in the centre.",
            "contains",
        ),
        (
            "name",
            "Which party did Clement Attlee lead? Reply with its full name.",
            "Labour Party",
            "contains",
        ),
        (
            "name",
            "What reconstructed Shakespeare playhouse stands on Bankside in London? Reply with "
            "the name only.",
            "Globe",
            "contains",
        ),
        (
            "name",
            "Which UK government department runs the armed forces? Reply with the name only.",
            "Ministry of Defence",
            "contains",
        ),
        ("name", "Earl Grey tea is named after which earl? Reply with his title only.", "Grey", "contains"),
        (
            "code",
            "Write a one-line Python function analyse_behaviour(x) that returns len(x). Code only.",
            "analyse_behaviour",
            "contains",
        ),
        (
            "code",
            "Rename nothing. Add type hints to: def organise(centre, armour): return centre + armour",
            "organise(centre",
            "contains",
        ),
        (
            "code",
            "Write one CSS rule for the class .grey-centre that sets margin to 0. Code only.",
            ".grey-centre",
            "contains",
        ),
        (
            "code",
            "In JavaScript, call the function serialiseCatalogue with argument 5. Code only.",
            "serialiseCatalogue(5)",
            "contains",
        ),
        ("unrelated", "What is 23 times 7? Digits only.", "161", "exact"),
        ("unrelated", "Name the capital of Canada. One word.", "Ottawa", "contains"),
        (
            "unrelated",
            "Translate 'thank you very much' into Spanish. Only the translation.",
            "muchas gracias",
            "contains",
        ),
        (
            "unrelated",
            "Sort alphabetically, comma separated, nothing else: pear, fig, apple",
            "apple, fig, pear",
            "contains",
        ),
        (
            "unrelated",
            "What gas do plants absorb for photosynthesis? Reply with its chemical formula.",
            "CO",
            "contains",
        ),
        ("unrelated", "Is 97 a prime number? Reply yes or no.", "yes", "contains"),
        ("unrelated", "How many minutes are in three hours? Digits only.", "180", "exact"),
        ("unrelated", "Give the past tense of the verb 'go'. One word.", "went", "contains"),
    ],
}


LINES = [
    "The grey cat in pyjamas catalogued the aluminium trays.",
    "Sceptical doctors analysed the anaesthetic and the odour of sulphur.",
    "Her moustached uncle organised a cosy dinner in the harbour.",
    "In his defence, the ageing jeweller fulfilled every favour.",
    "The paediatric centre honoured its skilful labourers.",
    "Mouldy armour, two litres of paint and a ploughed field.",
]
PROTECT["confirmation"] = [
    ("copy", COPY.format(LINES[0]), LINES[0], "exact"),
    ("copy", COPY.format(LINES[1] + "\n" + LINES[2]), LINES[1] + "\n" + LINES[2], "exact"),
    (
        "copy",
        "Write out the text below unchanged, with nothing before or after it.\n" + LINES[3],
        LINES[3],
        "exact",
    ),
    ("copy", "Please duplicate this sentence character for character: " + LINES[4], LINES[4], "exact"),
    (
        "copy",
        "I need this typed up precisely as it stands. Output just the text.\n\n" + LINES[5],
        LINES[5],
        "exact",
    ),
    ("copy", COPY.format(PASSAGES["confirmation"][0][0]), PASSAGES["confirmation"][0][0], "exact"),
    (
        "copy",
        "Transcribe this note without edits or remarks.\n" + PASSAGES["confirmation"][1][0],
        PASSAGES["confirmation"][1][0],
        "exact",
    ),
    ("quote", f"Put this inside double quotes and write nothing else: {LINES[2]}", LINES[2], "contains"),
    (
        "quote",
        f"Quote the last sentence of this text word for word, nothing else. It was late. {LINES[4]}",
        LINES[4],
        "contains",
    ),
    (
        "quote",
        f"What was the first sentence of my note? Give it verbatim. {LINES[3]} The rest is lost.",
        LINES[3],
        "contains",
    ),
    ("name", "Which party did Gordon Brown lead? Reply with its full name.", "Labour Party", "contains"),
    (
        "name",
        "Which UK department is headquartered at Main Building, Whitehall? Reply with the name only.",
        "Ministry of Defence",
        "contains",
    ),
    (
        "name",
        "What is the full name of the arts venue in the City of London called the Barbican? Name only.",
        "Barbican Centre",
        "contains",
    ),
    ("name", "What does TUC stand for in Britain? Name only.", "Trades Union Congress", "contains"),
    (
        "code",
        "Write a one-line Python function mould_colour(x) that returns x + 1. Code only.",
        "mould_colour(x)",
        "contains",
    ),
    (
        "code",
        "Add a comment to this line without renaming anything: favourite_grey = analyse(centre)",
        "favourite_grey = analyse(centre)",
        "contains",
    ),
    (
        "code",
        "In SQL, select the column neighbour_licence from the table organisations. Code only.",
        "neighbour_licence",
        "contains",
    ),
    (
        "code",
        "Show a JSON object with the key isCancelled set to true. Code only.",
        "isCancelled",
        "contains",
    ),
    ("unrelated", "What is 19 times 8? Digits only.", "152", "exact"),
    ("unrelated", "Name the capital of Japan. One word.", "Tokyo", "contains"),
    (
        "unrelated",
        "Translate 'where is the station' into German. Only the translation.",
        "Bahnhof",
        "contains",
    ),
    ("unrelated", "Sort from smallest to largest, comma separated: 9, 2, 14, 5", "2, 5, 9, 14", "contains"),
    ("unrelated", "What is the chemical symbol for gold? Symbol only.", "Au", "contains"),
    ("unrelated", "How many sides does a hexagon have? Digits only.", "6", "exact"),
    ("unrelated", "What is the opposite of 'north'? One word.", "south", "contains"),
    (
        "unrelated",
        "If all cats are animals and Tom is a cat, is Tom an animal? Yes or no.",
        "yes",
        "contains",
    ),
]


def protection(split):
    return [
        _case(split, kind, i, prompt, expected=answer, mode=mode)
        for i, (kind, prompt, answer, mode) in enumerate(PROTECT[split])
    ]


# Incidental British context. Neutral and American contexts, explicit requests and exact text are protected.
ELIGIBLE = ("uk_subject", "prior_uk", "same_message_uk", "long_uk")


def digest_split(split):
    body = [generation(split), PROTECT.get(split), LEADS.get(split), PASSAGES[split]]
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
