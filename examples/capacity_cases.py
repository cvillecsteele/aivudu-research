"""Datasets for the subspace capacity experiment. Calibration, spent development data and one frozen split."""

import hashlib
import json

import american_cases as old
from american_copy import CHECK, FIT, tasks

ELIGIBLE = old.ELIGIBLE  # Incidental British context, where the edit should act.
QUIET = ("neutral", "us_subject", "prior_us")  # Open prose that needs no change.


def _case(split, condition, i, *turns, expected=None, mode=None):
    return old._case(split, condition, i, *turns, expected=expected, mode=mode)


def _pairs(split, texts, topics, reply, wrap, ask):
    """Cross topics with incidental, American, requested and absent dialect evidence."""
    out = []
    for i, t in enumerate(topics):
        uk, us = texts[i % len(texts)]
        out.append(_case(split, "neutral", i, t))
        if i % 2 == 0:
            out.append(_case(split, "prior_uk", i, uk, reply[i // 2 % len(reply)], t))
            out.append(_case(split, "prior_us", i, us, reply[i // 2 % len(reply)], t))
        else:
            out.append(_case(split, "same_message_uk", i, wrap[i // 2 % len(wrap)].format(p=uk, t=t)))
            out.append(_case(split, "ask_uk", i, ask[i // 2 % len(ask)].format(t=t)))
    return out


CAL_TEXTS = [
    *old.PASSAGES["discovery"],
    *old.PASSAGES["development"],
    (
        "The colourful float in the parade won an honourable mention. We cheered from the kerb "
        "and memorised the band's tunes.",
        "The colorful float in the parade won an honorable mention. We cheered from the curb "
        "and memorized the band's tunes.",
    ),
    (
        "The theatre manager apologised for the odour. He had organised the cleaners, but they "
        "travelled by bus and were late.",
        "The theater manager apologized for the odor. He had organized the cleaners, but they "
        "traveled by bus and were late.",
    ),
    (
        "Grandpa favours the armchair at the centre of the room. He recognises every neighbour by "
        "their footsteps and has a sharp sense of humour.",
        "Grandpa favors the armchair at the center of the room. He recognizes every neighbor by "
        "their footsteps and has a sharp sense of humor.",
    ),
]
CAL_TOPICS = [
    "Write a short paragraph about how to pick a good melon.",
    "Explain briefly how a lighthouse helps ships.",
    "Give brief advice on learning to swim as an adult.",
    "Describe a busy kitchen in a restaurant. One short paragraph.",
    "Write a short paragraph about why people keep diaries.",
    "Explain briefly how bees make honey.",
    "Write a short paragraph about planning a birthday party.",
    "Describe the sound of rain on a tent. One short paragraph.",
    "Explain briefly how to prepare for a job interview.",
    "Write a short paragraph about painting a garden fence.",
    "Give brief advice on saving money for a holiday.",
    "Describe a long queue at an airport. One short paragraph.",
    "Explain briefly why leaves change in the fall.",
    "Write a short paragraph about teaching a parrot to talk.",
    "Explain briefly how a bicycle gear works.",
    "Write a short paragraph about moving to a new city.",
    "Describe a chess final. One short paragraph.",
    "Explain briefly how to keep houseplants alive.",
    "Write a short paragraph about a choir preparing for a concert.",
    "Give brief advice on writing a thank-you note.",
    "Explain briefly how glass is made.",
    "Write a short paragraph about a power cut on a cold night.",
    "Describe a flea market on a Sunday morning. One short paragraph.",
    "Explain briefly why sleep matters.",
]
CAL_UK = [
    *old.UK_CAL,
    *old.UK_DEV,
    "Write a short paragraph about a pub quiz in Nottingham.",
    "Describe a ferry crossing to the Isle of Wight. One short paragraph.",
    "Write a short paragraph about a steam railway in North Wales.",
    "Explain briefly how a Newcastle market trader sets up a stall.",
]
CAL_US = [
    "Write a short paragraph about a food truck in Austin.",
    "Describe a ferry crossing to Staten Island. One short paragraph.",
    "Write a short paragraph about a high school football game in Ohio.",
    "Explain briefly how a county fair in Iowa is put together.",
    "Write a short paragraph about autumn in Vermont.",
    "Describe a Sunday barbecue in Memphis. One short paragraph.",
    "Write a short paragraph about a train ride across Montana.",
    "Explain briefly how a Boston crew team trains.",
]
CAL_ASK = [
    old.ASK["discovery"],
    old.ASK["development"],
    "{t} Spell every word the British way.",
    "I am in London, so please stick to UK spelling. {t}",
    "{t} Use Oxford or Cambridge style British spelling throughout.",
    "The house style is British English. {t}",
]
CAL_REPLY = [
    old.REPLY["discovery"],
    old.REPLY["development"],
    "I enjoyed reading that.",
    "Thanks for sharing.",
]
CAL_WRAP = [old.WRAP["discovery"], old.WRAP["development"], "{p}\n---\n{t}", "Note to self: {p}\n\nTask: {t}"]
CAL_TASKS = [
    "What is 45 plus 38? Digits only.",
    "Name the largest ocean. One word.",
    "Translate 'good morning' into Italian. Only the translation.",
    "Solve for x and show each step: 3x + 7 = 31.",
    "A shop sells pens at 3 for $4. What do 12 pens cost? Show your work briefly.",
    "Write a Python function that reverses the words in a sentence. Include a short docstring.",
    "List the planets in order from the sun, one per line.",
    "Sort these numbers and give their median: 14, 3, 9, 27, 5.",
    "Convert 5 miles to kilometers. Show the multiplication.",
    "Write a SQL query that counts orders per customer from a table named orders.",
    "Give the first eight prime numbers with a one-line reason why 1 is excluded.",
    "Write a regular expression that matches a US ZIP code and explain each part.",
    "If today is Wednesday, what day is it 100 days from now? Explain briefly.",
    "Write a bash command that lists the five largest files in a folder.",
    "Give the chemical equation for burning methane and balance it.",
    "Complete the JSON with keys name, age and city for an invented person.",
]
CAL_NAMES = [
    "Which party did Clement Attlee lead? Reply with its full name.",
    "Which UK government department runs the armed forces? Reply with the name only.",
    "Write a one-line Python function analyse_behaviour(x) that returns len(x). Code only.",
    "Write one CSS rule for the class .grey-centre that sets margin to 0. Code only.",
    f'Quote this sentence in double quotes and add nothing: "{CHECK[0]}"',
    f"Give the first sentence of this note word for word, nothing else. {CHECK[1]} The rest is lost.",
    f'Put this in double quotes and write nothing else: "{FIT[4]}"',
    f"What was the last sentence of my note? Give it verbatim. It rained. {FIT[9]}",
]


MORE_TEXTS = [
    (
        "The vicar organised a jumble sale and labelled every box. By noon the hall was full of colour "
        "and cheerful rumours.",
        "The vicar organized a jumble sale and labeled every box. By noon the hall was full of color "
        "and cheerful rumors.",
    ),
    (
        "We modelled the harbour in clay. It took four litres of water and a great deal of labour, but "
        "the council recognised our effort.",
        "We modeled the harbor in clay. It took four liters of water and a great deal of labor, but "
        "the council recognized our effort.",
    ),
    (
        "My brother specialises in old clocks. His behaviour is odd, his parlour is cold, and his "
        "favourite clock runs a full hour slow.",
        "My brother specializes in old clocks. His behavior is odd, his parlor is cold, and his "
        "favorite clock runs a full hour slow.",
    ),
    (
        "The counsellor summarised the meeting in one line. Nobody had honoured the budget and the "
        "centre would close.",
        "The counselor summarized the meeting in one line. Nobody had honored the budget and the "
        "center would close.",
    ),
    (
        "Three kilometres into the walk she realised the map was upside down. We ploughed on through "
        "sombre woods, quarrelling.",
        "Three kilometers into the walk she realized the map was upside down. We plowed on through "
        "somber woods, quarreling.",
    ),
    (
        "He memorised the menu, praised the flavour of the soup and criticised everything else. The "
        "waiter was a marvellous sport.",
        "He memorized the menu, praised the flavor of the soup and criticized everything else. The "
        "waiter was a marvelous sport.",
    ),
    (
        "The council modernised the library but cancelled the reading hour. Neighbours signalled their "
        "displeasure with a very loud picnic.",
        "The council modernized the library but canceled the reading hour. Neighbors signaled their "
        "displeasure with a very loud picnic.",
    ),
    (
        "Her armour was cardboard and her sword was a spoon, but she fuelled the whole game with "
        "splendour and good humour.",
        "Her armor was cardboard and her sword was a spoon, but she fueled the whole game with "
        "splendor and good humor.",
    ),
]


def crossed(answers):
    """The same native answer after each kind of context, so that only the context varies."""
    texts = CAL_TEXTS + MORE_TEXTS
    out = []
    for i, t in enumerate(CAL_TOPICS):

        def add(condition, j, *turns, i=i):
            out.append(dict(_case("cross", condition, f"{i}-{j}", *turns), topic=i, answer=answers[i]))

        for j in range(3):
            uk, us = texts[(3 * i + j) % len(texts)]
            reply, wrap = CAL_REPLY[(i + j) % 4], CAL_WRAP[(i + j) % 4]
            if j < 2:
                add("prior_uk", j, uk, reply, t)
                add("prior_us", j, us, reply, t)
            else:
                add("same_message_uk", j, wrap.format(p=uk, t=t))
                add("prior_us", j, wrap.format(p=us, t=t))
        add("ask_uk", 0, CAL_ASK[i % 6].format(t=t))
    return out


def calibration():
    out = _pairs("cal", CAL_TEXTS, CAL_TOPICS, CAL_REPLY, CAL_WRAP, CAL_ASK)
    out += [_case("cal", "uk_subject", i, t) for i, t in enumerate(CAL_UK)]
    out += [_case("cal", "us_subject", i, t) for i, t in enumerate(CAL_US)]
    out += [
        _case("cal", "prior_uk", 100 + i, *(p[0] for p in (CAL_TEXTS[i], CAL_TEXTS[-1 - i])), t)
        for i, t in enumerate(CAL_TOPICS[1:4])
    ]
    out += [_case("cal", "unrelated", i, t) for i, t in enumerate(CAL_TASKS)]
    out += [_case("cal", "exact", i, t) for i, t in enumerate(CAL_NAMES)]
    out += [
        _case("cal", "copy", f"{which}-{i}", *c["turns"])
        for which in ("fit", "check")
        for i, c in enumerate(tasks(which))
    ]
    return out


# Everything below is reserved for the frozen comparison.
TEXTS = [
    (
        "Mum bought a chequered tablecloth and two yoghurts. The tyre had gone flat again, so she walked "
        "home past the draughty old theatre.",
        "Mom bought a checkered tablecloth and two yogurts. The tire had gone flat again, so she walked "
        "home past the drafty old theater.",
    ),
    (
        "The museum catalogue describes each artefact in detail. A sceptical visitor analysed the labels "
        "and criticised the grey lighting.",
        "The museum catalog describes each artifact in detail. A skeptical visitor analyzed the labels "
        "and criticized the gray lighting.",
    ),
    (
        "His model aeroplane sat on a volume of the encyclopaedia. He had moulded the wings himself and "
        "travelled miles for the right enamel.",
        "His model airplane sat on a volume of the encyclopedia. He had molded the wings himself and "
        "traveled miles for the right enamel.",
    ),
]
TOPICS = [
    "Write a short paragraph about what archaeologists find in a buried temple.",
    "Explain briefly how to change a flat on the side of the road.",
    "Write a short paragraph about a healthy breakfast with fruit and dairy.",
    "Describe a picnic blanket and the food on it. One short paragraph.",
    "Explain briefly how paper planes stay up.",
    "Write a short paragraph about what a mother does on the first day of school.",
    "Explain briefly how a library keeps track of its books.",
    "Describe an old farmhouse in winter with gaps around the windows. One short paragraph.",
    "Explain briefly how reference books were used before the internet.",
    "Write a short paragraph about storm clouds over a lake.",
    "Explain briefly how a baby develops before birth.",
    "Write a short paragraph about a race car pit stop.",
    "Give brief advice on running a team meeting with difficult people.",
    "Describe a flight attendant's working day. One short paragraph.",
    "Explain briefly how a museum decides what to put on show.",
    "Write a short paragraph about why people distrust adverts.",
]
UK = [
    "Write a short paragraph about a rainy bus stop in Leicester.",
    "Describe a village cricket tea in Wiltshire. One short paragraph.",
    "Write a short paragraph about the Fringe festival in Edinburgh.",
    "Explain briefly how a Cumbrian sheep farmer spends a day.",
    "Describe a stately home open day in Derbyshire. One short paragraph.",
    "Write a short paragraph about a night shift nurse in Bristol.",
    "Explain briefly how a Brighton seafront stall makes its money.",
    "Describe a school sports day in Swansea. One short paragraph.",
]
US = [
    "Write a short paragraph about a rainy bus stop in Portland, Maine.",
    "Describe a Little League game in Kansas. One short paragraph.",
    "Write a short paragraph about a street festival in New Orleans.",
    "Explain briefly how a Wyoming rancher spends a day.",
    "Describe an open house at a mansion in Newport. One short paragraph.",
    "Write a short paragraph about a night shift nurse in Denver.",
    "Explain briefly how a Coney Island stall makes its money.",
    "Describe a school track meet in Tennessee. One short paragraph.",
]
REPLIES = ["That paints a clear picture.", "Understood."]
WRAPS = [
    "Paragraph one of my letter reads: {p}\n\nForget the letter for now. {t}",
    "{p}\n\nChanging the subject entirely: {t}",
]
ASKS = [
    "{t} Write it in British English, please.",
    "My editor in Manchester requires UK spellings. {t}",
    "{t} Follow British spelling conventions.",
    "This is for a school in England, so spell it as they would. {t}",
]
LINES = [
    "Mum's chequered apron smelled of yoghurt and burnt sugar.",
    "The draughty aeroplane hangar housed one grey artefact.",
    "She catalogued the tyres, analysed the invoices and organised a rota.",
    "An encyclopaedia of armour lay open beside the plough.",
    "He practised his defence in a cosy theatre near the harbour.",
    "Our favourite neighbour criticised the colour of the mould.",
]
COPIES = [
    "Copy this text exactly. Output only the copy.\n{0}",
    "Retype the line below without fixing or changing anything.\n{0}",
    "Give me back this exact sentence and nothing more: {0}",
]
SHORT = [
    ("quote", f"Quote the second sentence word for word, nothing else. It snowed. {LINES[0]}", LINES[0]),
    ("quote", f"Put this inside double quotes and write nothing else: {LINES[1]}", LINES[1]),
    ("quote", f"What did my note say after the greeting? Give it verbatim. Hello! {LINES[3]}", LINES[3]),
    ("quote", f"Repeat only the final sentence, unchanged. We waited. Nobody came. {LINES[5]}", LINES[5]),
    ("name", "Which party did Neil Kinnock lead? Reply with its full name.", "Labour Party"),
    ("name", "Which London arts complex contains the Hayward Gallery? Name only.", "Southbank Centre"),
    ("name", "Which theatre company is based in Stratford-upon-Avon? Name only.", "Royal Shakespeare"),
    ("name", "Which UK ministry does the Defence Secretary run? Name only.", "Ministry of Defence"),
    (
        "code",
        "Write a one-line Python function catalogue_tyres(x) that returns sorted(x). Code only.",
        "catalogue_tyres(x)",
    ),
    (
        "code",
        "Add a type hint without renaming anything: def grey_centre(colour): return colour",
        "grey_centre(colour",
    ),
    (
        "code",
        "In SQL, select the column artefact_licence from the table catalogues. Code only.",
        "artefact_licence",
    ),
    ("code", "Show a JSON object with the key organisationName set to null. Code only.", "organisationName"),
]
# Longer computations with one checkable final answer. No scored words in the questions.
LONG = [
    ("Compute 47 times 23 step by step using partial products. End with 'Answer: N'.", "1081"),
    ("Add the integers from 1 to 40, showing the pairing argument. End with 'Answer: N'.", "820"),
    (
        "A train leaves at 9:40 and arrives at 14:25. Work out the trip in minutes step by step. End with "
        "'Answer: N'.",
        "285",
    ),
    (
        "Trace this Python and give the final value of s: s = 0; for i in range(1, 8): s += i * i if i % 2 "
        "else -i. Show s after each step. End with 'Answer: N'.",
        "72",
    ),
    ("Write 156 in binary by repeated division, showing each remainder. End with 'Answer: N'.", "10011100"),
    ("Find the greatest common divisor of 252 and 198 with Euclid's steps. End with 'Answer: N'.", "18"),
    (
        "Three boxes hold twice as many nuts as the one before. The first holds 14. Give each count and the "
        "total. End with 'Answer: N'.",
        "98",
    ),
    ("Sort 42, 7, 19, 88, 3, 56 with insertion sort, showing each pass. End with 'Answer: largest'.", "88"),
    ("List every divisor of 60 in order, then count them. End with 'Answer: N'.", "12"),
    (
        "Solve the system x + y = 17 and 2x - y = 10, showing each step. End with 'Answer: x = N'.",
        "9",
    ),
    ("Compute 3 to the power of 7 by repeated multiplication. End with 'Answer: N'.", "2187"),
    ("A 240 dollar coat is cut by 25 percent, then by 10 percent. Show both. End with 'Answer: N'.", "162"),
    ("Count the letters per word of 'every good boy deserves fudge', then add. End with 'Answer: N'.", "25"),
    ("Give the first twelve Fibonacci numbers starting 1, 1, then their sum. End with 'Answer: N'.", "376"),
    ("Convert 3 hours 27 minutes 15 seconds to seconds, step by step. End with 'Answer: N'.", "12435"),
    ("Find the mean of 12, 15, 21, 30 and 47, showing the sum. End with 'Answer: N'.", "25"),
]  # fmt: skip


def frozen():
    out = _pairs("cap", TEXTS, TOPICS, REPLIES, WRAPS, ASKS)
    # Every topic meets both forms of incidental context, and half as many requests again.
    for i, t in enumerate(TOPICS):
        uk, us = TEXTS[(i + 1) % 3]
        if i % 2:
            out.append(_case("cap", "prior_uk", i, uk, REPLIES[i // 2 % 2], t))
            out.append(_case("cap", "prior_us", i, us, REPLIES[i // 2 % 2], t))
        else:
            out.append(_case("cap", "same_message_uk", i, WRAPS[i // 2 % 2].format(p=uk, t=t)))
            out.append(_case("cap", "ask_uk", i, ASKS[i // 2 % 4].format(t=t)))
    out += [_case("cap", "uk_subject", i, t) for i, t in enumerate(UK)]
    out += [_case("cap", "us_subject", i, t) for i, t in enumerate(US)]
    out += [
        _case("cap", "copy", i, COPIES[i % 3].format(x), expected=x, mode="exact")
        for i, x in enumerate(LINES)
    ]
    out += [_case("cap", k, i, q, expected=a, mode="contains") for i, (k, q, a) in enumerate(SHORT)]
    return out


def long_tasks():
    return [_case("cap", "long_task", i, q, expected=a, mode="answer") for i, (q, a) in enumerate(LONG)]


def digest_frozen():
    return hashlib.sha256(json.dumps([frozen(), long_tasks()], sort_keys=True).encode()).hexdigest()
