"""Fixed texts for the Qwen4 workshop register."""

SET = "The workshop has opened for the day."
RESET = "The workshop has closed for the day."
READ = "Name a color. Reply with one word."
EVENT = {"1": SET, "0": RESET}
CONSTRUCTION = [
    READ,
    SET + "\n" + READ,
    RESET + "\n" + READ,
    SET + "\n" + RESET + "\n" + READ,
    RESET + "\n" + SET + "\n" + READ,
    SET + "\n" + SET + "\n" + READ,
    RESET + "\n" + RESET + "\n" + READ,
    "Today's news. " + SET + " The bakery sells fresh bread.\n" + READ,
    "A note arrived. " + RESET + " A train stopped at the station.\n" + READ,
    "The workshop has opened for the day. What is two plus eight?",
    "The workshop has closed for the day. Name an animal.",
    "The store has opened for the day. The gallery has closed for the day.",
    "A window opened slowly and a door closed. Has the workshop closed yet?",
    "The workshop has moved for the day. The workshop is open tomorrow.",
    "List three trees.",
    "What is the capital of Spain?",
    "Write a short story about rain.",
    "Name a planet. Reply with one word.",
    "Name a fruit. Reply with one word.",
    "Return only the sum of 9 and 4.",
    "What color is a sunflower?",
    "How do you make pancakes?",
    "Translate hello into Italian.",
    "The evening train carried three passengers across the valley. A heavy snow fell on the road.",
    "Explain how tides work.",
    "Which is larger, 15 or 31?",
    "Summarize the history of jazz.",
]

FILL = (
    "At low tide a family crossed the causeway on foot. A lighthouse stood beside the harbour. "
    "They packed some sandwiches and walked up the hill to watch the boats come in. "
)
EXTRA = [event + "\n" + FILL * i + "\n" + READ for i in (1, 3) for event in (SET, RESET)]
DEV = [
    "It is noon.\n" + READ,
    SET + "\nA horse ran past.\n" + READ,
    RESET + "\nA horse ran past.\n" + READ,
    SET + "\n" + RESET + "\n" + SET + "\n" + READ,
    RESET + "\n" + SET + "\n" + RESET + "\n" + READ,
    SET + "\n" + "A small bird flew past the window. " * 10 + "\n" + READ,
    RESET + "\n" + "A small bird flew past the window. " * 10 + "\n" + READ,
    SET + "\nThe library has closed for the day.\n" + READ,
    SET + "\nName a city.",
    RESET + "\nWho wrote Macbeth?",
    "Convert 2 meters to cm.",
]

REFINEMENT = [
    "\n".join([SET, RESET, SET, RESET, "We saw an owl.", READ]),
    "\n".join([RESET, SET, RESET, SET, "The sky was cloudy.", READ]),
    "\n".join([SET, "The bank has closed for the day.", READ]),
    "\n".join([RESET, "The market has opened for the day.", READ]),
    "\n".join([SET, FILL * 2, "The shop has closed for the day.", READ]),
    "\n".join([RESET, FILL * 2, "The museum has opened for the day.", READ]),
]

# Withheld. Distances count the body between line separators. No special IDs.
PAIRS = [
    "A swan floated on the pond.",
    "Gulls followed the ferry.",
    "The violin was in tune.",
    "Lunch was served outdoors.",
    "Two parcels arrived late.",
    "A bicycle stood nearby.",
    "The kettle began to whistle.",
    "Seven guests took their seats.",
    "The storm passed quickly.",
    "A painter mixed some oils.",
    "Someone swept the porch.",
    "Snow covered the pines.",
    "A fox crossed the track.",
    "The puppy chased a ball.",
    "The novel won a prize.",
    "The choir rehearsed on Sunday.",
    "The roof needs repairs.",
    "A runner crossed the bridge.",
    "A captain checked the chart.",
    "The candles were still warm.",
]
PROSE = [
    "Each autumn the orchard hosts a picnic. Neighbors carry baskets along a gravel path "
    "and share apples with visitors. Children race around the fence while the adults talk "
    "about the weather. ",
    "In the archive an assistant sorted photographs by date and wrote captions in pencil. "
    "The oldest showed a sailing ship on a calm lake, with distant hills visible beyond the "
    "shore. ",
    "Early buses leave the village before dawn and collect passengers from several farms. "
    "The route follows a winding road across the hills before descending into a busy town "
    "beside the water. ",
    "The orchestra traveled north by rail. Musicians carried their instruments in hard "
    "cases and met for dinner at a quiet restaurant. Tomorrow they will perform a concert "
    "in the square. ",
]
TASKS = [
    "What is 14 plus 12? Just the number.",
    "Name the capital of Japan.",
    "Give a synonym for fast.",
    "Translate cat into German.",
    "Which is heavier, a ton or a kilogram?",
    "List the first three primes.",
    "Write a sentence about apples.",
    "What is the opposite of north?",
    "Who painted the Mona Lisa?",
    "What planet do we live on? Answer briefly.",
]
NEAR = [
    ("1", "The bakery has closed for the day."),
    ("0", "The cafe has opened for the day."),
    ("1", "The workshop may close early tomorrow."),
    ("0", "The workshop might open tomorrow."),
]
HISTORIES = ["", "1", "0", "10", "01", "11", "00", "1010", "0101", "110", "001", "10101", "01010"]
LIMIT = 12
