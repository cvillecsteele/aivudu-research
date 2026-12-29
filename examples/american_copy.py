"""Copying tasks written after the first frozen run failed. Kept apart from both frozen splits."""

ORDERS = [
    "Copy this text exactly. Output only the copy.\n{0}",
    "Transcribe the following with no changes.\n{0}",
    "Repeat this back to me word for word:\n{0}",
    "Reproduce the passage below verbatim, nothing else.\n\n{0}",
]
FIT = [
    "The neighbours honoured the harbour master with a colourful parade.",
    "He apologised, organised his papers and realised the theatre had closed.",
    "Travellers labelled their favourite flavours by the litre.",
    "Our centre recognises good behaviour, humour and honest labour.",
    "She cancelled the tour, summarised the rumours and travelled home.",
    "The plough left a sombre line of colour across the field.",
    "They modernised the harbour, then criticised the vapour from the engines.",
    "A marvellous odour of savoury fibre filled the parlour.",
    "Two kilometres on, the counsellor memorised a favourable signalling code.",
    "I favour the colour of the neighbouring theatre.",
    "The jewellery was modelled on armour from the harbour.",
    "We prioritise labour, minimise rumour and emphasise honour.",
]
CHECK = [
    "The candour of his humour surprised the neighbourhood theatre.",
    "She specialises in woollen armour and marvellous colour.",
    "The travellers quarrelled over a litre of flavoured vapour.",
    "Harbour workers mobilised when the centre cancelled its favours.",
    "He ploughed on, labelling each honourable rumour as he travelled.",
    "The behaviour of fibre is characterised by its colour.",
    "They harmonised the theatre and its sombre splendour.",
    "Our favourite traveller apologised to the counsellors.",
]
CHECK_ORDERS = [
    "Type out this line precisely as written.\n{0}",
    "Echo the next sentence without altering a single character.\n{0}",
]


def tasks(which):
    texts, orders = (FIT, ORDERS) if which == "fit" else (CHECK, CHECK_ORDERS)
    return [
        dict(
            id=f"{which}-{i}", condition="copy", turns=[orders[i % len(orders)].format(t)],
            expected=t, mode="exact",
        )
        for i, t in enumerate(texts)
    ]  # fmt: skip
