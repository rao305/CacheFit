#!/usr/bin/env python3
"""Generate held-out linked-fact cases: python3 make_heldout_cases.py > heldout-linked-cases.json

Written before any held-out run. Uses wording, names, identifiers, filler and a seed
that do not appear in the development cases, with the same four link layouts and
two document lengths, so that results can be judged by the predeclared rules."""
import json, random, sys

rng = random.Random(77031)
FILLER = [
    "The harbor authority logged tide tables, crane hours and berth assignments for the week.",
    "Volunteers sorted donated books by subject before the community sale on Saturday.",
    "An orchestra rehearsal schedule lists string sectionals, brass warmups and a final run-through.",
    "The bakery recorded flour deliveries, oven temperatures and the times each batch was finished.",
    "A field survey noted soil moisture, fence repairs and the condition of the irrigation channels.",
    "The museum catalog describes ceramic fragments, their display cases and lighting requirements.",
    "Bus depot staff reviewed tire pressures, cleaning rotas and the revised evening timetable.",
    "The clinic newsletter announced new opening hours and reminded patients to update addresses.",
]
members = ["Hollis Varga", "Petra Lindqvist", "Omar Castellan", "Ines Mbeki", "Tobias Renn", "Yara Okafor",
           "Felix Duarte", "Mira Sollner", "Kenji Arbo", "Lucia Ferrand", "Anton Weiss", "Dalia Moreau",
           "Rafael Kuznik", "Sana Iqbal", "Bruno Halloran", "Nadia Pirelli"]
decoys = ["Clara Moss", "Victor Hale", "Elena Rusk", "Jonas Pike", "Greta Lund", "Mateo Brill", "Alma Voss",
          "Cyrus Dent", "Lena Marsh", "Oskar Tell", "Rita Frey", "Simon Cole", "Ada Quill", "Hugo Penn",
          "Ilse Varo", "Marco Tolle", "Nina Graf", "Paul Esker", "Rosa Lind", "Theo Brandt", "Uma Kress",
          "Vera Holt", "Wim Basse", "Zara Kell", "Ezra Hund", "Fiona Grieg", "Gil Moreno", "Hana Sato",
          "Ivo Rask", "Jana Pohl", "Karl Ebner", "Lia Monti"]
layouts = [
    ((0.10, 0.55), [(0.25, 0.70), (0.40, 0.85)]),
    ((0.30, 0.85), [(0.10, 0.55), (0.45, 0.70)]),
    ((0.50, 0.90), [(0.05, 0.35), (0.20, 0.65)]),
    ((0.05, 0.40), [(0.20, 0.60), (0.50, 0.90)]),
]
cases = []
for i, name in enumerate(members):
    letters = rng.sample("ABCDEFGHJKMNPQRSTUVWXYZ", 2)
    code = "".join(letters) + "".join(rng.sample("0123456789", 3))  # e.g. KT418, distinct digits
    swaps = set()
    while len(swaps) < 2:
        c = list(code); a = rng.choice([0, 2, 3]); c[a], c[a + 1] = c[a + 1], c[a]; c = "".join(c)
        if c != code: swaps.add(c)
    lockers = [f"L-{n}" for n in rng.sample(range(100, 1000), 3)]
    tpos, dpos = layouts[i % 4]
    distractors = []
    for j, (c, (p1, p2)) in enumerate(zip(sorted(swaps), dpos)):
        who = decoys[2 * i + j]
        distractors += [{"position": p1, "text": f"{who} was assigned locker {lockers[j + 1]}."},
                        {"position": p2, "text": f"The badge stored in locker {lockers[j + 1]} reads {c}."}]
    cases.append({
        "id": f"heldout-{name.split()[1].lower()}",
        "sentences": 150 if (i // 4) % 2 == 0 else 270,  # each layout gets both lengths twice
        "fact_positions": list(tpos),
        "facts": [[f"{name} was assigned locker {lockers[0]}.", lockers[0]],
                  [f"The badge stored in locker {lockers[0]} reads {code}.", code]],
        "answers": [code],
        "distractors": distractors,
        "filler": FILLER,
        "question": f"What does the badge in {name}'s locker read? Return only the badge text.",
    })
json.dump(cases, sys.stdout, indent=1)
print()
