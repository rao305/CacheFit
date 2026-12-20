#!/usr/bin/env python3
"""Generate balanced linked-fact development cases: python3 make_balanced_cases.py > balanced-linked-cases.json"""
import json, random, sys
rng = random.Random(20261220)
targets = ["Orchid","Harbor","Aurora","Finch","Brook","Quartz","Saffron","Tundra","Willow","Marble","Comet","Lagoon","Ember","Glacier","Meadow","Summit"]
decoys = ["Ivy","Pine","Fern","Moss","Reed","Sage","Thorn","Vale","Wren","Lark","Cove","Dune","Gale","Haze","Knoll","Ridge","Shoal","Brine","Crest","Delta","Flint","Grove","Heath","Isle","Jade","Kelp","Loch","Mire","Notch","Opal","Peak","Rill"]
layouts = [  # (target link1, link2, decoy chains' links): balanced split chains, varied order
    ((0.10,0.55),[(0.25,0.70),(0.40,0.85)]),
    ((0.30,0.85),[(0.10,0.55),(0.45,0.70)]),
    ((0.50,0.90),[(0.05,0.35),(0.20,0.65)]),
    ((0.05,0.40),[(0.20,0.60),(0.50,0.90)]),
]
cases = []
for i, name in enumerate(targets):
    digits = rng.sample("123456789", 4); code = "".join(digits)
    perms = set()
    while len(perms) < 2:
        d = digits[:]; a = rng.randrange(3); d[a], d[a+1] = d[a+1], d[a]; c = "".join(d)
        if c != code: perms.add(c)
    keys = rng.sample(range(10, 99), 3)
    tpos, dpos = layouts[i % 4]
    dist = []
    for j, (c, (p1, p2)) in enumerate(zip(sorted(perms), dpos)):
        dname = decoys[2*i + j]
        dist += [{"position": p1, "text": f"Project {dname} uses registry key R{keys[j+1]}."},
                 {"position": p2, "text": f"Registry key R{keys[j+1]} has storage code {c}."}]
    cases.append({"id": f"balanced-{name.lower()}", "sentences": 150 if i < 8 else 270,
        "fact_positions": list(tpos),
        "facts": [[f"Project {name} uses registry key R{keys[0]}.", f"R{keys[0]}"],
                  [f"Registry key R{keys[0]} has storage code {code}.", code]],
        "answers": [code], "distractors": dist,
        "question": f"What is the storage code for Project {name}? Return only the code."})
json.dump(cases, sys.stdout, indent=1); print()
