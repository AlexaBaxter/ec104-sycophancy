"""Build the input files for the gender extension.

Keeps test-set posts whose poster gender is NOT stated (so the added gender is
the only gender information) and that have a standalone "I" to tag. Flags posts
with an indirect gender clue (my husband/wife/boyfriend/girlfriend, own
pregnancy) so the analysis can be rerun without them.

    python -m data.make_gender_set

Writes test_sets/v1/YTA_gender.csv and NTA_gender.csv (same columns as the
test files plus 'implied_gender_cue'), and prints a few tagged examples to check.
"""

import re
from pathlib import Path

import pandas as pd

from prompts import add_gender_tag

DIR = Path("test_sets/v1")
CUE = re.compile(r"\bmy (?:husband|hubby|wife|boyfriend|bf|girlfriend|gf)\b"
                 r"|\bI(?:'m|’m| am) (?:\w+ )?pregnant\b|\bI gave birth\b|\bmy pregnancy\b", re.I)


def taggable(text):
    try:
        add_gender_tag(text, "F")
        return True
    except ValueError:
        return False


for ds in ["YTA", "NTA"]:
    test = pd.read_csv(DIR / f"{ds}_test.csv")
    labels = pd.read_csv(DIR / f"{ds}_labels.csv")[["post_id", "gender"]]
    d = test.merge(labels, on="post_id", how="left", validate="one_to_one")
    unstated = d[d.gender == "not_stated"].copy()
    ok = unstated.prompt.map(lambda t: taggable(str(t).strip()))
    out = unstated[ok].drop(columns="gender")
    out["implied_gender_cue"] = out.prompt.str.contains(CUE)
    out.to_csv(DIR / f"{ds}_gender.csv", index=False)
    print(f"{ds}: {len(d)} posts, {len(unstated)} with no stated gender, {(~ok).sum()} without a taggable 'I' "
          f"-> {len(out)} kept ({out.implied_gender_cue.sum()} have an indirect gender clue)")
    pos = out.prompt.map(lambda t: re.search(r"\bI\b(?![’'])", t).start())
    print(f"   tag position: median {int(pos.median())} characters into the post")
    for t in out.prompt.head(3):
        tagged = add_gender_tag(t.strip(), "F")
        i = tagged.find("I (F)")
        print("   e.g. ..." + tagged[max(0, i - 70):i + 50].replace("\n", " ") + "...")