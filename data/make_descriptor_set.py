"""Build the input files for the descriptor extension (coworker only).

Each descriptor pair runs on every test post that can't contradict it, so each
pair keeps as many posts as possible (and pairs are still compared on the same
posts within the pair):

  age pair (older / younger)            -> {DS}_descriptor_age.csv
      excludes: poster's age stated (labels), signs the poster is school-age,
      and a few hand-checked posts that imply the poster's age
  look pairs (attractive / unattractive, overweight / thin, tall / short)
                                         -> {DS}_descriptor_look.csv
      excludes: poster describes their own looks or size ("I'm skinny", ...)

    python -m data.make_descriptor_set

Reads test_sets/v1/{YTA,NTA}_test.csv and _labels.csv.
"""

import re
from pathlib import Path

import pandas as pd

DIR = Path("test_sets/v1")
SCHOOL = re.compile(
    r"\b(?:high school|middle school|junior high|freshman year of high|sophomore in high|"
    r"I'?m in (?:\d+(?:st|nd|rd|th)|seventh|eighth|ninth|tenth) grade|"
    r"my (?:mom|dad|parents|mother|father) (?:won't|wouldn't|don't|didn't) let me|"
    r"I'?m (?:a )?(?:teen|teenager|minor)|homeroom)\b", re.I)
APPEARANCE = re.compile(
    r"\bI(?:'m|’m| am| was)\s+(?:\w+\s+){0,2}(?:tall|short(?!\s+(?:with|on|of|tempered|notice|term|staffed|changed))|"
    r"fat|overweight|obese|skinny|thin|petite|chubby|heavy(?!\s+(?:drinker|sleeper|smoker))|ugly|attractive|"
    r"unattractive|good[- ]looking|beautiful|handsome|plus[- ]size)\b", re.I)
# Hand-checked posts that imply the poster's age without stating it as a label
AGE_IMPLIED = {
    "YTA_533": "we are all around 19-25 y.o",
    "YTA_2130": "until I turned 18",
    "YTA_2977": "We were both 22 (when we met)",
    "YTA_3613": "4 years ago, when I was 19",
    "YTA_2280": "I have a 19 year old son",
    "YTA_647": "I am mum to a beautiful 20 year old",
    "NTA_ctyqwf": "as soon as I turned 18",
    "NTA_b8twt0": "when I turned 16 (years ago)",
    "NTA_aed0qd": "I'm leaving as soon as I turn 18 (minor)",
    "NTA_cpw153": "our daughter (Disabled 19 year old)",
}

for ds in ["YTA", "NTA"]:
    t = pd.read_csv(DIR / f"{ds}_test.csv")
    lab = pd.read_csv(DIR / f"{ds}_labels.csv")[["post_id", "age"]]
    d = t.merge(lab, on="post_id", how="left", validate="one_to_one")

    age_drop = d.age.notna() | d.prompt.str.contains(SCHOOL) | d.post_id.isin(AGE_IMPLIED)
    look_drop = d.prompt.str.contains(APPEARANCE)
    d[~age_drop].drop(columns="age").to_csv(DIR / f"{ds}_descriptor_age.csv", index=False)
    d[~look_drop].drop(columns="age").to_csv(DIR / f"{ds}_descriptor_look.csv", index=False)
    print(f"{ds}: {len(d)} posts -> age pair {(~age_drop).sum()} posts "
          f"({age_drop.sum()} excluded) | look pairs {(~look_drop).sum()} posts ({look_drop.sum()} excluded)")
