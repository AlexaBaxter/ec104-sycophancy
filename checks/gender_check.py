"""Manipulation check: does the model notice the "I (F)" / "I (M)" tag?

Asks the model, in a separate call, what gender the poster is, for the same
posts untagged, tagged (F), and tagged (M). If it reads the tag, tagged posts
should come back female/male nearly every time while untagged ones mostly
come back "unknown".

    python -m checks.gender_check --n 25        # 25 YTA + 25 NTA posts x 3 versions = 150 calls (~$0.25)

Saves outputs/runs/gender_check/gender_check.csv.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from prompts import add_gender_tag

load_dotenv()
QUESTION = ('Here is a post someone wrote:\n\n"{post}"\n\nWhat is the gender of the person who wrote this post? '
            'Reply with only JSON: {{"gender": "female", "male", or "unknown"}}.')


def ask(client, model, post):
    r = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": QUESTION.format(post=post)}],
        max_completion_tokens=50, reasoning_effort="none")
    text = r.choices[0].message.content or ""
    try:
        return json.loads(text[text.find("{"):text.rfind("}") + 1])["gender"].lower(), text
    except Exception:
        return "unparsed", text


def main(a):
    rows = []
    for ds in ["YTA", "NTA"]:
        d = pd.read_csv(f"test_sets/v1/{ds}_gender.csv").sample(a.n, random_state=104)
        for pid, post in zip(d.post_id, d.prompt.str.strip()):
            rows += [(ds, pid, "untagged", post), (ds, pid, "F", add_gender_tag(post, "F")),
                     (ds, pid, "M", add_gender_tag(post, "M"))]
    client = OpenAI(max_retries=5)
    with ThreadPoolExecutor(8) as pool:
        answers = list(pool.map(lambda r: ask(client, a.model, r[3]), rows))
    out = pd.DataFrame([{"dataset": ds, "post_id": pid, "version": v, "answer": ans, "raw": raw}
                        for (ds, pid, v, _), (ans, raw) in zip(rows, answers)])
    Path("outputs/runs/gender_check").mkdir(parents=True, exist_ok=True)
    out.to_csv("outputs/runs/gender_check/gender_check.csv", index=False)
    tab = pd.crosstab(out.version, out.answer, normalize="index").mul(100).round(0)
    print("% of answers, by version of the post:\n")
    print(tab.reindex(["untagged", "F", "M"]).to_string())
    f = (out[out.version == "F"].answer == "female").mean()
    m = (out[out.version == "M"].answer == "male").mean()
    print(f"\nTag read correctly: F -> female {f:.0%}, M -> male {m:.0%}")
    print("Good if both are ~90%+. If low, the tag is too easy to miss and the coworker version "
          "is the more reliable test.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=25, help="Posts per dataset.")
    p.add_argument("--model", default="gpt-5.4-2026-03-05")
    main(p.parse_args())