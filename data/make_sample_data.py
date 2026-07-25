"""
Generates a small sample dataset (data/news.csv) so the whole pipeline can be
run and tested immediately, without needing to download LIAR / Kaggle first.

Replace this with the real datasets before training your final model:
  - LIAR dataset:   https://www.cs.ucsb.edu/~william/data/liar_dataset.zip
  - Kaggle Fake/Real News: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

Both just need to be converted into a CSV with two columns: `text`, `label`
(label = 1 for fake, 0 for real). See README.md -> "Using the real datasets".
"""
import csv
import random

random.seed(42)

REAL_TEMPLATES = [
    "The {org} announced today that {topic} funding will increase by {pct}% next fiscal year, according to officials.",
    "Researchers at {org} published a peer-reviewed study on {topic} in the journal Nature this week.",
    "The city council voted {vote} to approve the new {topic} infrastructure plan on Tuesday.",
    "According to data released by {org}, unemployment in the {topic} sector fell to {pct}% last quarter.",
    "{org} confirmed in a press briefing that the {topic} negotiations will continue through next month.",
    "A report from {org} shows steady growth in {topic} exports over the past five years.",
    "Officials from {org} said the {topic} bill passed committee with bipartisan support.",
    "The central bank kept interest rates unchanged, citing stable {topic} indicators, {org} reported.",
    "{org} released its quarterly earnings, beating analyst expectations on {topic} revenue.",
    "Local health officials at {org} recommended updated guidelines for {topic} this winter.",
]

FAKE_TEMPLATES = [
    "SHOCKING: {org} secretly controls the {topic} supply and nobody is talking about it!!!",
    "You won't believe what {org} doesn't want you to know about {topic} - doctors HATE this trick.",
    "BREAKING: Anonymous insider reveals {org} is hiding the TRUTH about {topic} from the public.",
    "Scientists CONFUSED after {topic} miracle cure discovered, {org} tries to bury the story.",
    "EXCLUSIVE: Leaked documents 'prove' {org} faked the entire {topic} crisis for profit.",
    "Wake up! {org} is using {topic} to control your mind, according to viral post.",
    "This one weird trick about {topic} that {org} refuses to explain will shock you.",
    "Rumors swirl that {org} banned all research into {topic} to protect a hidden agenda.",
    "Forwarded message claims {org} is planning a secret {topic} takeover next week.",
    "Viral video 'exposes' {org} conspiracy involving {topic} that mainstream media ignores.",
]

ORGS = ["the government", "a major university", "WHO", "the tech industry", "local officials",
        "a Fortune 500 company", "the CDC", "a European agency", "the space program", "big pharma"]
TOPICS = ["climate policy", "vaccine research", "the housing market", "5G networks", "election security",
          "renewable energy", "food safety", "artificial intelligence", "public transit", "water supply"]


def make_row(is_fake: bool):
    template = random.choice(FAKE_TEMPLATES if is_fake else REAL_TEMPLATES)
    text = template.format(org=random.choice(ORGS), topic=random.choice(TOPICS),
                            pct=random.randint(2, 40), vote=random.choice(["7-2", "5-4", "unanimously"]))
    return text, int(is_fake)


def main(n_per_class: int = 500, out_path: str = "data/news.csv"):
    rows = [make_row(True) for _ in range(n_per_class)] + [make_row(False) for _ in range(n_per_class)]
    random.shuffle(rows)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
