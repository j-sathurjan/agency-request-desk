"""Generate the synthetic client requests used to train and test the routing model.

The sentences in data/sentences were written for this project. No real client, person or
message is used, and {NAME}, {PHONE} and {EMAIL} stand where personal details would be,
because the application masks those before the model sees a request.

    python data/generate.py            # rewrites data/requests.csv
"""

import csv
import random
from pathlib import Path

HERE = Path(__file__).parent
SEED = 5804
VARIANTS = 4  # versions of each sentence, all sharing one template_id

SLOTS = {
    "platform": ["Google Ads", "Facebook", "Instagram", "TikTok", "LinkedIn", "YouTube"],
    "product": ["the garden chairs", "our tea range", "the yoga classes", "the solar panels",
                "our school bags", "the hotel rooms", "the dental plans", "our cake boxes"],
    "event": ["New Year", "Christmas", "the store opening", "the summer sale", "Avurudu", "the trade fair"],
    "page": ["home", "checkout", "contact", "booking", "pricing", "gallery"],
    "month": ["January", "March", "June", "September", "October", "November"],
    "day": ["Monday", "Tuesday", "Thursday", "Friday", "tomorrow", "the 15th"],
    "when": ["yesterday", "last week", "Monday", "the last update", "this morning"],
    "amount": ["$200", "$450", "Rs 75,000", "Rs 120,000", "$1,200"],
    "city": ["Colombo", "Kandy", "Galle", "Jaffna", "Negombo"],
}
GREETINGS = ["", "", "", "Hi team, ", "Hello, ", "Good morning, ", "Hi {NAME}, ", "Dear all, "]
ENDINGS = ["", "", "", " Please advise.", " Thanks.", " This is urgent.", " Can someone call me on {PHONE}?",
           " Reply to {EMAIL}.", " We need this before {day}.", " It is for {event}.", " Regards, {NAME}"]
SHORTHAND = {"please": "pls", "Please": "Pls", "you": "u", "tomorrow": "tmrw"}


def fill(text, rng):
    for slot, values in SLOTS.items():
        text = text.replace("{" + slot + "}", rng.choice(values))
    return text


def swap_two_letters(text, rng):
    words = text.split(" ")
    long_words = [i for i, word in enumerate(words) if word.isalpha() and len(word) > 5]
    if long_words:
        i = rng.choice(long_words)
        cut = rng.randrange(1, len(words[i]) - 2)
        words[i] = words[i][:cut] + words[i][cut + 1] + words[i][cut] + words[i][cut + 2:]
    return " ".join(words)


def roughen(text, rng):
    """Add the small mistakes people make when they type quickly."""
    if rng.random() < 0.20:
        text = " ".join(SHORTHAND.get(word, word) for word in text.split(" "))
    if rng.random() < 0.15:
        text = swap_two_letters(text, rng)
    if rng.random() < 0.20:
        text = text.lower()
        for mask in ("NAME", "PHONE", "EMAIL"):
            text = text.replace("{" + mask.lower() + "}", "{" + mask + "}")
    return text


def main():
    rng = random.Random(SEED)
    rows, sentence_count = [], 0
    for path in sorted((HERE / "sentences").glob("*.txt")):
        sentences = path.read_text(encoding="utf-8").splitlines()
        if len(set(sentences)) != len(sentences):
            raise SystemExit(f"{path.name} repeats a sentence")
        sentence_count += len(sentences)
        for number, sentence in enumerate(sentences, start=1):
            versions = set()
            while len(versions) < VARIANTS:
                versions.add(roughen(fill(rng.choice(GREETINGS) + sentence + rng.choice(ENDINGS), rng), rng))
            rows += [{"template_id": f"{path.stem}-{number:02d}", "team": path.stem, "text": text}
                     for text in sorted(versions)]
    rng.shuffle(rows)
    with (HERE / "requests.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["template_id", "team", "text"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows from {sentence_count} sentences")


if __name__ == "__main__":
    main()
