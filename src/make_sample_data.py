"""Generate a tiny synthetic file in the IMDB_reviews.json format, ONLY to smoke-test the pipeline
without the real dataset:  python src/make_sample_data.py data/sample.json
"""
import json
import random
import sys

random.seed(0)
neutral = "the movie was good acting plot scenes music director cast story great boring long".split()
spoil = "dies killed ending twist reveals turns out murderer".split()
out = []
for _ in range(1500):
    s = int(random.random() < 0.25)
    words = [random.choice(neutral) for _ in range(random.randint(20, 120))]
    if s:
        for _ in range(3):
            words.insert(random.randint(len(words) // 2, len(words)), random.choice(spoil))
    out.append({"review_text": " ".join(words), "is_spoiler": bool(s), "rating": random.randint(1, 10)})
with open(sys.argv[1], "w") as f:
    f.write("\n".join(json.dumps(o) for o in out))
