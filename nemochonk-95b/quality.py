"""Measure prompt drift on exactly the same token IDs from two local runs."""
import argparse
import json
import math
import statistics
import urllib.request
from pathlib import Path

# Fixed text, independent of both servers' answers. No private prompts required.
TEXTS = [
    "A train travels 180 km in two hours. Its average speed is 90 km per hour. If the return trip takes three hours, the average speed for the entire trip is 72 km per hour.",
    "In Python, a dictionary preserves insertion order. To count the occurrences of each word in a sentence, use the following code.\nfrom collections import Counter\ncounts = Counter(sentence.split())\nprint(counts.most_common(5))",
    'The caller needs the weather in Vienna. The request uses Celsius.\n{"name":"get_weather","arguments":{"city":"Vienna","country":"Austria","unit":"celsius"}}\nRead the result before answering.',
    "Water expands as it freezes. In a lake the ice floats above the denser liquid water, which slows heat loss and helps fish survive through the winter.",
    "Before merging a change, compare the response schema with the old version. Run a streaming request, cancel it halfway through and check that the server releases the connection.",
    "Der erste Zug nach Wien fährt um sieben Uhr. Bitte reservieren Sie zwei Plätze am Fenster und senden Sie die Buchungsbestätigung an die angegebene Adresse.",
    "SELECT department, COUNT(*) AS employees FROM staff WHERE active = TRUE GROUP BY department ORDER BY employees DESC;\nThe query excludes inactive staff before grouping the rows.",
    "At midnight the observatory fell silent. Through the narrow slit in the dome, a single star appeared above the ridge. Mira wrote down the time and turned the brass wheel.",
]


def request(base, path, **data):
    req = urllib.request.Request(base + path, json.dumps(dict(model="nano", **data)).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as response:
        return json.load(response)


def prompts(base, book):
    if book is None:
        for text in TEXTS:
            yield request(base, "/tokenize", prompt=text, add_special_tokens=False)["tokens"]
        return
    import hashlib
    raw = book.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "8a2f79a2f4601cfe6e25830c29c1a25c7a3d906285a989948117568f8077ab2c":
        raise ValueError("Book differs from the benchmark corpus")
    text = raw.decode("utf-8")
    for start in range(5000, 405000, 25000):
        ids = request(base, "/tokenize", prompt=text[start:start+5000], add_special_tokens=False)["tokens"]
        if len(ids) < 513:
            raise ValueError("Short passage")
        yield ids[:513]


def score(base, book):
    rows = []
    for ids in prompts(base, book):
        result = request(base, "/v1/completions", prompt=ids, max_tokens=1,
                         temperature=0, prompt_logprobs=20, add_special_tokens=False)
        probs = result["choices"][0].get("prompt_logprobs") or result.get("prompt_logprobs")
        if not probs or len(probs) != len(ids):
            raise ValueError("Missing or shifted prompt log probabilities")
        for token, dist in zip(ids[1:], probs[1:], strict=True):
            top = {k: v["logprob"] for k, v in dist.items() if 1 <= (v.get("rank") or 99) <= 20}
            if len(top) != 20 or not all(math.isfinite(x) for x in top.values()):
                raise ValueError("Expected 20 finite ranked log probabilities")
            rows.append([token, dist[str(token)]["logprob"], top])
    return rows


def compare(ref, fast):
    if not ref or [x[0] for x in ref] != [x[0] for x in fast]:
        raise ValueError("Token sequences differ or are empty")
    kl, top1, top5, top10, ov5, ov10, delta = [], [], [], [], [], [], []
    for (_, a, p), (_, b, q) in zip(ref, fast, strict=True):
        shared = sorted(p.keys() & q.keys())

        def bins(dist):
            vals = [math.exp(dist[k]) for k in shared]
            vals.append(max(1e-12, 1 - math.fsum(vals)))
            total = math.fsum(vals)
            return [x / total for x in vals]

        kl.append(math.fsum(x * math.log(x / y) for x, y in zip(bins(p), bins(q)) if x))
        p_rank = sorted(p, key=p.get, reverse=True)
        q_rank = sorted(q, key=q.get, reverse=True)
        top1.append(p_rank[0] == q_rank[0])
        top5.append(p_rank[0] in q_rank[:5])
        top10.append(p_rank[0] in q_rank[:10])
        ov5.append(len(set(p_rank[:5]) & set(q_rank[:5])) / 5.0)
        ov10.append(len(set(p_rank[:10]) & set(q_rank[:10])) / 10.0)
        delta.append(a - b)
    return dict(
        positions=len(kl),
        mean_kl_lower_bound=statistics.mean(kl),
        top1_agreement=statistics.mean(top1),
        top5_agreement=statistics.mean(top5),
        top10_agreement=statistics.mean(top10),
        top5_overlap=statistics.mean(ov5),
        top10_overlap=statistics.mean(ov10),
        ppl_ratio=math.exp(statistics.mean(delta)),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference", type=Path)
    cli.add_argument("--capture", action="store_true")
    cli.add_argument("--book", type=Path, help="Score 8,192 positions from the pinned benchmark book")
    cli.add_argument("--url", default="http://127.0.0.1:8000")
    args = cli.parse_args()
    if args.capture:
        rows = score(args.url, args.book)
        with args.reference.open("x") as f:
            json.dump(rows, f, allow_nan=False)
        print(f"Saved {len(rows)} positions")
    else:
        print(json.dumps(compare(json.loads(args.reference.read_text()), score(args.url, args.book)),
                         indent=2, allow_nan=False))
