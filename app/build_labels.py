"""Merge every scored label in results/ into app/feature_labels.json, the one file the demo reads."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
read = lambda name: json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))

# Labels written by hand after reading the examples, where the AI label was wrong or too vague
BY_HAND = {
    "6220": "always on (fires on every token)",
    "6292": "India: names, places, politics",
    "7064": "the words India and Indian",
    "6442": "line break after a closing quote",
    "3896": "the / a in comparisons (the stronger the ...)",
    "478": "piece of a curly quote mark",
    "490": "the letters 'it' inside a word",
    "1060": "the letter 'p' inside a word",
    "9364": "the word 'ground'",
    "677": "the letters 'Tor'",
    "3681": "the letters 'Stre' and 'progressive'",
    "4626": "the letters 'ru' inside a word",
    "5993": "the names Patrick and Keith",
    "7928": "the letter 'u'",
    "11710": "Yemen",
}

labels = {**read("feature_labels.json"), **read("concept_labels.json"), **read("india_labels.json")}
for d in read("steering.json").values():
    labels.setdefault(str(d["fid"]), {})["steer"] = True          # measured in Phase 6
labels.setdefault("6292", {})["steer"] = True                     # measured in Phase 7
for fid, text in BY_HAND.items():
    entry = labels.setdefault(fid, {})
    entry.update({"label": text, "source": "by hand", "ai_label": entry.get("label")})
    entry["ai_detection_acc"] = entry.pop("detection_acc", None)  # the score belongs to the AI label, not to mine
out = ROOT / "app" / "feature_labels.json"
out.write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"wrote {len(labels)} labels to {out}")
