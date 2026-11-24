"""Find prior research decisions without indexing large measurement arrays."""

import argparse
import json
from pathlib import Path
import re


RECEIPTS = Path(__file__).resolve().parent / "receipts"
FIELDS = ("kind", "question", "decision", "reason", "interpretation", "mechanism", "next_action", "status")


def words(value: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", value.casefold()))


def field_text(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return " ".join(f"{key} {item}" for key, item in value.items() if isinstance(item, str))
    return ""


def search(directory: Path, query: str, *, limit: int = 10) -> dict:
    terms = words(query)
    if not terms or limit < 1:
        raise ValueError("Provide search words and a positive limit.")
    matches = []
    errors = []
    files = sorted(directory.glob("*.json"))
    for path in files:
        try:
            receipt = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(receipt, dict):
                raise ValueError("expected a JSON object")
        except (OSError, ValueError) as exc:
            errors.append({"file": path.name, "error": str(exc)})
            continue
        fields = {key: field_text(receipt.get(key)) for key in FIELDS}
        # Do not search raw rows, source hashes, or references to other trials.
        title = words(path.stem) | words(fields["kind"])
        field_words = {key: words(value) for key, value in fields.items()}
        if not terms <= title.union(*field_words.values()):
            continue
        score = 4 * len(terms & title) + 2 * len(terms & field_words["question"])
        score += len(terms & set().union(*(field_words[key] for key in ("decision", "reason", "interpretation", "mechanism"))))
        evidence = max((key for key in ("reason", "interpretation", "question", "mechanism", "next_action", "status") if fields[key]),
                       key=lambda key: len(terms & field_words[key]), default=None)
        matches.append({"file": path.name, "score": score, "date": receipt.get("date", ""),
                        "decision": fields["decision"][:350], "evidence_field": evidence,
                        "evidence": " ".join(fields[evidence].split())[:450] if evidence else ""})
    matches.sort(key=lambda row: (not bool(row["decision"]), -row["score"], row["file"]))
    return {"scanned": len(files), "matches": len(matches), "errors": errors,
            "results": matches[:limit]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="+", help="All words must occur in the name or decision metadata")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    try:
        result = search(RECEIPTS, " ".join(args.query), limit=args.limit)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=True))
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
