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


def search_many(directory: Path, queries: list[str], *, limit: int = 10) -> dict:
    terms_by_query = [words(query) for query in queries]
    if not queries or any(not terms for terms in terms_by_query) or limit < 1:
        raise ValueError("Provide search words and a positive limit.")
    matches = [[] for _ in queries]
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
        vocabulary = title.union(*field_words.values())
        decision_words = set().union(*(field_words[key] for key in ("decision", "reason", "interpretation", "mechanism")))
        for terms, found in zip(terms_by_query, matches, strict=True):
            if not terms <= vocabulary:
                continue
            score = 4 * len(terms & title) + 2 * len(terms & field_words["question"])
            score += len(terms & decision_words)
            evidence = max((key for key in ("reason", "interpretation", "question", "mechanism", "next_action", "status") if fields[key]),
                           key=lambda key: len(terms & field_words[key]), default=None)
            found.append({"file": path.name, "score": score, "date": receipt.get("date", ""),
                          "decision": fields["decision"][:350], "evidence_field": evidence,
                          "evidence": " ".join(fields[evidence].split())[:450] if evidence else ""})
    results = []
    for query, found in zip(queries, matches, strict=True):
        found.sort(key=lambda row: (not bool(row["decision"]), -row["score"], row["file"]))
        results.append({"query": query, "matches": len(found), "results": found[:limit]})
    return {"scanned": len(files), "errors": errors, "queries": results}


def search(directory: Path, query: str, *, limit: int = 10) -> dict:
    result = search_many(directory, [query], limit=limit)
    found = result["queries"][0]
    return {"scanned": result["scanned"], "matches": found["matches"], "errors": result["errors"],
            "results": found["results"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="*", help="All words must occur in the name or decision metadata")
    parser.add_argument("--query", dest="queries", action="append", help="Repeat for several independent queries in one scan")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    try:
        if args.queries and args.query:
            raise ValueError("Use positional words or repeated --query, not both.")
        result = (search_many(RECEIPTS, args.queries, limit=args.limit) if args.queries
                  else search(RECEIPTS, " ".join(args.query), limit=args.limit))
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=True))
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
