"""Terminal labeler for data/labels/to_label.csv. Saves after every answer; resumes automatically.

Keys: 0 = not relevant, 1 = relevant, 2 = highly relevant, b = back one, s = skip, q = quit.
"""
import csv
import os
import sys
import textwrap

PATH = sys.argv[1] if len(sys.argv) > 1 else "data/labels/to_label.csv"
VALID = {"0", "1", "2"}


def load():
    with open(PATH, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)


def save(fields, rows):
    tmp = PATH + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, PATH)  # atomic: a crash can never corrupt your labels


def show(rows, i):
    r = rows[i]
    done = sum(x["label"].strip() in VALID for x in rows)
    print("\n" + "=" * 78)
    print(f"[{i + 1}/{len(rows)}]  labeled: {done}   query {r['query_id']}")
    print("QUERY:   " + textwrap.fill(r["query"], 78, subsequent_indent="         "))
    print("-" * 78)
    print("TITLE:   " + textwrap.fill(r["title"], 78, subsequent_indent="         "))
    print()
    print(textwrap.fill(r["abstract"], 78))
    if r.get("label", "").strip():
        print(f"\n(current label: {r['label']})")


def main():
    fields, rows = load()
    # sort by query so you stay on one information need; stable within a query
    order = sorted(range(len(rows)), key=lambda k: (rows[k]["query_id"], k))
    rows = [rows[k] for k in order]
    i = next((k for k, r in enumerate(rows) if r["label"].strip() not in VALID), len(rows))
    while i < len(rows):
        show(rows, i)
        ans = input("label [0/1/2, b=back, s=skip, q=quit]: ").strip().lower()
        if ans in VALID:
            rows[i]["label"] = ans
            save(fields, rows)
            i += 1
        elif ans == "b":
            i = max(0, i - 1)
        elif ans == "s":
            i += 1
        elif ans == "q":
            break
        else:
            print("Please type 0, 1, 2, b, s or q.")
    save(fields, rows)
    left = sum(r["label"].strip() not in VALID for r in rows)
    print(f"\nSaved. {left} rows still unlabeled." if left else "\nAll rows labeled. Now run: python -m researchscout.cli eval")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Your labels so far are saved.")
