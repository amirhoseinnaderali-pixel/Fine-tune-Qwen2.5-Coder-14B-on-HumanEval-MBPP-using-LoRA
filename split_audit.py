"""Prepare audited supervised training data. Never train on benchmark test rows."""
import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

MBPP = "google-research-datasets/mbpp"
HUMAN = "evalplus/humanevalplus"


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalise(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def field(row, *names):
    for name in names:
        value = row.get(name)
        if isinstance(value, str) and value.strip():
            return value
    raise ValueError(f"Missing text field from {names}")


def prepare(mbpp, human):
    seen = {}
    evidence = []
    output = {"train": [], "validation": []}
    for name, split, rows in [
        (MBPP, "train", mbpp["train"]),
        (MBPP, "validation", mbpp["validation"]),
        (MBPP, "test", mbpp["test"]),
        (HUMAN, "test", human["test"]),
    ]:
        if not len(rows):
            raise ValueError(f"Empty {name} {split}")
        for row in rows:
            task = row.get("task_id")
            if task is None or not str(task).strip():
                raise ValueError("Missing task ID")
            key = f"{name}:{str(task).strip()}"
            prompt = field(row, "prompt", "text", "description")
            answer = field(row, "code", "canonical_solution", "solution")
            fingerprints = {"id": key, "prompt": digest(normalise(prompt)),
                            "solution": digest(answer.strip().replace("\r\n", "\n"))}
            for kind, value in fingerprints.items():
                if (kind, value) in seen:
                    raise ValueError(f"Duplicate {kind} at {key} ({split}) and {seen[kind, value]}")
                seen[kind, value] = (key, split)
            evidence.append(dict(split=split, **fingerprints))
            if split in output and name == MBPP:
                output[split].append({"messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": answer}]})
    return output, evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mbpp-revision", required=True)
    parser.add_argument("--humaneval-revision", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    revisions = {MBPP: args.mbpp_revision, HUMAN: args.humaneval_revision}
    if not all(re.fullmatch("[a-f0-9]{40}", v) for v in revisions.values()):
        parser.error("Provide full dataset repository commit IDs")
    from datasets import load_dataset
    mbpp = load_dataset(MBPP, "sanitized", revision=revisions[MBPP])
    human = load_dataset(HUMAN, revision=revisions[HUMAN])
    output, records = prepare(mbpp, human)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {"revisions": revisions, "mbpp_config": "sanitized", "tasks": records,
                "files": {}}
    for key, rows in output.items():
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        filename = f"{key}.jsonl"
        (args.out / filename).write_bytes(data.encode("utf-8"))
        manifest["files"][filename] = {"count": len(rows), "sha256": digest(data)}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
