import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen


PROJECT_KEY = "KoukeNeko/Project-Key/08ab3aad7f36ddd7f04dfe21d164695f4cc10bd3"
WM = "wasi-master/wmkeyboard-data/95c641e666798741f74d0f5c86fc0a2109d7040f"
SOURCES = {
    PROJECT_KEY: {
        "LICENSE": "110c3df8462f502a56998e5295fac7dcc547ab2a149d808d2a82342576cbe8ca",
        "tests/fair/README.md": "dcfbf37ae2e531180658d4a9adee0fdf69e08cde8db270bea8e0b5cff16f87fd",
        "tests/fair/fresh-2026-12-c.tsv": "8eb3a7c47adea248cd6f3f8a5ed507ca8fba835bac9396c2455bfd38f0c5cacb",
        "tests/fair/fresh-2026-12-c-written.tsv": "0cc6ad9d177cf104c988e0673dd1a4228ec23c2a6faea10a27b3f5d01adf56ba",
        "tests/fair/fresh-2026-12-c-wiki.tsv": "e073bd0c6c855c2b38c26da78c28d8905dbec11706d7a30480b35eb9735742e8",
    },
    WM: {
        "LICENSE": "546660fbf66e930b4eef9528309460d971640825b6af2cae84b8afd105be398b",
        "cjk/README.md": "85b1ffba7c59d28604022244d77fc0b2c7293ec738a479e2f39a3e12fad679ff",
        "cjk/eval/pinyin_eval.tsv": "9ffda3d97148292277696a014c9923097ed516272311eeb6cad884300e94c3ec",
    },
}


@dataclass(frozen=True)
class Case:
    file: str
    line: int
    case_id: str
    category: str
    source: str
    gold: str
    reading: str
    keys: int


def fetch(repo: str, cache: Path, dest: Path) -> dict[str, str]:
    files = {}
    for name, expected in SOURCES[repo].items():
        path = cache / repo / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(f"https://raw.githubusercontent.com/{repo}/{name}", timeout=60) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}; do not use this source")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if name.endswith(".tsv"):
            files[name] = data.decode("utf-8")
        else:
            notice = dest / "notices" / repo.split("/")[1] / name
            notice.parent.mkdir(parents=True, exist_ok=True)
            notice.write_bytes(data)
    return files


def project_key(files: dict[str, str]) -> list[Case]:
    cases = []
    for name, text in files.items():
        lines = text.splitlines()
        if lines[0] != "id\tregister\tsource\ttext_before\tsentence\tzhuyin\tprofile":
            raise ValueError(f"Unexpected columns in {name}")
        for i, line in enumerate(lines[1:], 2):
            uid, category, source, _, gold, reading, _ = line.split("\t")
            parts = reading.split()
            if (not uid or not source or not re.fullmatch("[一-鿿]+", gold) or len(parts) != len(gold)
                    or not all(re.fullmatch("[ㄅ-ㄩ]{1,3}[ˊˇˋ˙]?", s) for s in parts)):
                raise ValueError(f"Invalid Project Key row {name}:{i}")
            keys = sum(len(s.rstrip("ˊˇˋ˙")) + 1 for s in parts)
            cases.append(Case(name, i, uid, category, source, gold, reading, keys))
    counts = Counter(r.category for r in cases)
    if len(counts) != 19 or set(counts.values()) != {300}:
        raise ValueError("Unexpected Project Key domain counts")
    return cases


def wm_keyboard(files: dict[str, str]) -> list[Case]:
    cases = []
    for name, text in files.items():
        for i, line in enumerate(text.splitlines(), 1):
            if line.startswith("#"):
                continue
            reading, _, gold, source = line.split("\t")
            if not re.fullmatch("[a-z]+", reading) or not re.fullmatch("[一-鿿]+", gold):
                raise ValueError(f"Invalid WM Keyboard row {name}:{i}")
            cases.append(Case(name, i, f"wm-{i:04}", source, source, gold, reading, len(reading)))
    if Counter(r.category for r in cases) != {"leipzig": 1500, "tatoeba": 1500}:
        raise ValueError("Unexpected WM Keyboard source counts")
    return cases


def allocate(groups: dict, count: int) -> dict:
    total = sum(map(len, groups.values()))
    quotas = {k: len(v) * count // total for k, v in groups.items()}
    order = sorted(groups, key=lambda k: (-(len(groups[k]) * count % total), k))
    for k in order[:count - sum(quotas.values())]:
        quotas[k] += 1
    return quotas


def rank(row: Case) -> bytes:
    return hashlib.sha256(f"mini-external-v1:{row.file}:{row.line}".encode()).digest()


def sample(rows: list[Case], count: int) -> list[Case]:
    domains = defaultdict(list)
    for r in rows:
        domains[r.category].append(r)
    result = []
    for domain, quota in allocate(domains, count).items():
        bands = defaultdict(list)
        for r in domains[domain]:
            bands[(len(r.gold) > 8) + (len(r.gold) > 16)].append(r)
        for band, n in allocate(bands, quota).items():
            result.extend(sorted(bands[band], key=rank)[:n])
    if len(result) != count:
        raise ValueError(f"Could not select {count} cases")
    return sorted(result, key=rank)


def build(dest: Path, name: str, cases: list[Case]) -> dict:
    pinyin = name == "wm-pinyin"
    if len({r.gold for r in cases}) != len(cases):
        raise ValueError(f"Duplicate targets in {name}")
    full = [r for r in cases if not pinyin or r.keys <= 48]
    if len(full) != (2995 if pinyin else 5700):
        raise ValueError(f"Unexpected number of eligible cases in {name}")
    quick = sample(full, 1000)
    typing = sample([r for r in quick if pinyin or len(r.gold) <= 31], 100)
    positions = []
    stats = {}
    for label, rows in (("full", full), ("quick", quick), ("typing", typing)):
        filename = f"{name}-{label}" + (".tsv" if pinyin else ".txt")
        with (dest / filename).open("x", encoding="utf-8", newline="\n") as f:
            if pinyin:
                f.write("case_id\tscript\tpinyin\ttext\n")
            for r in rows:
                f.write(f"{r.case_id}\tzh-Hans\t{r.reading}\t{r.gold}\n" if pinyin else f"|{r.gold}|{r.reading}\n")
        positions.append({r: i for i, r in enumerate(rows, 1)})
        stats[filename] = {
            "rows": len(rows), "characters": sum(len(r.gold) for r in rows),
            "input_keys_excluding_commit": sum(r.keys for r in rows),
            "categories": dict(Counter(r.category for r in rows)),
        }
    with (dest / f"{name}-provenance.tsv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["file", "line", "case_id", "category", "source", "characters", "input_keys",
                         "full_row", "quick_row", "typing_row", "restriction"])
        for r in cases:
            restriction = ""
            if pinyin and r.keys > 48:
                restriction = "excluded: exceeds 48 Pinyin letters"
            elif not pinyin and len(r.gold) > 31:
                restriction = "engine only: exceeds 31 Zhuyin syllables"
            writer.writerow([r.file, r.line, r.case_id, r.category, r.source, len(r.gold), r.keys,
                             *(p.get(r, "") for p in positions), restriction])
    return stats


def main():
    parser = argparse.ArgumentParser(description="Build pinned evaluation-only datasets into a new directory.")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path(__file__).resolve().parents[1] / "target/external-bench")
    args = parser.parse_args()
    dest = args.out
    dest.mkdir(parents=True, exist_ok=False)
    zh = project_key(fetch(PROJECT_KEY, args.cache, dest))
    py = wm_keyboard(fetch(WM, args.cache, dest))
    manifest = {
        "purpose": "Independent evaluation only. No training, tuning or model selection. See notices/ before redistribution.",
        "sources_sha256": {f"https://raw.githubusercontent.com/{repo}/": paths for repo, paths in SOURCES.items()},
        "protocol": "Mini strict scoring, fixed profile per run. Project Key batch C dictionary readings without context; WM full Pinyin, Simplified output. Targets unchanged.",
        "attribution": "See notices/Project-Key/tests/fair/README.md and notices/wmkeyboard-data/cjk/README.md. Project Key wiki text remains CC BY-SA 4.0; see source URLs and article histories. Retain both LICENSE files and dataset-specific terms.",
        "sampling": "Full in source order. Quick from full, typing from eligible quick. Largest remainder by domain/source then length (<=8, 9-16, >=17). Take lowest SHA-256 of UTF-8 mini-external-v1:{file}:{line}, then order by that rank. Source lines and output data rows are 1-based, excluding output headers.",
        "datasets": {**build(dest, "project-key", zh), **build(dest, "wm-pinyin", py)},
    }
    (dest / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    for filename, stats in manifest["datasets"].items():
        print(f"{filename}: {stats['rows']} rows, {stats['input_keys_excluding_commit']} input keys")


if __name__ == "__main__":
    main()
