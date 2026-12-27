import argparse
from pathlib import Path


def reverse_variants(source: str) -> list[str]:
    mappings: dict[str, list[str]] = {}
    preferred: dict[str, str] = {}
    for line in source.splitlines():
        if line.startswith("# @reverse-prefer:"):
            fields = line.split(":", 1)[1].split()
            if len(fields) not in (1, 2):
                raise ValueError("Invalid reverse preference")
            preferred[fields[0]] = fields[-1]
        elif line and not line.startswith("#"):
            key, values = line.split("\t")
            for variant in values.split(" "):
                mappings.setdefault(variant, []).append(key)

    for variant, first in preferred.items():
        options = mappings[variant]
        options.remove(first)
        options.insert(0, first)
    return [f"{key}\t{' '.join(mappings[key])}" for key in sorted(mappings)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild TWVariantsRev.txt offline for OpenCC ver.1.4.2.")
    parser.add_argument("reference", type=Path, help="OpenCC's TWVariantsRev.ocd2 exported as text with opencc_dict")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parents[1] / "data" / "opencc"
    rows = reverse_variants((folder / "TWVariants.txt").read_text(encoding="utf-8"))
    if rows != sorted(args.reference.read_text(encoding="utf-8").splitlines()):
        raise ValueError("TWVariantsRev differs from the upstream dictionary")

    notice = "# Derived by BopoMola Mini from OpenCC ver.1.4.2 TWVariants.txt (Apache-2.0).\n"
    (folder / "TWVariantsRev.txt").write_bytes((notice + "\n".join(rows) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
