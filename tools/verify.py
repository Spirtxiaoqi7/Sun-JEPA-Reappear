"""Verify the integrity of exported records without importing any ML packages."""
import hashlib
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "SHA256SUMS.txt"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def main():
    seen = set()
    errors = []
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        value, sep, name = line.partition("  ")
        rel = pathlib.PurePosixPath(name)
        if (not sep or not re.fullmatch("[a-f0-9]{64}", value)
                or not rel.parts or rel.parts[0] != "replication"
                or ".." in rel.parts or "\\" in name or ":" in name or name in seen):
            raise SystemExit("Invalid manifest entry: " + name)
        seen.add(name)
        path = ROOT / rel
        if not path.is_file() or ROOT not in path.resolve().parents:
            errors.append("Missing or outside checkout: " + name)
        elif digest(path) != value:
            errors.append("Checksum mismatch: " + name)
    disk = {p.relative_to(ROOT).as_posix() for p in (ROOT / "replication").rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
            and p.name not in {".DS_Store", "Thumbs.db", "desktop.ini"}}
    errors.extend("Unlisted file: " + p for p in sorted(disk - seen))
    if not seen or errors:
        print("\n".join(errors), file=sys.stderr)
        raise SystemExit(1)
    print(f"OK: verified {len(seen)} files under replication/ (SHA-256).")
    print("This checks file integrity. See docs/verification.md for numerical checks.")


if __name__ == "__main__":
    main()
