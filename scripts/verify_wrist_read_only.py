"""Run the existing wrist audit while refusing all frozen-output writes."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from eeg_decoder.perezblanco_wrist_audit import audit


def require_identical_existing(path, value):
    path = Path(path)
    if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != value:
        raise ValueError(f"Audit differs from the frozen record; refusing to write {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", default="outputs/perezblanco2026_wrist_20261201")
    args = parser.parse_args()
    with patch("eeg_decoder.perezblanco_wrist_audit.write_json", require_identical_existing):
        print(audit(args.directory))


if __name__ == "__main__":
    main()
