# Dataset inputs (download locally)

The original archive does not include raw photographs or reference masks. From the repository root, run `python src/acquire_data.py --destination data` and then `python src/prepare_data.py --data-root data --output research`. The pinned upstream revisions are in `src/acquire_data.py` and `research/reference_manifest.json`. See `research/UAV75_README.md`, `research/UAV75_LICENSE`, `research/DEEPCRACK_README.md` and `research/CFD_README.md` for source attribution and terms. CrackForest is restricted to non-commercial research.
