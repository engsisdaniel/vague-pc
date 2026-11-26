"""Download the REPID annotations used in the analysis (about 1.8 GB, no images).

The revision is pinned in vaguepc/config.py (REPID_REVISION), so that every run uses the
same data. Files go to data/repid/ (or to $VAGUEPC_DATA).

Usage
-----
    pip install "huggingface_hub[hf_xet]"
    python scripts/download_data.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaguepc import config as C  # noqa: E402


def main():
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit('huggingface_hub is required: pip install "huggingface_hub[hf_xet]"')
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=C.REPID_REPO, repo_type="dataset", revision=C.REPID_REVISION,
                      local_dir=C.DATA_DIR, allow_patterns=C.REPID_FILES)
    print(f"REPID revision {C.REPID_REVISION} downloaded to {C.DATA_DIR}")


if __name__ == "__main__":
    main()
