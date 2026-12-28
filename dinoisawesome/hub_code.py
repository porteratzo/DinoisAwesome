"""Pinned DINOv3 model code for ``torch.hub``, and a copy of it kept next to the weights.

``torch.hub.load("facebookresearch/dinov3", ...)`` follows the repository's main branch and asks
GitHub about it on every load. ``DinoEncoder`` loads the commit pinned here instead. When the
weights directory holds a copy of that commit (made by ``fetch_dinov3_code``), it is loaded from
there and nothing touches the network or the user's torch hub cache, which is what an offline PC
or a sandboxed service needs::

    dinov3-code data/dino_weights
"""

from __future__ import annotations

import argparse
import logging
import shutil
import tempfile
import zipfile
from pathlib import Path

import torch

_log = logging.getLogger(__name__)

DINOV3_REPO = "facebookresearch/dinov3"
# Moving this is a deliberate change: compare features before and after, then re-run
# fetch_dinov3_code on every install.
DINOV3_COMMIT = "6876159a11b4df116f30f667f8c9888617df0751"


def dinov3_code_dir(weights_dir: str | Path) -> Path:
    """Where the copy of the pinned DINOv3 code lives inside *weights_dir*."""
    return Path(weights_dir) / f"dinov3-{DINOV3_COMMIT}"


def fetch_dinov3_code(weights_dir: str | Path) -> Path:
    """Download the pinned DINOv3 code into *weights_dir* unless it is there; return its directory.

    The copy includes Meta's ``LICENSE.md``, which the DINOv3 licence requires to travel with it.
    """
    target = dinov3_code_dir(weights_dir)
    if (target / "hubconf.py").is_file():
        _log.info("DINOv3 code already present: %s", target)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{DINOV3_REPO}/archive/{DINOV3_COMMIT}.zip"
    # Unpack beside the target, then rename: an interrupted download never leaves a half copy.
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".dinov3-") as tmp:
        archive = Path(tmp) / "code.zip"
        _log.info("Downloading %s", url)
        torch.hub.download_url_to_file(url, str(archive), progress=False)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(tmp)
        if target.exists():  # a directory without hubconf.py is not a usable copy
            shutil.rmtree(target)
        (Path(tmp) / target.name).rename(target)
    _log.info("DINOv3 code ready: %s", target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy the pinned DINOv3 code next to the weights.")
    parser.add_argument("weights_dir", type=Path, help="directory holding the dinov3_*.pth files")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fetch_dinov3_code(args.weights_dir)


if __name__ == "__main__":
    main()
