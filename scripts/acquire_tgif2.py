#!/usr/bin/env python3
"""Acquire only the official TGIF/TGIF2 test archives used by the paper.

The public release is packaged as one ``tar.gz`` per split and condition, so
individual PNG retrieval is not possible.  This script deliberately downloads
only the 15 official *testing* archives needed for segmentation-mask splices,
random-mask splices, aligned originals, and masks.  It never downloads training,
validation, bounding-box-only, or fully-regenerated image archives.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import time
from dataclasses import asdict, dataclass
from http.cookiejar import CookieJar
from pathlib import Path
from typing import BinaryIO
from urllib.request import HTTPCookieProcessor, Request, build_opener

BASE_URL = "https://cloud.ilabt.imec.be"
OFFICIAL_REPOSITORY = "https://github.com/IDLabMedia/tgif-dataset"
OFFICIAL_REPOSITORY_COMMIT = "fc5c557bd1a2d49a5dabc3676a54cfc44798f4ea"
TOTAL_EXPECTED_BYTES = 15_664_391_924


@dataclass(frozen=True)
class Archive:
    group: str
    share_token: str
    share_name: str
    remote_path: str
    expected_bytes: int
    expected_sha256: str

    @property
    def local_relative_path(self) -> str:
        return f"{self.group}/{self.remote_path}"


ARCHIVES = (
    Archive(
        "tgif",
        "xEeAzrY7ES9KA8o",
        "tgif-images",
        "orig/orig_testing.tar.gz",
        806_962_390,
        "8020c2f2080b349f68b9c22d4594c0df0d0722255bba981bdf18b47c291df52c",
    ),
    Archive(
        "tgif",
        "xEeAzrY7ES9KA8o",
        "tgif-images",
        "masks/masks_testing.tar.gz",
        5_272_350,
        "420f010647cd670545db894b02f17deaa1e1fc4ec1a802b5cd9e7a530fc89ce8",
    ),
    Archive(
        "tgif",
        "xEeAzrY7ES9KA8o",
        "tgif-images",
        "sd2-sp/sd2-sp_testing.tar.gz",
        2_040_575_228,
        "c346af3cb85b00ac2b944d2e47e71d0e531652142ea844b63c337f95671b82aa",
    ),
    Archive(
        "tgif",
        "xEeAzrY7ES9KA8o",
        "tgif-images",
        "ps-sp/ps-sp_testing.tar.gz",
        1_966_947_388,
        "6a64cdf3fb8969c6d32a31caa26a828d3733aee1c158e90173e11b70bd0f5bbe",
    ),
    Archive(
        "flux",
        "KG48tLZZzifC5WE",
        "tgif-flux",
        "orig-flux/orig-flux_testing.tar.gz",
        671_932_371,
        "5cd3de091fb7b7b0f93d691e2996be8f24e65ff1285f522f0ad35e58ca75b7cb",
    ),
    Archive(
        "flux",
        "KG48tLZZzifC5WE",
        "tgif-flux",
        "masks-flux/masks-flux_testing.tar.gz",
        999_574,
        "0d809b9ee8e51b3b967ca7a28d775882d664d99af08933b2ec012b19d0bf3ab0",
    ),
    Archive(
        "flux",
        "KG48tLZZzifC5WE",
        "tgif-flux",
        "flux1schnell-sp/flux1schnell-sp_testing.tar.gz",
        2_044_195_451,
        "4dbce3ae716af63d94e2947ae6803faa7497795c40214f23ae5c4114dd1157f6",
    ),
    Archive(
        "flux",
        "KG48tLZZzifC5WE",
        "tgif-flux",
        "flux1dev-sp/flux1dev-sp_testing.tar.gz",
        2_035_703_844,
        "cfa6c1b8caa1c0e098a9ce7664c2b1a0dbb83c19512d788d00c3bd896090ed69",
    ),
    Archive(
        "flux",
        "KG48tLZZzifC5WE",
        "tgif-flux",
        "flux1filldev-sp/flux1filldev-sp_testing.tar.gz",
        2_015_119_542,
        "01a78887aabfe4962e5973093a8c283b7196313a6d63b40e8ddb80f301b5407b",
    ),
    Archive(
        "random",
        "GDGewtTFcHccaNj",
        "tgif-random64_60p",
        "masks-sd2/masks-sd2_testing.tar.gz",
        103_948,
        "ba0e82d2a9be8e0275f6303e25c89a16fd71616ad4a90b686ec0377991386243",
    ),
    Archive(
        "random",
        "GDGewtTFcHccaNj",
        "tgif-random64_60p",
        "masks-flux/masks-flux_testing.tar.gz",
        101_732,
        "2e35fb6d4dfdf14b60de19853e34c4f7fdef1fa56b28e5de1acbdc1ca9e6256e",
    ),
    Archive(
        "random",
        "GDGewtTFcHccaNj",
        "tgif-random64_60p",
        "sd2-sp/sd2-sp_testing.tar.gz",
        1_018_099_641,
        "08690d91e464d00a7795b14dfcb97457c8c3d646042b3af22abfa0bea5a4b2e2",
    ),
    Archive(
        "random",
        "GDGewtTFcHccaNj",
        "tgif-random64_60p",
        "flux1schnell-sp/flux1schnell-sp_testing.tar.gz",
        1_031_204_071,
        "f7a2b3a6f83ba80539a45ccfa506df3a17918f49002829486e8bb04f76942d37",
    ),
    Archive(
        "random",
        "GDGewtTFcHccaNj",
        "tgif-random64_60p",
        "flux1dev-sp/flux1dev-sp_testing.tar.gz",
        1_018_290_375,
        "6025f6a0d5d004f943eb343fea058e3af9c7ac03eec1928242b74627da1992df",
    ),
    Archive(
        "random",
        "GDGewtTFcHccaNj",
        "tgif-random64_60p",
        "flux1filldev-sp/flux1filldev-sp_testing.tar.gz",
        1_008_884_019,
        "839436d1179aa641b3c7f4cd1b6434796e6da0d4a4de0c197ed006adb4155d14",
    ),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_archive(path: Path, archive: Archive) -> None:
    if path.stat().st_size != archive.expected_bytes:
        raise RuntimeError(f"archive has wrong size: {path}")
    observed = sha256_file(path)
    if observed != archive.expected_sha256:
        raise RuntimeError(
            f"archive checksum mismatch for {archive.remote_path}: "
            f"{observed} != {archive.expected_sha256}"
        )


def public_session(token: str):
    jar = CookieJar()
    opener = build_opener(HTTPCookieProcessor(jar))
    page = opener.open(f"{BASE_URL}/index.php/s/{token}").read().decode("utf-8")
    match = re.search(r'<head data-requesttoken="([^"]+)"', page)
    if not match:
        raise RuntimeError(f"could not resolve Nextcloud request token for {token}")
    return opener, html.unescape(match.group(1))


def copy_response(response: BinaryIO, handle: BinaryIO) -> int:
    copied = 0
    while True:
        block = response.read(8 << 20)
        if not block:
            break
        handle.write(block)
        copied += len(block)
    return copied


def download_archive(archive: Archive, root: Path, opener, request_token: str) -> Path:
    output = root / archive.local_relative_path
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_file():
        verify_archive(output, archive)
        return output
    partial = output.with_suffix(output.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {
        "X-Requested-With": "XMLHttpRequest",
        "requesttoken": request_token,
    }
    if offset:
        headers["Range"] = f"bytes={offset}-"
    url = f"{BASE_URL}/public.php/dav/files/{archive.share_token}/{archive.remote_path}"
    request = Request(url, headers=headers)
    with opener.open(request, timeout=180) as response:
        status = int(getattr(response, "status", response.getcode()))
        if offset and status != 206:
            offset = 0
            mode = "wb"
        else:
            mode = "ab" if offset else "wb"
        with partial.open(mode) as handle:
            copied = copy_response(response, handle)
    observed = partial.stat().st_size
    if observed != archive.expected_bytes:
        raise RuntimeError(
            f"incomplete archive {archive.remote_path}: {observed} != {archive.expected_bytes} "
            f"(copied {copied})"
        )
    verify_archive(partial, archive)
    partial.replace(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if sum(row.expected_bytes for row in ARCHIVES) != TOTAL_EXPECTED_BYTES:
        raise AssertionError("archive byte total constant is inconsistent")

    sessions = {}
    records = []
    started = time.time()
    for index, archive in enumerate(ARCHIVES, start=1):
        if archive.share_token not in sessions:
            sessions[archive.share_token] = public_session(archive.share_token)
        opener, request_token = sessions[archive.share_token]
        print(
            f"[{index:02d}/{len(ARCHIVES)}] {archive.remote_path} "
            f"({archive.expected_bytes / 2**30:.2f} GiB)",
            flush=True,
        )
        path = download_archive(archive, root, opener, request_token)
        records.append(
            {
                **asdict(archive),
                "local_relative_path": path.relative_to(root).as_posix(),
                "observed_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    manifest = {
        "schema_version": 1,
        "dataset": "TGIF2",
        "scope": "official testing archives required for the supplied-splice transfer experiment",
        "official_repository": OFFICIAL_REPOSITORY,
        "official_repository_commit": OFFICIAL_REPOSITORY_COMMIT,
        "exclusions": ["training", "validation", "bounding-box-only", "fully-regenerated"],
        "archive_count": len(records),
        "total_bytes": sum(int(row["observed_bytes"]) for row in records),
        "seconds": time.time() - started,
        "archives": records,
    }
    (root / "download_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {key: manifest[key] for key in ("archive_count", "total_bytes", "seconds")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
