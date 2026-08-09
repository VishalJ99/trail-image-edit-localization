#!/usr/bin/env python3
"""Prepare a frozen TGIF2 supplied-splice transfer cohort from official archives.

Preparation is outcome-blind.  It intersects official test metadata across the
nine required conditions, orders complete sources by a pinned SHA256 rule, and
keeps a predeclared inclusive range of sources whose four supplied masks remain
evaluable on the canonical 28x28 patch grid. Archives are streamed once; only
selected assets are decoded. The default range remains the historical 1--80
confirmation cohort.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
import tarfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

OFFICIAL_REPOSITORY = "https://github.com/IDLabMedia/tgif-dataset"
OFFICIAL_REPOSITORY_COMMIT = "fc5c557bd1a2d49a5dabc3676a54cfc44798f4ea"
SELECTION_SALT = "TRAIL-TGIF2-paper-cohort-v1"
IMAGE_SIZE = 448
PATCH_SIZE = 16
GRID_SIZE = IMAGE_SIZE // PATCH_SIZE


@dataclass(frozen=True)
class Condition:
    condition_id: str
    generator: str
    mask_type: str
    crop_family: str
    metadata_relative: str
    archive_relative: str
    fake_suffix: str


CONDITIONS = (
    Condition(
        "segm_sd2",
        "SD2",
        "segmentation",
        "tgif",
        "metadata/sd2_testing.csv",
        "tgif/sd2-sp/sd2-sp_testing.tar.gz",
        "_mask_segm.png_ps_mask.png_sd2_0.png",
    ),
    Condition(
        "segm_ps",
        "Photoshop-Firefly",
        "segmentation",
        "tgif",
        "metadata/ps_testing.csv",
        "tgif/ps-sp/ps-sp_testing.tar.gz",
        "_mask_segm.png_ps_0.png",
    ),
    Condition(
        "segm_flux1schnell",
        "FLUX.1-schnell",
        "segmentation",
        "flux",
        "metadata-flux/flux1schnell_testing.csv",
        "flux/flux1schnell-sp/flux1schnell-sp_testing.tar.gz",
        "_mask_segm.png_ps_mask.png_flux1schnell_0.png",
    ),
    Condition(
        "segm_flux1dev",
        "FLUX.1-dev",
        "segmentation",
        "flux",
        "metadata-flux/flux1dev_testing.csv",
        "flux/flux1dev-sp/flux1dev-sp_testing.tar.gz",
        "_mask_segm.png_ps_mask.png_flux1dev_0.png",
    ),
    Condition(
        "segm_flux1filldev",
        "FLUX.1-filldev",
        "segmentation",
        "flux",
        "metadata-flux/flux1filldev_testing.csv",
        "flux/flux1filldev-sp/flux1filldev-sp_testing.tar.gz",
        "_mask_segm.png_ps_mask.png_flux1filldev_0.png",
    ),
    Condition(
        "random_sd2",
        "SD2",
        "random",
        "tgif",
        "metadata-random/sd2_testing.csv",
        "random/sd2-sp/sd2-sp_testing.tar.gz",
        "_mask_random.png_spliced_sd2_0.png",
    ),
    Condition(
        "random_flux1schnell",
        "FLUX.1-schnell",
        "random",
        "flux",
        "metadata-random/flux1schnell_testing.csv",
        "random/flux1schnell-sp/flux1schnell-sp_testing.tar.gz",
        "_mask_random.png_spliced_flux1schnell_0.png",
    ),
    Condition(
        "random_flux1dev",
        "FLUX.1-dev",
        "random",
        "flux",
        "metadata-random/flux1dev_testing.csv",
        "random/flux1dev-sp/flux1dev-sp_testing.tar.gz",
        "_mask_random.png_spliced_flux1dev_0.png",
    ),
    Condition(
        "random_flux1filldev",
        "FLUX.1-filldev",
        "random",
        "flux",
        "metadata-random/flux1filldev_testing.csv",
        "random/flux1filldev-sp/flux1filldev-sp_testing.tar.gz",
        "_mask_random.png_spliced_flux1filldev_0.png",
    ),
)

ORIGINAL_ARCHIVES = {
    "tgif": "tgif/orig/orig_testing.tar.gz",
    "flux": "flux/orig-flux/orig-flux_testing.tar.gz",
}
MASK_ARCHIVES = {
    ("tgif", "segmentation"): "tgif/masks/masks_testing.tar.gz",
    # Supplied FLUX *-sp files retain the ``.png_ps_mask.png`` naming and use
    # the feathered full-resolution splice masks from the original TGIF share.
    # ``masks-flux`` contains the unexpanded binary masks used by the separate
    # FLUX crop/FR products and does not cover the entire composited support.
    ("flux", "segmentation"): "tgif/masks/masks_testing.tar.gz",
    ("tgif", "random"): "random/masks-sd2/masks-sd2_testing.tar.gz",
    ("flux", "random"): "random/masks-flux/masks-flux_testing.tar.gz",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_empty(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise RuntimeError(f"output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def official_commit(metadata_root: Path) -> str:
    head = (metadata_root / ".git" / "HEAD").read_text().strip()
    if head.startswith("ref: "):
        ref = head.removeprefix("ref: ")
        loose = metadata_root / ".git" / ref
        if loose.is_file():
            return loose.read_text().strip()
        packed = metadata_root / ".git" / "packed-refs"
        for line in packed.read_text().splitlines():
            if line and not line.startswith(("#", "^")):
                value, name = line.split(" ", 1)
                if name == ref:
                    return value
        raise RuntimeError(f"could not resolve metadata git ref {ref}")
    return head


def metadata_ids(path: Path, condition: Condition) -> set[str]:
    rows = list(csv.DictReader(path.open(newline="")))
    ids: set[str] = set()
    if condition.mask_type == "segmentation":
        chosen = [
            row
            for row in rows
            if row["mask_variation"] == "segm" and row["gen_variation_id"] == "0"
        ]
        ids = {str(int(row["image_id"])) for row in chosen}
        expected = 331 if condition.crop_family == "flux" else 343
    else:
        counts = Counter(str(int(row["image_id"])) for row in rows)
        if set(counts.values()) != {3}:
            raise RuntimeError(f"random metadata multiplicity changed in {path}")
        ids = set(counts)
        expected = 343
    if len(ids) != expected:
        raise RuntimeError(
            "official metadata count changed for "
            f"{condition.condition_id}: {len(ids)} != {expected}"
        )
    return ids


def selection_key(source_id: str) -> tuple[str, int]:
    digest = hashlib.sha256(f"{SELECTION_SALT}|{source_id}".encode()).hexdigest()
    return digest, int(source_id)


def read_selected(
    archive: Path,
    wanted_basenames: set[str],
    validator: Callable[[str], bool] | None = None,
) -> dict[str, bytes]:
    found: dict[str, bytes] = {}
    regular_count = 0
    with tarfile.open(archive, "r:gz") as handle:
        for member in handle:
            if not member.isfile():
                continue
            regular_count += 1
            name = Path(member.name).name
            if validator is not None and not validator(name):
                continue
            if name in wanted_basenames:
                extracted = handle.extractfile(member)
                if extracted is None:
                    raise RuntimeError(f"could not read {member.name} from {archive}")
                if name in found:
                    raise RuntimeError(f"duplicate basename {name} in {archive}")
                found[name] = extracted.read()
    missing = sorted(wanted_basenames - set(found))
    if missing:
        raise RuntimeError(
            f"archive {archive.name} lacks {len(missing)} selected files: {missing[:5]}"
        )
    print(f"validated {archive.name}: {regular_count} files, retained {len(found)}", flush=True)
    return found


def image_array(payload: bytes, mode: str) -> np.ndarray:
    with Image.open(io.BytesIO(payload)) as image:
        return np.asarray(image.convert(mode)).copy()


def resized_rgb(array: np.ndarray) -> np.ndarray:
    image = Image.fromarray(array.astype(np.uint8), mode="RGB")
    return np.asarray(image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)).copy()


def resized_mask(array: np.ndarray) -> np.ndarray:
    if array.ndim == 3:
        if not np.array_equal(array[..., 0], array[..., 1]) or not np.array_equal(
            array[..., 0], array[..., 2]
        ):
            raise RuntimeError("supplied RGB mask channels differ")
        array = array[..., 0]
    image = Image.fromarray(array.astype(np.uint8), mode="L")
    return np.asarray(image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST)) > 127


def patch_coverage(mask: np.ndarray) -> np.ndarray:
    return (
        mask.reshape(GRID_SIZE, PATCH_SIZE, GRID_SIZE, PATCH_SIZE)
        .transpose(0, 2, 1, 3)
        .mean((2, 3))
    )


def save_png(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    value = array.astype(np.uint8) * 255 if array.dtype == bool else array.astype(np.uint8)
    Image.fromarray(value).save(path, format="PNG", optimize=False)


def write_runner_bundle(output: Path, role: str, rows: Sequence[Mapping[str, Any]]) -> None:
    bundle = output / f"{role}-bundle"
    samples_dir = bundle / "samples"
    samples_dir.mkdir(parents=True)
    samples = []
    portable_rows = []
    for rank, row in enumerate(rows, start=1):
        source_image = output / str(row[f"{role}_prepared_path"])
        image_relative = f"samples/{rank:04d}_{row['source_id']}_{role}.png"
        shutil.copy2(source_image, bundle / image_relative)
        files = {role: image_relative}
        if role == "fake":
            source_mask = output / str(row["mask_prepared_path"])
            mask_relative = f"samples/{rank:04d}_{row['source_id']}_mask.png"
            shutil.copy2(source_mask, bundle / mask_relative)
            files["mask"] = mask_relative
        samples.append(
            {
                **{
                    key: row[key]
                    for key in row
                    if key not in {"fake_prepared_path", "real_prepared_path", "mask_prepared_path"}
                },
                "selection_rank": rank,
                "split": "test",
                "files": files,
                "sha256": {key: sha256_file(bundle / value) for key, value in files.items()},
            }
        )
        if role == "fake":
            portable_rows.append(
                {
                    "sample_id": row["source_id"],
                    "source_id": row["authentic_source_id"],
                    "split": "test",
                    "image": image_relative,
                    "mask": mask_relative,
                    "condition": row["condition_id"],
                    "generator": row["generator"],
                    "mask_type": row["mask_type"],
                }
            )
    manifest = {
        "schema_version": 1,
        "phase": f"prepare-tgif2-{role}-bundle",
        "dataset": "TGIF2",
        "image_role": role,
        "split": "official-test",
        "geometry": {"image_size": IMAGE_SIZE, "patch_size": PATCH_SIZE, "grid_size": GRID_SIZE},
        "samples": samples,
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    if portable_rows:
        with (bundle / "manifest.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(portable_rows[0]))
            writer.writeheader()
            writer.writerows(portable_rows)
    (bundle / "reproduction.txt").write_text(
        "Generated from checksum-pinned official TGIF2 archives.\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument(
        "--cohort",
        type=Path,
        required=True,
        help="frozen CSV with an authentic_source_id column",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archives = args.archives.expanduser().resolve()
    metadata = args.metadata.expanduser().resolve()
    output = args.output.expanduser().resolve()
    require_empty(output)
    commit = official_commit(metadata)
    if commit != OFFICIAL_REPOSITORY_COMMIT:
        raise RuntimeError(
            f"official metadata commit changed: {commit} != {OFFICIAL_REPOSITORY_COMMIT}"
        )

    condition_ids = {
        condition.condition_id: metadata_ids(metadata / condition.metadata_relative, condition)
        for condition in CONDITIONS
    }
    complete = set.intersection(*condition_ids.values())
    if len(complete) != 331:
        raise RuntimeError(
            f"complete-condition source intersection changed: {len(complete)} != 331"
        )
    ordered = sorted(complete, key=selection_key)

    mask_bytes: dict[tuple[str, str], dict[str, bytes]] = {}
    mask_diagnostics: dict[str, dict[str, Any]] = {}
    for key, relative in MASK_ARCHIVES.items():
        family, mask_type = key
        suffix = "_mask_segm.png_ps_mask.png" if mask_type == "segmentation" else "_mask_random.png"
        wanted = {f"{source_id}{suffix}" for source_id in ordered}
        payloads = read_selected(archives / relative, wanted)
        mask_bytes[key] = payloads
        for source_id in ordered:
            raw = image_array(
                payloads[f"{source_id}{suffix}"], "RGB" if mask_type == "segmentation" else "L"
            )
            mask = resized_mask(raw)
            coverage = patch_coverage(mask)
            mask_diagnostics[f"{source_id}|{family}|{mask_type}"] = {
                "mask_fraction": float(mask.mean()),
                "positive_patches": int(np.count_nonzero(coverage >= 0.5)),
                "background_patches": int(np.count_nonzero(coverage == 0.0)),
            }

    eligible = [
        source_id
        for source_id in ordered
        if all(
            mask_diagnostics[f"{source_id}|{family}|{mask_type}"]["positive_patches"] > 0
            and mask_diagnostics[f"{source_id}|{family}|{mask_type}"]["background_patches"] > 0
            for family in ("tgif", "flux")
            for mask_type in ("segmentation", "random")
        )
    ]
    with args.cohort.expanduser().resolve().open(newline="") as handle:
        frozen_rows = list(csv.DictReader(handle))
    selected = [str(row["authentic_source_id"]) for row in frozen_rows]
    if not selected or len(set(selected)) != len(selected):
        raise RuntimeError("frozen cohort must contain unique source identifiers")
    missing_selected = sorted(set(selected) - set(eligible), key=int)
    if missing_selected:
        raise RuntimeError(f"frozen sources are no longer evaluation eligible: {missing_selected}")
    selected_count = len(selected)
    eligible_rank_by_id = {
        str(row["authentic_source_id"]): int(row.get("eligible_rank") or row["source_rank"])
        for row in frozen_rows
    }

    original_bytes: dict[str, dict[str, bytes]] = {}
    for family, relative in ORIGINAL_ARCHIVES.items():
        wanted = {f"{source_id}_orig.png" for source_id in selected}
        original_bytes[family] = read_selected(archives / relative, wanted)

    fake_bytes: dict[str, dict[str, bytes]] = {}
    for condition in CONDITIONS:
        wanted = {f"{source_id}{condition.fake_suffix}" for source_id in selected}
        fake_bytes[condition.condition_id] = read_selected(
            archives / condition.archive_relative, wanted
        )

    real_rows = []
    real_arrays: dict[tuple[str, str], np.ndarray] = {}
    for source_rank, source_id in enumerate(selected, start=1):
        eligible_rank = eligible_rank_by_id[source_id]
        for family in ("tgif", "flux"):
            name = f"{source_id}_orig.png"
            raw = image_array(original_bytes[family][name], "RGB")
            prepared = resized_rgb(raw)
            relative = f"assets/real/{family}/{source_id}.png"
            save_png(output / relative, prepared)
            real_arrays[(source_id, family)] = raw
            real_rows.append(
                {
                    "source_id": f"tgif2-{source_id}-{family}-real",
                    "authentic_source_id": source_id,
                    "cluster_id": f"tgif2-{source_id}",
                    "source_rank": source_rank,
                    "eligible_rank": eligible_rank,
                    "crop_family": family,
                    "real_prepared_path": relative,
                    "original_width": int(raw.shape[1]),
                    "original_height": int(raw.shape[0]),
                }
            )

    fake_rows = []
    geometry_records = []
    for source_rank, source_id in enumerate(selected, start=1):
        eligible_rank = eligible_rank_by_id[source_id]
        for condition in CONDITIONS:
            mask_key = (condition.crop_family, condition.mask_type)
            mask_suffix = (
                "_mask_segm.png_ps_mask.png"
                if condition.mask_type == "segmentation"
                else "_mask_random.png"
            )
            fake_name = f"{source_id}{condition.fake_suffix}"
            fake_raw = image_array(fake_bytes[condition.condition_id][fake_name], "RGB")
            real_raw = real_arrays[(source_id, condition.crop_family)]
            mask_raw = image_array(
                mask_bytes[mask_key][f"{source_id}{mask_suffix}"],
                "RGB" if condition.mask_type == "segmentation" else "L",
            )
            mask_gray = mask_raw[..., 0] if mask_raw.ndim == 3 else mask_raw
            if fake_raw.shape != real_raw.shape or mask_gray.shape != real_raw.shape[:2]:
                raise RuntimeError(
                    f"unaligned supplied splice {source_id}/{condition.condition_id}: "
                    f"fake={fake_raw.shape} real={real_raw.shape} mask={mask_gray.shape}"
                )
            changed = np.any(fake_raw != real_raw, axis=2)
            supplied_support = mask_gray > 0
            outside_changed = int(np.count_nonzero(changed & ~supplied_support))
            inside_changed = int(np.count_nonzero(changed & supplied_support))
            inside_total = int(np.count_nonzero(supplied_support))
            outside_total = int(np.count_nonzero(~supplied_support))
            inside_change_rate = inside_changed / inside_total
            outside_change_rate = outside_changed / outside_total
            # The feathered ``ps_mask`` is the actual compositing support for
            # semantic splices and must cover every changed pixel.  The public
            # random-splice products instead retain crop/preprocessing changes
            # outside their binary benchmark rectangle; the supplied mask is
            # still valid only when changes are concentrated inside it.
            strict_support_failure = condition.mask_type == "segmentation" and outside_changed != 0
            random_polarity_failure = (
                condition.mask_type == "random" and inside_change_rate <= outside_change_rate
            )
            if inside_changed == 0 or strict_support_failure or random_polarity_failure:
                raise RuntimeError(
                    f"splice/mask support mismatch {source_id}/{condition.condition_id}: "
                    f"outside_changed={outside_changed}, inside_changed={inside_changed}, "
                    f"inside_rate={inside_change_rate:.6f}, outside_rate={outside_change_rate:.6f}"
                )
            fake_prepared = resized_rgb(fake_raw)
            mask_prepared = resized_mask(mask_raw)
            fake_relative = f"assets/fake/{condition.condition_id}/{source_id}.png"
            mask_relative = (
                f"assets/mask/{condition.crop_family}_{condition.mask_type}/{source_id}.png"
            )
            save_png(output / fake_relative, fake_prepared)
            if not (output / mask_relative).is_file():
                save_png(output / mask_relative, mask_prepared)
            diagnostics = mask_diagnostics[
                f"{source_id}|{condition.crop_family}|{condition.mask_type}"
            ]
            fake_rows.append(
                {
                    "source_id": f"tgif2-{source_id}-{condition.condition_id}",
                    "authentic_source_id": source_id,
                    "cluster_id": f"tgif2-{source_id}",
                    "source_rank": source_rank,
                    "eligible_rank": eligible_rank,
                    "condition_id": condition.condition_id,
                    "generator": condition.generator,
                    "mask_type": condition.mask_type,
                    "crop_family": condition.crop_family,
                    "var_id": 0,
                    **diagnostics,
                    "real_source_id": f"tgif2-{source_id}-{condition.crop_family}-real",
                    "fake_prepared_path": fake_relative,
                    "mask_prepared_path": mask_relative,
                }
            )
            geometry_records.append(
                {
                    "authentic_source_id": source_id,
                    "condition_id": condition.condition_id,
                    "width": int(fake_raw.shape[1]),
                    "height": int(fake_raw.shape[0]),
                    "changed_pixels": int(changed.sum()),
                    "changed_inside_supplied_support": inside_changed,
                    "changed_outside_supplied_support": outside_changed,
                    "inside_support_pixels": inside_total,
                    "outside_support_pixels": outside_total,
                    "inside_change_rate": inside_change_rate,
                    "outside_change_rate": outside_change_rate,
                }
            )

    if len(fake_rows) != selected_count * len(CONDITIONS) or len(real_rows) != selected_count * 2:
        raise AssertionError(
            f"prepared count mismatch: fake={len(fake_rows)} real={len(real_rows)}"
        )
    if Counter(row["condition_id"] for row in fake_rows) != Counter(
        {condition.condition_id: selected_count for condition in CONDITIONS}
    ):
        raise AssertionError("condition balance changed")
    write_runner_bundle(output, "fake", fake_rows)
    write_runner_bundle(output, "real", real_rows)

    selection_rows = [
        {
            "eligible_rank": eligible_rank_by_id[source_id],
            "source_rank": rank,
            "authentic_source_id": source_id,
            "selection_sha256": selection_key(source_id)[0],
        }
        for rank, source_id in enumerate(selected, start=1)
    ]
    for filename, rows in (
        ("cohort.csv", selection_rows),
        ("samples.csv", fake_rows),
        ("real_controls.csv", real_rows),
        ("geometry_validation.csv", geometry_records),
    ):
        with (output / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    manifest = {
        "schema_version": 1,
        "phase": "prepare-tgif2-supplied-splice-transfer",
        "dataset": {
            "name": "TGIF2",
            "split": "official testing",
            "official_repository": OFFICIAL_REPOSITORY,
            "official_repository_commit": commit,
            "download_manifest": str((archives / "download_manifest.json").resolve()),
        },
        "selection": {
            "rule": (
                "use the frozen public cohort CSV after rechecking "
                "nine-condition completeness and mask eligibility"
            ),
            "cohort_sha256": sha256_file(args.cohort.expanduser().resolve()),
            "metadata_complete_sources": len(complete),
            "evaluation_eligible_sources": len(eligible),
            "selected_sources": len(selected),
            "selected_ids_sha256": hashlib.sha256(
                ("\n".join(selected) + "\n").encode()
            ).hexdigest(),
            "outcome_inspection": False,
        },
        "scope": {
            "var_id": 0,
            "included": [asdict(condition) for condition in CONDITIONS],
            "excluded": ["bounding-box masks", "fully-regenerated images", "var_id 1", "var_id 2"],
        },
        "preprocessing": {
            "image": "Pillow RGB bicubic resize to 448x448",
            "mask": "supplied mask, nearest resize to 448x448, threshold >127",
            "patch_labels": "positive coverage >=0.5; negative coverage ==0; mixed ignored",
        },
        "counts": {
            "fake_rows": len(fake_rows),
            "real_rows": len(real_rows),
            "conditions": len(CONDITIONS),
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (output / "reproduction.txt").write_text(
        "Generated by scripts/prepare_tgif2.py from checksum-pinned official testing archives.\n"
    )
    print(json.dumps(manifest["counts"], indent=2), flush=True)


if __name__ == "__main__":
    main()
