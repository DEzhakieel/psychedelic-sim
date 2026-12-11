"""Extract scale-free EEG features from public psychedelic datasets.

The script streams one recording at a time, computes the features defined in
:mod:`psychedelic_sim.eeg_features`, and appends a row to a resumable CSV. Raw
files are deleted after each recording unless ``--keep-raw`` is given, so the
total disk footprint stays close to one session.

Datasets
--------
``psilocybin``
    PsiConnect (NEMAR ``on006110``). Sessions ``ses-01`` (placebo) and
    ``ses-02`` (19 mg psilocybin) are paired by participant. The block order
    differs across participants, and the first block is not always resting
    state (some sessions start with video). The script therefore reads the
    event markers and uses the longest marked ``Resting_state`` block, trimmed
    by 20 s at each edge and capped at 260 s.

``dmt``
    Inhaled DMT in natural settings (NEMAR ``nm001094``). ``task-ec`` is the
    eyes-closed baseline and ``task-dmt`` the acute condition. The central
    60-540 s of each recording is used; the recordings have no usable task
    markers for a narrower window.

``ayahuasca``
    Schenberg et al. (2015), Harvard Dataverse ``doi:10.7910/DVN/VVE6QC``.
    Only processed spectra are deposited (63 channels, 1-30 Hz, six ten-minute
    windows). The placebo condition is T0; the drug condition is the mean of
    the 50, 75, 100 and 125 minute windows. Time-domain features (LZ and
    coherence) are unavailable for this dataset.

Usage
-----
    python scripts/fetch_features.py --dataset ayahuasca
    python scripts/fetch_features.py --dataset psilocybin --limit 3
    python scripts/fetch_features.py --dataset all --output features/features.csv

The script is resumable: an existing output file is read first and keys of the
form ``(dataset, drug, subject, condition)`` are skipped. Delete the CSV to
recompute from scratch. MNE is only required for the NEMAR datasets and is
installed with ``pip install -e ".[eeg]"``.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from psychedelic_sim.eeg_features import (  # noqa: E402
    FEATURE_NAMES,
    FeatureSet,
    region_for_channel,
    spectral_shape,
    timeseries_features,
)

USER_AGENT = "psychedelic-sim/0.13 (academic EEG feature extraction)"
NEMAR = "https://data.nemar.org"
DATAVERSE = "https://dataverse.harvard.edu"

BASE_COLUMNS: tuple[str, ...] = (
    "dataset",
    "drug",
    "subject",
    "condition",
)
METADATA_COLUMNS: tuple[str, ...] = ("n_samples", "fs", "window", "source")
COLUMNS: tuple[str, ...] = BASE_COLUMNS + FEATURE_NAMES + METADATA_COLUMNS

# Resting-block selection for PsiConnect: trim the marked block at each edge
# and cap the analysis window. The block order varies by participant, so a
# fixed offset from recording onset is not safe.
RESTING_MARGIN = 20.0
RESTING_MAX_SECONDS = 260.0
# Central window (seconds) used for both DMT tasks.
DMT_WINDOW = (60.0, 540.0)
# Ayahuasca timepoints (0 = baseline, then 25, 50, 75, 100, 125 min).
AYAHUASCA_BASELINE = (0,)
AYAHUASCA_DRUG = (2, 3, 4, 5)

PSILOCYBIN_SESSIONS = (("ses-01", "placebo"), ("ses-02", "drug"))
DMT_TASKS = (("task-ec", "placebo"), ("task-dmt", "drug"))


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------


def _request(url: str) -> urllib.request.Request:
    return urllib.request.Request(url, headers={"User-Agent": USER_AGENT})


def fetch_bytes(url: str, *, timeout: float = 180.0, retries: int = 4) -> bytes:
    """Fetch a small resource, retrying transient failures."""

    last: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(_request(url), timeout=timeout) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            last = error
            time.sleep(2.0**attempt)
    raise RuntimeError(f"failed to fetch {url}: {last}")


def fetch_text(url: str, **kwargs) -> str:
    return fetch_bytes(url, **kwargs).decode("utf-8")


def download(
    url: str,
    destination: Path,
    *,
    expected_size: int | None = None,
    timeout: float = 600.0,
    retries: int = 4,
) -> Path:
    """Download a file, skipping it when a complete copy already exists."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if expected_size is None or destination.stat().st_size == expected_size:
            return destination
        destination.unlink()

    last: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(_request(url), timeout=timeout) as response:
                temporary = destination.with_suffix(destination.suffix + ".part")
                with temporary.open("wb") as handle:
                    shutil.copyfileobj(response, handle, length=1024 * 1024)
                if expected_size is not None and temporary.stat().st_size != expected_size:
                    raise RuntimeError(
                        f"size mismatch for {url}: "
                        f"{temporary.stat().st_size} != {expected_size}"
                    )
                temporary.replace(destination)
            return destination
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            last = error
            if destination.exists():
                destination.unlink()
            time.sleep(2.0**attempt)
    raise RuntimeError(f"failed to download {url}: {last}")


def nemar_children(dataset: str, path: str = "") -> list[dict]:
    suffix = path.strip("/") + "/" if path.strip("/") else ""
    url = f"{NEMAR}/{dataset}/latest/{urllib.parse.quote(suffix)}"
    payload = json.loads(fetch_bytes(url).decode("utf-8"))
    return list(payload.get("children", []))


def nemar_participants(dataset: str) -> list[str]:
    text = fetch_text(f"{NEMAR}/{dataset}/latest/participants.tsv")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    return [line.split("\t")[0].strip() for line in lines[1:] if line.split("\t")[0].strip()]


def nemar_url(dataset: str, path: str) -> str:
    return f"{NEMAR}/{dataset}/latest/{urllib.parse.quote(path.lstrip('/'))}"


def resting_window_from_events(
    events_text: str,
    *,
    margin: float = RESTING_MARGIN,
    max_seconds: float = RESTING_MAX_SECONDS,
    min_seconds: float = 20.0,
) -> tuple[float, float] | None:
    """Choose the longest marked resting-state block from a BIDS events table.

    PsiConnect blocks are marked by a start and end event with the same label,
    but the block order differs across participants and sessions; the first
    block is not always resting state. Markers are paired in order, implausible
    pairs are discarded, and the longest pair is trimmed at both edges.
    """

    rows = list(
        csv.reader(events_text.lstrip("\ufeff").splitlines(), delimiter="\t")
    )
    if len(rows) < 2:
        return None
    header = [name.strip().lower() for name in rows[0]]
    try:
        onset_index = header.index("onset")
        label_index = header.index("trial_type")
    except ValueError:
        return None

    entries: list[tuple[float, str]] = []
    for row in rows[1:]:
        if len(row) <= max(onset_index, label_index):
            continue
        label = row[label_index].strip()
        if label.startswith(("New Segment", "Comment", "Bad Interval")):
            continue
        try:
            onset = float(row[onset_index])
        except ValueError:
            continue
        entries.append((onset, label))

    # Require the start and end resting markers to be adjacent condition
    # markers. A different condition between them means the block is
    # interrupted or the marker stream is unreliable, so it is skipped.
    pairs = [
        (entries[index][0], entries[index + 1][0])
        for index in range(len(entries) - 1)
        if entries[index][1].startswith("Resting_state")
        and entries[index + 1][1].startswith("Resting_state")
        and entries[index + 1][0] - entries[index][0] >= min_seconds
    ]
    if not pairs:
        return None
    start, stop = max(pairs, key=lambda pair: pair[1] - pair[0])
    edge = min(margin, 0.1 * (stop - start))
    start += edge
    stop -= edge
    if stop - start > max_seconds:
        excess = (stop - start) - max_seconds
        start += excess / 2.0
        stop -= excess / 2.0
    return start, stop


# ---------------------------------------------------------------------------
# Row handling
# ---------------------------------------------------------------------------


def existing_keys(path: Path) -> set[tuple[str, str, str, str]]:
    if not path.exists():
        return set()
    keys: set[tuple[str, str, str, str]] = set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            key = tuple(
                str(row.get(column, "")).strip() for column in BASE_COLUMNS
            )
            if all(key):
                keys.add(key)  # type: ignore[arg-type]
    return keys


def append_row(
    path: Path,
    row: dict,
    fieldnames: Sequence[str] = COLUMNS,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()


def make_row(
    *,
    dataset: str,
    drug: str,
    subject: str,
    condition: str,
    features: FeatureSet,
    fs: float,
    n_samples: int,
    window: str,
    source: str,
) -> dict:
    row = {
        "dataset": dataset,
        "drug": drug,
        "subject": subject,
        "condition": condition,
        "n_samples": n_samples,
        "fs": f"{fs:.6g}",
        "window": window,
        "source": source,
    }
    for name in FEATURE_NAMES:
        value = features.get(name)
        row[name] = "" if value is None else f"{value:.10g}"
    return row


# ---------------------------------------------------------------------------
# EEG loading
# ---------------------------------------------------------------------------


def require_mne():
    try:
        import mne  # noqa: F401
    except ImportError as error:  # pragma: no cover - depends on environment
        raise SystemExit(
            "MNE is required for the NEMAR datasets. Install it with "
            '`pip install -e ".[eeg]"`.'
        ) from error
    import mne

    return mne


def clean_channels(
    data: np.ndarray, channels: Sequence[str]
) -> tuple[np.ndarray, list[str], list[str]]:
    """Drop non-finite or wildly scaled channels relative to the median."""

    values = np.asarray(data, dtype=float)
    names = list(channels)
    stds = np.nanstd(values, axis=0)
    finite = np.isfinite(stds) & (stds > 0.0)
    kept = finite.copy()
    if finite.any():
        median = float(np.median(stds[finite]))
        if median > 0.0:
            kept &= stds > 0.1 * median
            kept &= stds < 10.0 * median
    if int(kept.sum()) < min(4, values.shape[1]):
        kept = finite
    dropped = [name for name, keep in zip(names, kept) if not keep]
    indices = np.flatnonzero(kept)
    return values[:, indices], [names[index] for index in indices], dropped


def preprocess_recording(
    path: Path,
    reader: Callable[..., object],
    *,
    window: tuple[float, float],
    target_fs: float = 250.0,
    band: tuple[float, float] = (1.0, 45.0),
) -> tuple[np.ndarray, float, list[str], list[str]]:
    """Load, filter, resample and crop one recording."""

    mne = require_mne()
    raw = reader(str(path), preload=True, verbose="ERROR")
    raw.pick(picks="eeg", exclude=[])
    if raw.info["sfreq"] > target_fs:
        raw.resample(target_fs, verbose="ERROR")
    raw.filter(band[0], band[1], fir_design="firwin", verbose="ERROR")

    duration = float(raw.times[-1])
    start, stop = window
    if stop > duration:
        stop = duration
    if start >= stop or stop - start < 10.0:
        start = max(0.0, 0.1 * duration)
        stop = min(duration, duration - 0.1 * duration)
    raw.crop(tmin=start, tmax=stop)

    data = raw.get_data().T
    data, channels, dropped = clean_channels(data, raw.ch_names)
    return data, float(raw.info["sfreq"]), channels, dropped


def features_from_recording(
    path: Path,
    reader: Callable[..., object],
    *,
    window: tuple[float, float],
    max_channels: int = 32,
) -> tuple[FeatureSet, float, int, list[str]]:
    require_mne()  # fail before spending time on the download
    data, fs, channels, dropped = preprocess_recording(path, reader, window=window)
    regions = [region_for_channel(name) for name in channels]
    features = timeseries_features(
        data,
        fs,
        regions=regions,
        max_channels=max_channels,
    )
    return features, fs, int(data.shape[0]), dropped


# ---------------------------------------------------------------------------
# Dataset: PsiConnect psilocybin
# ---------------------------------------------------------------------------


def process_psilocybin(
    *,
    sink: Callable[[dict], None],
    keys: set[tuple[str, str, str, str]],
    work: Path,
    limit: int | None,
    keep_raw: bool,
    dry_run: bool,
) -> tuple[int, int]:
    dataset = "on006110"
    drug = "psilocybin"
    if not dry_run:
        require_mne()
    subjects = nemar_participants(dataset)
    if limit is not None:
        subjects = subjects[:limit]

    done = skipped = 0
    for subject in subjects:
        for session, condition in PSILOCYBIN_SESSIONS:
            key = (dataset, drug, subject, condition)
            if key in keys:
                skipped += 1
                continue
            remote_dir = f"{subject}/{session}/eeg"
            try:
                children = nemar_children(dataset, remote_dir)
            except Exception as error:
                print(f"  ! {subject} {session}: listing failed: {error}")
                continue
            vhdr = next(
                (
                    child
                    for child in children
                    if child.get("kind") == "file"
                    and str(child.get("name", "")).endswith("_eeg.vhdr")
                ),
                None,
            )
            if vhdr is None:
                print(f"  ! {subject} {session}: no .vhdr found")
                continue
            name = str(vhdr["name"])
            stem = name[: -len(".vhdr")]
            wanted = [vhdr]
            for extension in (".eeg", ".vmrk"):
                companion = next(
                    (
                        child
                        for child in children
                        if child.get("name") == stem + extension
                    ),
                    None,
                )
                if companion is not None:
                    wanted.append(companion)

            urls = [
                nemar_url(dataset, f"{remote_dir}/{child['name']}") for child in wanted
            ]
            events_name = f"{subject}_{session}_task-series_events.tsv"
            events_url = nemar_url(dataset, f"{remote_dir}/{events_name}")
            try:
                resting = resting_window_from_events(fetch_text(events_url))
            except Exception as error:
                print(f"  ! {subject} {session}: could not read events: {error}")
                continue
            if resting is None:
                print(f"  ! {subject} {session}: no resting-state block found")
                continue
            if dry_run:
                print(
                    f"  {subject} {session} ({condition}): "
                    f"rest {resting[0]:.0f}-{resting[1]:.0f}s; {urls[0]}"
                )
                done += 1
                continue

            local_dir = work / dataset / subject / session
            try:
                paths = []
                for child, url in zip(wanted, urls):
                    destination = local_dir / str(child["name"])
                    print(f"  {subject} {session}: {child['name']} ({child.get('size', '?')} B)")
                    paths.append(
                        download(
                            url,
                            destination,
                            expected_size=child.get("size"),
                        )
                    )
                vhdr_path = next(path for path in paths if path.suffix == ".vhdr")
                features, fs, n_samples, dropped = features_from_recording(
                    vhdr_path,
                    require_mne().io.read_raw_brainvision,
                    window=resting,
                )
                row = make_row(
                    dataset=dataset,
                    drug=drug,
                    subject=subject,
                    condition=condition,
                    features=features,
                    fs=fs,
                    n_samples=n_samples,
                    window=f"rest {resting[0]:.0f}-{resting[1]:.0f}s",
                    source=f"NEMAR {dataset} {session}",
                )
                sink(row)
                done += 1
                if dropped:
                    print(f"    dropped {len(dropped)} channels: {', '.join(dropped[:6])}")
            except Exception:
                print(f"  ! {subject} {session} failed:")
                print(traceback.format_exc())
            finally:
                if not keep_raw:
                    shutil.rmtree(local_dir, ignore_errors=True)
    return done, skipped


# ---------------------------------------------------------------------------
# Dataset: inhaled DMT
# ---------------------------------------------------------------------------


def process_dmt(
    *,
    sink: Callable[[dict], None],
    keys: set[tuple[str, str, str, str]],
    work: Path,
    limit: int | None,
    keep_raw: bool,
    dry_run: bool,
) -> tuple[int, int]:
    dataset = "nm001094"
    drug = "dmt"
    if not dry_run:
        require_mne()
    subjects = nemar_participants(dataset)
    if limit is not None:
        subjects = subjects[:limit]

    done = skipped = 0
    for subject in subjects:
        try:
            children = nemar_children(dataset, f"{subject}/eeg")
        except Exception as error:
            print(f"  ! {subject}: listing failed: {error}")
            continue
        for task, condition in DMT_TASKS:
            key = (dataset, drug, subject, condition)
            if key in keys:
                skipped += 1
                continue
            expected_name = f"{subject}_{task}_eeg.bdf"
            child = next(
                (
                    item
                    for item in children
                    if item.get("name") == expected_name
                ),
                None,
            )
            if child is None:
                print(f"  ! {subject} {task}: {expected_name} not found")
                continue
            url = nemar_url(dataset, f"{subject}/eeg/{expected_name}")
            if dry_run:
                print(f"  {subject} {task} ({condition}): {url}")
                done += 1
                continue
            local_dir = work / dataset / subject
            try:
                print(f"  {subject} {task}: {expected_name} ({child.get('size', '?')} B)")
                path = download(
                    url,
                    local_dir / expected_name,
                    expected_size=child.get("size"),
                )
                features, fs, n_samples, dropped = features_from_recording(
                    path,
                    require_mne().io.read_raw_bdf,
                    window=DMT_WINDOW,
                )
                row = make_row(
                    dataset=dataset,
                    drug=drug,
                    subject=subject,
                    condition=condition,
                    features=features,
                    fs=fs,
                    n_samples=n_samples,
                    window=f"{DMT_WINDOW[0]:g}-{DMT_WINDOW[1]:g}s",
                    source=f"NEMAR {dataset} {task}",
                )
                sink(row)
                done += 1
                if dropped:
                    print(f"    dropped {len(dropped)} channels: {', '.join(dropped[:6])}")
            except Exception:
                print(f"  ! {subject} {task} failed:")
                print(traceback.format_exc())
            finally:
                if not keep_raw:
                    shutil.rmtree(local_dir, ignore_errors=True)
    return done, skipped


# ---------------------------------------------------------------------------
# Dataset: ayahuasca processed spectra
# ---------------------------------------------------------------------------


def _mat_struct(path: Path):
    import scipy.io

    payload = scipy.io.loadmat(str(path))
    return payload["data_all_mean"][0, 0]


def _mat_labels(struct) -> list[str]:
    return [
        str(np.asarray(item).ravel()[0])
        for item in np.asarray(struct["label"]).ravel()
    ]


def process_ayahuasca(
    *,
    sink: Callable[[dict], None],
    keys: set[tuple[str, str, str, str]],
    work: Path,
    limit: int | None,
    keep_raw: bool,
    dry_run: bool,
) -> tuple[int, int]:
    dataset = "doi:10.7910/DVN/VVE6QC"
    drug = "ayahuasca"
    url = f"{DATAVERSE}/api/access/datafile/2691422"
    if dry_run:
        print(f"  ayahuasca spectra: {url}")
        return 1, 0

    local = work / "dataverse" / "freqs_1-30Hz.mat"
    try:
        download(url, local, expected_size=1397366)
        struct = _mat_struct(local)
        power = np.asarray(struct["powspctrm"], dtype=float)
        freqs = np.asarray(struct["freq"], dtype=float).ravel()
    except Exception:
        print("  ! ayahuasca spectra failed:")
        print(traceback.format_exc())
        return 0, 0
    finally:
        if not keep_raw:
            shutil.rmtree(local.parent, ignore_errors=True)

    if power.ndim != 4:
        print(f"  ! unexpected ayahuasca power shape {power.shape}")
        return 0, 0
    subjects, times, channels, _ = power.shape
    count = min(subjects, limit) if limit is not None else subjects
    # Deposited values are log10 power; spectral features expect linear power.
    linear = np.power(10.0, power)

    done = skipped = 0
    for index in range(count):
        subject = f"aya-{index + 1:02d}"
        for condition, selection in (
            ("placebo", AYAHUASCA_BASELINE),
            ("drug", AYAHUASCA_DRUG),
        ):
            key = (dataset, drug, subject, condition)
            if key in keys:
                skipped += 1
                continue
            selected = linear[index, list(selection), :, :].mean(axis=0)
            mean_psd = selected.mean(axis=0)
            features = spectral_shape(freqs, mean_psd)
            sink(
                make_row(
                    dataset=dataset,
                    drug=drug,
                    subject=subject,
                    condition=condition,
                    features=features,
                    fs=0.0,
                    n_samples=0,
                    window="T0" if condition == "placebo" else "T50-125",
                    source="Dataverse freqs_1-30Hz.mat",
                )
            )
            done += 1
    return done, skipped


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run_dataset(
    name: str,
    *,
    output: Path,
    work: Path,
    limit: int | None,
    keep_raw: bool,
    dry_run: bool,
) -> tuple[int, int]:
    keys = existing_keys(output) if not dry_run else set()
    sink = lambda row: append_row(output, row)  # noqa: E731
    if name == "psilocybin":
        return process_psilocybin(
            sink=sink,
            keys=keys,
            work=work,
            limit=limit,
            keep_raw=keep_raw,
            dry_run=dry_run,
        )
    if name == "dmt":
        return process_dmt(
            sink=sink,
            keys=keys,
            work=work,
            limit=limit,
            keep_raw=keep_raw,
            dry_run=dry_run,
        )
    if name == "ayahuasca":
        return process_ayahuasca(
            sink=sink,
            keys=keys,
            work=work,
            limit=limit,
            keep_raw=keep_raw,
            dry_run=dry_run,
        )
    raise ValueError(f"unknown dataset {name}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("all", "psilocybin", "dmt", "ayahuasca"),
        default="all",
        help="dataset to process (default: all)",
    )
    parser.add_argument(
        "--output",
        default="features/features.csv",
        help="resumable feature CSV (default: features/features.csv)",
    )
    parser.add_argument(
        "--work-dir",
        default=str(Path(tempfile.gettempdir()) / "psychedelic-sim-eeg"),
        help="scratch directory for one recording at a time",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="process at most N participants per dataset (testing)",
    )
    parser.add_argument(
        "--keep-raw",
        action="store_true",
        help="keep downloaded recordings in the scratch directory",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="list planned downloads without fetching them",
    )
    args = parser.parse_args(argv)

    output = Path(args.output)
    work = Path(args.work_dir)
    datasets = (
        ("psilocybin", "dmt", "ayahuasca")
        if args.dataset == "all"
        else (args.dataset,)
    )
    grand_done = grand_skipped = 0
    for name in datasets:
        print(f"\n== {name} ==")
        try:
            done, skipped = run_dataset(
                name,
                output=output,
                work=work,
                limit=args.limit,
                keep_raw=args.keep_raw,
                dry_run=args.dry_run,
            )
        except SystemExit:
            raise
        except Exception:
            print(f"  ! {name} failed:")
            print(traceback.format_exc())
            continue
        print(f"  rows added: {done}; rows skipped: {skipped}")
        grand_done += done
        grand_skipped += skipped

    print(f"\nOutput : {output}")
    print(f"Added  : {grand_done}")
    print(f"Skipped: {grand_skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
