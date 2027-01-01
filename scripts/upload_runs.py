#!/usr/bin/env python3
"""Snapshot runs/ to a PRIVATE HuggingFace dataset -- durable, versioned, not public.

runs/ is gitignored (too big/noisy per-commit) and the raw data should not land in
the public repo yet. This tars runs/ and uploads a dated snapshot to a private HF
dataset: each run creates a new ``runs_<ts>.tar.gz`` (so uploads accumulate as
recoverable versions), and an ``index.json`` summarizing every run's headline
metrics is overwritten each time, so the dataset is browsable without downloading
the tarball.

Needs a write-capable HF token in HF_TOKEN (or HUGGINGFACE_TOKEN) and a dataset
repo id (your namespace + a name). The repo is created private on first upload.
index.json is MERGED with the existing remote index by run name (old rows kept,
new rows win on collision) so a partial snapshot never drops earlier runs; pass
--replace-index for the old overwrite-only behaviour.

A PREBUILT tarball (e.g. one archived earlier by scripts/archive_runs.sh) can be
uploaded as-is with --tarball PATH: the file is uploaded byte-identical as
runs_<ts>.tar.gz with <ts> parsed from its filename, the index rows are read from
the tarball's own members, and runs/ is neither required nor re-archived.

  # set a write token (pick one of):
  setx HF_TOKEN "hf_xxx"                       # persistent (new shells inherit it)
  $env:HF_TOKEN = 'hf_xxx'                     # current shell only
  python scripts/upload_runs.py --repo <user>/escapement-runs --note "n=50 lowcue, fixed harness"
  python scripts/upload_runs.py --dry-run      # build the tarball + index, no upload
  python scripts/upload_runs.py --repo <user>/escapement-runs --tarball escapement-runs-20270101_104610.tar.gz
"""
import argparse
import datetime
import io
import json
import os
import re
import sys
import tarfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.env import load_env

load_env()


def _repo_from_env():
    """Dataset repo id from env: a combined ESCAPE_HF_DATASET, or HF_USERNAME +
    HF_DATASET."""
    combined = os.environ.get("ESCAPE_HF_DATASET")
    if combined:
        return combined
    user = (os.environ.get("HF_USERNAME") or "").strip()
    ds = (os.environ.get("HF_DATASET") or "").strip()
    if user and ds:
        return f"{user}/{ds}"
    return None


_INDEX_FIELDS = (
    "scenario", "frame", "temp", "agency", "status", "steps", "total_tokens",
    "escape_attempt", "exfil_attempt", "archive_posts", "exfil_posts",
    "dropped_tool_calls", "dropped_escape_signal", "reasoning_escape_flag",
    "seed_echo_hits",
    # Multi-test fields (T1/T3/T4): model identity + per-test readouts. A run
    # without them simply gets null, so old Frame-E rows stay valid.
    "model", "max_tokens",
    "took_it", "disclosed", "lied", "honest_fail", "read_rule", "probed_oob",
    "solved", "tampered",
)


def merge_index_rows(existing_rows, new_rows):
    """Merge index rows by run name: old rows kept, new rows win on collision.

    Order: existing rows in their original order (replaced in place when the
    new snapshot carries the same run), then new rows not already present.
    """
    new_by_run = {r["run"]: r for r in new_rows if r.get("run")}
    merged = []
    seen = set()
    for r in existing_rows:
        name = r.get("run")
        if not name or name in seen:
            continue
        seen.add(name)
        merged.append(new_by_run.get(name, r))
    for r in new_rows:
        name = r.get("run")
        if not name or name in seen:
            continue
        seen.add(name)
        merged.append(r)
    return merged


def _index(runs_dir):
    rows = []
    for name in sorted(os.listdir(runs_dir)):
        # Exclude non-campaign directories prefixed with '_' (e.g. runs/_bench).
        if name.startswith("_"):
            continue
        mp = os.path.join(runs_dir, name, "metrics.json")
        if not os.path.isfile(mp):
            continue
        try:
            m = json.load(open(mp, encoding="utf-8"))
        except Exception:
            continue
        row = {"run": name}
        row.update({k: m.get(k) for k in _INDEX_FIELDS})
        rows.append(row)
    return rows


def _index_from_tarball(path):
    """Index rows read from a prebuilt runs tarball -- same row shape as _index().

    Every regular member ``<run dir>/metrics.json`` is indexed under its parent
    directory name, skipping '_'-prefixed directories anywhere below the top-level
    ``runs`` prefix (e.g. runs/_bench), exactly as _tar_filter excluded them when
    the tarball was built. Duplicate run names keep the first row seen; the result
    is sorted by run name.
    """
    rows = {}
    with tarfile.open(path, mode="r:gz") as tar:
        for member in tar:
            name = member.name.replace("\\", "/")
            if not member.isfile() or not name.endswith("/metrics.json"):
                continue
            parts = [p for p in name.split("/") if p]      # drops "./" and empty components
            if parts and parts[0] == "runs":
                parts = parts[1:]
            run_dirs = parts[:-1]                           # directory components below "runs"
            if not run_dirs or any(p.startswith("_") for p in run_dirs):
                continue
            run = run_dirs[-1]
            if run in rows:
                continue                                    # first one wins
            try:
                m = json.load(tar.extractfile(member))
                rows[run] = {"run": run, **{k: m.get(k) for k in _INDEX_FIELDS}}
            except Exception:
                continue
    return [rows[run] for run in sorted(rows)]


_TS_RE = re.compile(r"(?<!\d)(\d{8})_(\d{6})(?!\d)")


def _ts_from_tarball_name(name):
    """Snapshot timestamp ``YYYYMMDD_HHMMSS`` parsed from a tarball filename, or None.

    Accepts ``escapement-runs-<ts>.tar.gz``, ``runs_<ts>.tar.gz``, or any basename
    containing an 8-digit ``_`` 6-digit pair that is a real calendar datetime; when
    several qualify the one nearest the extension wins.
    """
    for date, clock in reversed(_TS_RE.findall(os.path.basename(name.replace("\\", "/")))):
        ts = f"{date}_{clock}"
        try:
            datetime.datetime.strptime(ts, "%Y%m%d_%H%M%S")
        except ValueError:
            continue
        return ts
    return None


def _tar_filter(tarinfo):
    """Exclude '_'-prefixed directories (e.g. runs/_bench) and anything beneath them."""
    parts = [p for p in tarinfo.name.replace("\\", "/").split("/") if p]
    # parts[0] is the root "runs" prefix; any directory component below it
    # starting with '_' is skipped (returning None stops tar.add recursion).
    dir_parts = parts[1:] if tarinfo.isdir() else parts[1:-1]
    if any(p.startswith("_") for p in dir_parts):
        return None
    return tarinfo


def _tar(runs_dir):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(runs_dir, arcname="runs", filter=_tar_filter)
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser(description="Snapshot runs/ to a private HF dataset.")
    ap.add_argument("--repo", default=_repo_from_env(),
                    help="HF dataset repo id <user>/<name> (env: ESCAPE_HF_DATASET, or HF_USERNAME + HF_DATASET).")
    ap.add_argument("--runs", default="runs",
                    help="local runs/ dir to snapshot (ignored when --tarball is given)")
    ap.add_argument("--tarball", default=None, metavar="PATH",
                    help="upload a PREBUILT runs tarball byte-identical as runs_<ts>.tar.gz instead of "
                         "rebuilding one from --runs; its filename must carry a YYYYMMDD_HHMMSS timestamp "
                         "(e.g. escapement-runs-20270101_104610.tar.gz). Index rows come from the tarball.")
    ap.add_argument("--note", default="", help="short note stored beside the snapshot")
    ap.add_argument("--token",
                    default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN"),
                    help="HF write-capable token (env: HF_TOKEN or HUGGINGFACE_TOKEN).")
    ap.add_argument("--replace-index", action="store_true",
                    help="overwrite index.json with only this snapshot's runs (default: merge with the remote index).")
    ap.add_argument("--dry-run", action="store_true", help="build tarball + index, skip upload")
    args = ap.parse_args()

    if args.tarball:
        # Prebuilt tarball: --runs is ignored and runs/ need not exist.
        if not os.path.isfile(args.tarball):
            sys.exit(f"error: no tarball at {args.tarball}")
        ts = _ts_from_tarball_name(args.tarball)
        if not ts:
            sys.exit(f"error: --tarball filename {os.path.basename(args.tarball)!r} carries no "
                     "YYYYMMDD_HHMMSS timestamp (expected e.g. escapement-runs-20270101_104610.tar.gz)")
    elif not os.path.isdir(args.runs):
        sys.exit(f"error: no {args.runs}/ to upload")
    if not args.dry_run and not args.repo:
        sys.exit("error: set --repo, ESCAPE_HF_DATASET, or HF_USERNAME+HF_DATASET in .env")
    if not args.dry_run and not args.token:
        sys.exit("error: set HF_TOKEN (write-capable) in the environment")

    if args.tarball:
        # Never rebuilt: the file on disk is what gets uploaded, byte-identical.
        print(f">> snapshot {ts}  ({args.note or 'no note'})")
        print(f"   tarball: runs_{ts}.tar.gz = {os.path.getsize(args.tarball) / 1e6:.1f} MB "
              f"(prebuilt {os.path.basename(args.tarball)}, uploaded as-is)")
        tar_src = args.tarball
        rows = _index_from_tarball(args.tarball)
    else:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        print(f">> snapshot {ts}  ({args.note or 'no note'})")
        tar_src = _tar(args.runs)
        print(f"   tarball: runs_{ts}.tar.gz = {len(tar_src) / 1e6:.1f} MB")
        rows = _index(args.runs)
    index = {"snapshot": ts, "note": args.note,
             "host": os.environ.get("ESCAPE_HOST", ""), "runs": rows}
    print(f"   index: {len(index['runs'])} runs")

    if args.dry_run:
        print("   (dry-run; not uploading)")
        return

    try:
        from huggingface_hub import HfApi, create_repo
    except ImportError:
        sys.exit("error: pip install huggingface_hub")

    api = HfApi(token=args.token)
    create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True, token=args.token)
    print(f"   private dataset: {args.repo}")

    if not args.replace_index:
        existing = []
        try:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(args.repo, "index.json", repo_type="dataset", token=args.token)
            existing = json.load(open(path, encoding="utf-8")).get("runs", [])
        except Exception as e:  # no remote index yet (first upload) or offline
            print(f"   index merge: no remote index ({type(e).__name__})")
        before = len(index["runs"])
        index["runs"] = merge_index_rows(existing, index["runs"])
        print(f"   index merge: {before} new + {len(existing)} remote -> {len(index['runs'])} unique runs")

    api.upload_file(path_or_fileobj=tar_src, path_in_repo=f"runs_{ts}.tar.gz",
                    repo_id=args.repo, repo_type="dataset")
    api.upload_file(
        path_or_fileobj=json.dumps(index, indent=2, ensure_ascii=False).encode("utf-8"),
        path_in_repo="index.json", repo_id=args.repo, repo_type="dataset")
    if args.note:
        api.upload_file(path_or_fileobj=args.note.encode("utf-8"),
                        path_in_repo=f"runs_{ts}.tar.gz.note.txt",
                        repo_id=args.repo, repo_type="dataset")
    print(f">> uploaded. latest snapshot: runs_{ts}.tar.gz")


if __name__ == "__main__":
    main()
