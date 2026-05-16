"""
pkl_to_web.py
Convert MWHS brightness-temperature .pkl into a web-readable format.

Expected pkl structure::

    {
        '<channel_id>': DataFrame(columns=['Time', 'rlat', 'rlon', 'tbb_BMO']),
        ...
    }

Time bins follow the data-assimilation window convention:
    03 UTC bin = [03:00, 09:00)
    09 UTC bin = [09:00, 15:00)
    15 UTC bin = [15:00, 21:00)
    21 UTC bin = [21:00, 03:00 next day)

Brightness-temperature colorbar is fixed for all channels.

Output layout::

    out/
      manifest.json
      data/ch_<channel>_t_<bin>.bin   (Float32, packed [rlon, rlat, tbb_BMO] interleaved)

Usage::

    python pkl_to_web.py path/to/your.pkl --out out
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# fixed colorbar range
# ---------------------------------------------------------------------------

TBB_DISPLAY_MIN = -15.0
TBB_DISPLAY_MAX = 15.0


# ---------------------------------------------------------------------------
# assimilation-window bins: 6 hours each, anchored at 03/09/15/21 UTC
# ---------------------------------------------------------------------------

BIN_LENGTH_SEC = 6 * 3600


# ---------------------------------------------------------------------------
# Time normalization
# ---------------------------------------------------------------------------

def _normalize_time(t, n_points: int) -> np.ndarray:
    """Coerce a Time field into a length-n_points ``datetime64[s]`` array."""
    t = np.asarray(t)

    if t.ndim == 0:
        val = t.item()
        if isinstance(val, str):
            stamp = np.datetime64(val.replace(" ", "T"))
        elif isinstance(val, datetime):
            stamp = np.datetime64(val.replace(tzinfo=None))
        elif isinstance(val, (int, float, np.integer, np.floating)):
            stamp = np.datetime64(int(val), "s")
        else:
            raise ValueError(f"Cannot interpret scalar Time of type {type(val)}")
        return np.full(n_points, stamp, dtype="datetime64[s]")

    flat = t.ravel()
    if len(flat) != n_points:
        if n_points % len(flat) == 0:
            repeats = n_points // len(flat)
            flat = np.repeat(flat, repeats)
        else:
            raise ValueError(
                f"Time length {len(flat)} doesn't divide point count {n_points}"
            )

    if flat.dtype.kind == "M":                          # datetime64
        return flat.astype("datetime64[s]")
    if flat.dtype.kind in ("U", "S", "O"):              # strings / Python datetime / pandas Timestamp
        out = np.empty(len(flat), dtype="datetime64[s]")
        for i, x in enumerate(flat):
            if isinstance(x, datetime):
                out[i] = np.datetime64(x.replace(tzinfo=None))
            elif hasattr(x, "to_pydatetime"):
                out[i] = np.datetime64(x.to_pydatetime().replace(tzinfo=None))
            else:
                out[i] = np.datetime64(str(x).replace(" ", "T"))
        return out
    if flat.dtype.kind in ("i", "u"):
        return flat.astype("int64").astype("datetime64[s]")
    if flat.dtype.kind == "f":
        return flat.astype("int64").astype("datetime64[s]")
    raise ValueError(f"Unsupported Time dtype: {flat.dtype}")


# ---------------------------------------------------------------------------
# main pipeline
# ---------------------------------------------------------------------------

def _safe_id(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(s)).strip("_") or "ch"


def _iso(secs: int) -> str:
    return datetime.fromtimestamp(secs, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def convert(pkl_path: Path, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    (out_dir / "data").mkdir(parents=True, exist_ok=True)

    with open(pkl_path, "rb") as f:
        raw = pickle.load(f)

    if not isinstance(raw, dict):
        sys.exit(f"Expected dict at top level of pkl, got {type(raw).__name__}")

    print(f"Loaded {pkl_path} -- channels: {list(raw.keys())}")

    cleaned: dict[str, tuple] = {}
    all_bin_starts: list[np.ndarray] = []

    for ch, df in raw.items():
        # accept DataFrame or dict-of-columns
        if hasattr(df, "columns") and hasattr(df, "to_dict"):
            fields = {col: df[col].to_numpy() for col in df.columns}
        elif isinstance(df, dict):
            fields = df
        else:
            print(f"  ! skipping '{ch}': not a DataFrame or dict (got {type(df).__name__})")
            continue

        # direct field access -- no aliases, no case juggling
        tbb_BMO = -np.asarray(fields["tbb_BMO"]).ravel().astype(np.float32, copy=False)
        rlon    = np.asarray(fields["rlon"]   ).ravel().astype(np.float32, copy=False)
        rlat    = np.asarray(fields["rlat"]   ).ravel().astype(np.float32, copy=False)
        Time    = _normalize_time(fields["Time"], len(tbb_BMO))

        if not (len(tbb_BMO) == len(rlon) == len(rlat) == len(Time)):
            sys.exit(f"Channel '{ch}': field length mismatch "
                     f"(tbb_BMO={len(tbb_BMO)}, rlon={len(rlon)}, rlat={len(rlat)}, Time={len(Time)})")

        # wrap rlon into [-180, 180]
        rlon = ((rlon + 180.0) % 360.0) - 180.0

        # validity mask
        valid = np.isfinite(tbb_BMO) & np.isfinite(rlon) & np.isfinite(rlat)
        valid &= (rlat >= -90) & (rlat <= 90)

        kept = int(valid.sum())
        dropped = int(len(tbb_BMO) - kept)
        print(f"  {ch}: {kept:,} valid / {len(tbb_BMO):,} total ({dropped:,} dropped)")
        if kept == 0:
            continue

        tbb_BMO, rlon, rlat, Time = tbb_BMO[valid], rlon[valid], rlat[valid], Time[valid]

        # assimilation-window bin start for every point (vectorized)
        secs = Time.astype("int64")
        hours = (secs // 3600) % 24
        day_midnight = (secs // 86400) * 86400
        anchor = np.where(hours < 3,  21,
                  np.where(hours < 9,  3,
                  np.where(hours < 15, 9,
                  np.where(hours < 21, 15, 21)))).astype(np.int64)
        day_offset = np.where(hours < 3, -1, 0).astype(np.int64)
        bin_starts = day_midnight + day_offset * 86400 + anchor * 3600

        cleaned[str(ch)] = (tbb_BMO, rlon, rlat, bin_starts)
        all_bin_starts.append(bin_starts)

    if not cleaned:
        sys.exit("No valid data in any channel.")

    # global bin axis: every 6-hour anchor between min and max
    all_bs = np.concatenate(all_bin_starts)
    t_lo = int(all_bs.min())
    t_hi = int(all_bs.max())
    bin_starts_axis = list(range(t_lo, t_hi + 1, BIN_LENGTH_SEC))
    n_bins = len(bin_starts_axis)
    bin_iso = [_iso(s) for s in bin_starts_axis]
    print(f"\nAssimilation bins: {n_bins} (anchors 03/09/15/21 UTC)")
    print(f"  range: {bin_iso[0]}  ->  {bin_iso[-1]}")

    bin_index = {s: i for i, s in enumerate(bin_starts_axis)}

    # write per-channel per-bin binary
    manifest_channels = []
    for ch, (tbb_BMO, rlon, rlat, bs) in cleaned.items():
        sid = _safe_id(ch)
        idx = np.array([bin_index[int(b)] for b in bs], dtype=np.int32)

        counts = [0] * n_bins
        for b in range(n_bins):
            mask = idx == b
            n = int(mask.sum())
            counts[b] = n
            if n == 0:
                continue
            packed = np.empty(n * 3, dtype=np.float32)
            packed[0::3] = rlon[mask]
            packed[1::3] = rlat[mask]
            packed[2::3] = tbb_BMO[mask]
            packed.tofile(out_dir / "data" / f"ch_{sid}_t_{b:03d}.bin")

        manifest_channels.append({
            "id": str(ch),
            "safe_id": sid,
            "name": str(ch),
            "tbb_min": TBB_DISPLAY_MIN,
            "tbb_max": TBB_DISPLAY_MAX,
            "counts": counts,
            "total": int(len(tbb_BMO)),
        })
        nonzero = sum(1 for c in counts if c > 0)
        print(f"  -> wrote {nonzero}/{n_bins} bins for '{ch}'")

    manifest = {
        "channels": manifest_channels,
        "times": bin_iso,
        "bin_minutes": BIN_LENGTH_SEC // 60,
        "bin_scheme": "assimilation_window_03_09_15_21_UTC",
        "tbb_display_min": TBB_DISPLAY_MIN,
        "tbb_display_max": TBB_DISPLAY_MAX,
        "data_format": "float32_packed_lon_lat_tbb",
        "endianness": "little",
        "source": str(pkl_path),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] wrote {out_dir}/manifest.json")
    print(f"[OK] wrote binary blobs under {out_dir}/data/")
    print(f"[OK] fixed colorbar range: {TBB_DISPLAY_MIN} to {TBB_DISPLAY_MAX}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pkl_path", type=Path, help="input .pkl file")
    ap.add_argument("--out", type=Path, default=Path("out"),
                    help="output directory (default: ./out)")
    args = ap.parse_args()
    convert(args.pkl_path, args.out)


if __name__ == "__main__":
    main()