"""Raw-data loaders with explicit equipment identity and chronological order.

Every loader returns a long DataFrame with these columns:
  domain   : 'cmapss_FD001', 'cmapss_FD003', 'ims', 'naval'
  unit     : globally unique equipment id (engine, bearing, or naval grid level)
  t        : time index within the unit (cycle, snapshot order); NaN-free, strictly increasing
  partition: 'train' / 'test' (C-MAPSS official files) or 'all' (IMS, naval)
  rul      : genuine remaining useful life in cycles, or NaN when no ground truth exists
  life_frac: genuine normalised remaining life (RUL / total life) or NaN
  failed   : True when the unit has a known failure time
plus the raw feature columns of that dataset. No value is imputed here.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

CMAPSS_COLS = ["unit_no", "cycle", "os1", "os2", "os3"] + [f"s{i}" for i in range(1, 22)]
CMAPSS_FEATURES = ["os1", "os2", "os3"] + [f"s{i}" for i in range(1, 22)]

NAVAL_COLS = [
    "lever_position", "ship_speed", "gt_shaft_torque", "gt_rpm", "gg_rpm",
    "starboard_prop_torque", "port_prop_torque", "hp_turbine_exit_temp",
    "compressor_inlet_temp", "compressor_outlet_temp", "hp_turbine_exit_pressure",
    "compressor_inlet_pressure", "compressor_outlet_pressure", "gt_exhaust_pressure",
    "turbine_injection_control", "fuel_flow", "kMc", "kMt",
]
# kMc and kMt are TARGETS for naval condition estimation and are never model inputs.
NAVAL_FEATURES = [c for c in NAVAL_COLS if c not in ("kMc", "kMt")]

IMS_STATS = ["mean", "std", "rms", "peak", "kurtosis", "skewness", "crest_factor",
             "dominant_frequency", "spectral_energy"]
# One accelerometer channel per bearing (test 1 has two per bearing; the first, x-axis, is used
# so that every bearing has the same 9 features). Channel numbers are 1-based.
IMS_BEARINGS = {
    # unit: (test, folder, channel, failed)
    "IMS_T1_B1": (1, "1st_test", 1, False), "IMS_T1_B2": (1, "1st_test", 3, False),
    "IMS_T1_B3": (1, "1st_test", 5, True), "IMS_T1_B4": (1, "1st_test", 7, True),
    "IMS_T2_B1": (2, "2nd_test", 1, True), "IMS_T2_B2": (2, "2nd_test", 2, False),
    "IMS_T2_B3": (2, "2nd_test", 3, False), "IMS_T2_B4": (2, "2nd_test", 4, False),
    "IMS_T3_B1": (3, "3rd_test", 1, False), "IMS_T3_B2": (3, "3rd_test", 2, False),
    "IMS_T3_B3": (3, "3rd_test", 3, True), "IMS_T3_B4": (3, "3rd_test", 4, False),
}
IMS_FEATURES = [f"vib_{s}" for s in IMS_STATS]
IMS_FS = 20480.0


# --------------------------------------------------------------------------- C-MAPSS
def load_cmapss(root: str, subset: str) -> pd.DataFrame:
    """Train (run-to-failure) and official test (truncated) trajectories of one subset."""
    rd = lambda p: pd.read_csv(os.path.join(root, f"{p}_{subset}.txt"), sep=r"\s+", header=None,
                               names=CMAPSS_COLS)
    tr, te = rd("train"), rd("test")
    rul_last = pd.read_csv(os.path.join(root, f"RUL_{subset}.txt"), sep=r"\s+", header=None).iloc[:, 0].values
    out = []
    for part, df in (("train", tr), ("test", te)):
        df = df.sort_values(["unit_no", "cycle"]).copy()
        last = df.groupby("unit_no").cycle.transform("max")
        if part == "train":
            total = last                                   # failure at the last recorded cycle
        else:
            total = last + df.unit_no.map(dict(zip(range(1, len(rul_last) + 1), rul_last)))
        df["rul"] = (total - df.cycle).astype(float)       # genuine ground truth
        df["life_frac"] = df.rul / total
        df["partition"] = part
        df["unit"] = f"{subset}_{part}_" + df.unit_no.astype(str).str.zfill(3)
        df["t"] = df.cycle.astype(float)
        df["failed"] = True
        df["domain"] = f"cmapss_{subset}"
        # operating condition: the 6 C-MAPSS flight regimes are separated by altitude (os1) alone.
        # Deterministic rounding of the input itself, not a fitted clustering, so no statistics leak.
        df["op_cond"] = df.os1.round(0).astype(int)
        out.append(df)
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------- Naval
def load_naval(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, names=NAVAL_COLS)
    df["domain"] = "naval"
    # A naval row is one steady-state operating point, not a time step. 'unit' = decay level kMc
    # (the grouping used for splitting); 't' is a within-level row counter used only for bookkeeping.
    df["unit"] = "NAVAL_kMc_" + df.kMc.map(lambda v: f"{v:.3f}")
    df["t"] = df.groupby("unit").cumcount().astype(float)
    df["partition"] = "all"
    df["rul"] = np.nan          # no time-to-failure exists in this dataset
    df["life_frac"] = np.nan
    df["failed"] = False
    return df


# --------------------------------------------------------------------------- IMS
def _snapshot_features(sig: np.ndarray) -> list[float]:
    from scipy.stats import kurtosis, skew
    x = sig.astype(np.float64)
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    spec = np.abs(np.fft.rfft(x - x.mean())) ** 2
    freqs = np.fft.rfftfreq(len(x), 1.0 / IMS_FS)
    return [float(x.mean()), float(x.std()), rms, peak, float(kurtosis(x)), float(skew(x)),
            peak / rms if rms > 0 else np.nan, float(freqs[int(np.argmax(spec))]), float(spec.sum())]


def extract_ims_features(raw_root: str, out_csv: str) -> pd.DataFrame:
    """Raw IMS snapshot files -> one row per (bearing, snapshot), chronologically ordered by the
    timestamp in the file name (never by filesystem order)."""
    rows = []
    for folder in sorted({v[1] for v in IMS_BEARINGS.values()}):
        units = {u: v for u, v in IMS_BEARINGS.items() if v[1] == folder}
        cands = glob.glob(os.path.join(raw_root, folder, "**", "20*"), recursive=True)
        files = sorted([f for f in cands if os.path.isfile(f)], key=lambda f: os.path.basename(f))
        for f in files:
            stamp = pd.to_datetime(os.path.basename(f), format="%Y.%m.%d.%H.%M.%S")
            arr = pd.read_csv(f, sep="\t", header=None).values   # each file read once
            for unit, (test, _, ch, failed) in units.items():
                rows.append([unit, test, stamp, failed] + _snapshot_features(arr[:, ch - 1]))
    df = pd.DataFrame(rows, columns=["unit", "test", "timestamp", "failed"] + IMS_FEATURES)
    df.to_csv(out_csv, index=False)
    return df


def load_ims(features_csv: str) -> pd.DataFrame:
    df = pd.read_csv(features_csv, parse_dates=["timestamp"])
    df = df.sort_values(["unit", "timestamp"]).reset_index(drop=True)
    df["domain"] = "ims"
    df["partition"] = "all"
    df["t"] = df.groupby("unit").cumcount().astype(float)
    elapsed = df.groupby("unit").timestamp.transform(lambda s: (s - s.iloc[0]).dt.total_seconds())
    total = df.groupby("unit").timestamp.transform(lambda s: (s.iloc[-1] - s.iloc[0]).total_seconds())
    # Life fraction only for bearings that actually failed at the end of their test (assumption:
    # failure time = last snapshot). Censored bearings get NaN, never 0.
    lf = 1.0 - elapsed / total
    df["life_frac"] = np.where(df.failed, lf, np.nan)
    df["rul"] = np.nan          # absolute RUL in cycles is not defined for IMS
    return df


def ims_health_stage(df: pd.DataFrame, baseline_frac: float = 0.1, k_sigma: float = 3.0,
                     persist: int = 5, critical_lf: float = 0.1) -> pd.Series:
    """Label-free degradation-onset rule fixed in advance (methodology C.2):
    healthy before onset; degraded after onset; critical when life_frac <= critical_lf (failed
    bearings only, after onset). Onset = first of `persist` consecutive snapshots with RMS above
    baseline mean + k*sd, baseline = first `baseline_frac` of the bearing's own run."""
    stage = pd.Series(0, index=df.index, dtype=int)
    for _, g in df.groupby("unit"):
        n0 = max(int(baseline_frac * len(g)), 30)
        mu, sd = g.vib_rms.iloc[:n0].mean(), g.vib_rms.iloc[:n0].std()
        above = (g.vib_rms > mu + k_sigma * sd).astype(int).values
        run = np.convolve(above, np.ones(persist, int), "valid")
        hits = np.where(run == persist)[0]
        if len(hits):
            onset = hits[0]
            idx = g.index[onset:]
            stage.loc[idx] = 1
            if bool(g.failed.iloc[0]):
                crit = g.index[(g.life_frac <= critical_lf).values & (np.arange(len(g)) >= onset)]
                stage.loc[crit] = 2
    return stage


def cmapss_health_stage(rul: pd.Series) -> pd.Series:
    """Original thresholds kept: healthy RUL > 100, degraded 30 < RUL <= 100, critical RUL <= 30.
    Derived from genuine RUL, so it is a coarse view of the same information."""
    return pd.Series(np.select([rul <= 30, rul <= 100], [2, 1], 0), index=rul.index)


def naval_health_stage(df: pd.DataFrame) -> pd.Series:
    """Original rule on delta=(1-kMc)+(1-kMt). Legitimate only because kMc/kMt are NOT inputs."""
    d = np.round((1 - df.kMc) + (1 - df.kMt), 6)          # rounding fixes the 0.04 boundary ties
    return pd.Series(np.select([d >= 0.04, d > 0], [2, 1], 0), index=df.index)
