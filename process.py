import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

TICKS_PER_SEC_DEFAULT = 1_000_000_000_000  # 1e12
MIN_EPOCH_ACCESSES_FOR_PLOTS = 100


def load_epoch_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    required = ["epoch_start_tick", "read_accesses", "write_accesses", "read_misses", "write_misses"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"Missing column '{c}' in {path}. Found: {list(df.columns)}")

    has_ptw = all(c in df.columns for c in ["ptw_ticks", "ptw_read_ticks", "ptw_write_ticks"])

    df["total_accesses"] = df["read_accesses"] + df["write_accesses"]
    df["total_misses"] = df["read_misses"] + df["write_misses"]

    ra = df["read_accesses"].to_numpy()
    wa = df["write_accesses"].to_numpy()
    rm = df["read_misses"].to_numpy()
    wm = df["write_misses"].to_numpy()
    ta = df["total_accesses"].to_numpy()
    tm = df["total_misses"].to_numpy()

    df["read_miss_rate"]  = np.divide(rm, ra, out=np.full_like(rm, np.nan, dtype=float), where=ra != 0)
    df["write_miss_rate"] = np.divide(wm, wa, out=np.full_like(wm, np.nan, dtype=float), where=wa != 0)
    df["total_miss_rate"] = np.divide(tm, ta, out=np.full_like(tm, np.nan, dtype=float), where=ta != 0)

    if has_ptw:

        for c in ["ptw_ticks", "ptw_read_ticks", "ptw_write_ticks"]:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(np.uint64)

        df["ptw_per_access"] = np.divide(
            df["ptw_ticks"].to_numpy(dtype=float),
            df["total_accesses"].to_numpy(dtype=float),
            out=np.full(df.shape[0], np.nan, dtype=float),
            where=df["total_accesses"].to_numpy() != 0,
        )
        df["ptw_per_miss"] = np.divide(
            df["ptw_ticks"].to_numpy(dtype=float),
            df["total_misses"].to_numpy(dtype=float),
            out=np.full(df.shape[0], np.nan, dtype=float),
            where=df["total_misses"].to_numpy() != 0,
        )

    return df


def load_rd_hist_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    required = ["bin", "dist_min", "dist_max", "count"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"Missing column '{c}' in {path}. Found: {list(df.columns)}")


    for c in ["bin", "dist_min", "dist_max", "count"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["bin", "dist_min", "dist_max", "count"]).copy()
    df["bin"] = df["bin"].astype(int)
    df["count"] = df["count"].astype(np.uint64)

    return df.sort_values("bin").reset_index(drop=True)


def add_time_seconds(df: pd.DataFrame, ticks_per_sec: int) -> pd.DataFrame:
    df = df.copy()
    df["time_s"] = df["epoch_start_tick"] / ticks_per_sec
    return df


def trim_to_gpu_roi(df: pd.DataFrame, min_accesses: int = 10) -> pd.DataFrame:
    active = df["total_accesses"] >= min_accesses
    if not active.any():
        return df

    first = active.idxmax()
    last = active[::-1].idxmax()

    roi = df.loc[first:last].copy()
    if "time_s" in roi.columns and len(roi) > 0:
        roi["time_s"] -= roi["time_s"].iloc[0]
    return roi


def aggregate_epochs(df: pd.DataFrame, epoch_len_ticks: int, new_epoch_len_ticks: int) -> pd.DataFrame:

    if new_epoch_len_ticks % epoch_len_ticks != 0:
        raise ValueError("new_epoch_len_ticks must be a multiple of epoch_len_ticks for clean aggregation.")

    factor = new_epoch_len_ticks // epoch_len_ticks
    bucket = (df.index // factor)

    agg_dict = {
        "epoch_start_tick": "first",
        "read_accesses": "sum",
        "write_accesses": "sum",
        "read_misses": "sum",
        "write_misses": "sum",
        "total_accesses": "sum",
        "total_misses": "sum",
    }

    for c in ["ptw_ticks", "ptw_read_ticks", "ptw_write_ticks"]:
        if c in df.columns:
            agg_dict[c] = "sum"

    agg = df.groupby(bucket, as_index=False).agg(agg_dict)

    agg["read_miss_rate"] = agg["read_misses"] / agg["read_accesses"].replace(0, pd.NA)
    agg["write_miss_rate"] = agg["write_misses"] / agg["write_accesses"].replace(0, pd.NA)
    agg["total_miss_rate"] = agg["total_misses"] / agg["total_accesses"].replace(0, pd.NA)

    if "ptw_ticks" in agg.columns:
        agg["ptw_per_access"] = agg["ptw_ticks"] / agg["total_accesses"].replace(0, pd.NA)
        agg["ptw_per_miss"] = agg["ptw_ticks"] / agg["total_misses"].replace(0, pd.NA)

    return agg


def plot_epoch_series(df: pd.DataFrame, out_prefix: str, rolling: int = 0):
    df_plot = df.copy()

    for col in ["read_miss_rate", "write_miss_rate", "total_miss_rate", "ptw_per_access", "ptw_per_miss"]:
        if col in df_plot.columns:
            df_plot[col] = pd.to_numeric(df_plot[col], errors="coerce").astype(float)

    plt.figure()
    plt.plot(df_plot["time_s"], df_plot["read_accesses"], label="read_accesses")
    plt.plot(df_plot["time_s"], df_plot["write_accesses"], label="write_accesses")
    plt.plot(df_plot["time_s"], df_plot["total_accesses"], label="total_accesses")
    plt.xlabel("Time (s)")
    plt.ylabel("Accesses per epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_prefix + "_accesses.png", dpi=150)

    plt.figure()
    if "read_miss_rate" in df_plot.columns:
        plt.plot(df_plot["time_s"], df_plot["read_miss_rate"], label="read_miss_rate")
    if "write_miss_rate" in df_plot.columns:
        plt.plot(df_plot["time_s"], df_plot["write_miss_rate"], label="write_miss_rate")
    plt.plot(df_plot["time_s"], df_plot["total_miss_rate"], label="total_miss_rate")
    plt.xlabel("Time (s)")
    plt.ylabel("Miss rate")
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_prefix + "_missrate.png", dpi=150)

    if "ptw_ticks" in df_plot.columns:
        plt.figure()
        plt.plot(df_plot["time_s"], df_plot["ptw_ticks"], label="ptw_ticks")
        if "ptw_read_ticks" in df_plot.columns:
            plt.plot(df_plot["time_s"], df_plot["ptw_read_ticks"], label="ptw_read_ticks")
        if "ptw_write_ticks" in df_plot.columns:
            plt.plot(df_plot["time_s"], df_plot["ptw_write_ticks"], label="ptw_write_ticks")
        plt.xlabel("Time (s)")
        plt.ylabel("PTW time per epoch (ticks)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_prefix + "_ptw_ticks.png", dpi=150)

        if "ptw_per_access" in df_plot.columns:
            plt.figure()
            plt.plot(df_plot["time_s"], df_plot["ptw_per_access"], label="ptw_ticks_per_access")
            plt.xlabel("Time (s)")
            plt.ylabel("PTW ticks per access")
            plt.legend()
            plt.tight_layout()
            plt.savefig(out_prefix + "_ptw_per_access.png", dpi=150)

        if "ptw_per_miss" in df_plot.columns:
            plt.figure()
            plt.plot(df_plot["time_s"], df_plot["ptw_per_miss"], label="ptw_ticks_per_miss")
            plt.xlabel("Time (s)")
            plt.ylabel("PTW ticks per miss")
            plt.legend()
            plt.tight_layout()
            plt.savefig(out_prefix + "_ptw_per_miss.png", dpi=150)

    if rolling and rolling > 1:
        plt.figure()
        total_access_roll = df_plot["total_accesses"].rolling(rolling, min_periods=1).mean()
        plt.plot(df_plot["time_s"], total_access_roll, label=f"total_accesses_roll{rolling}")
        plt.xlabel("Time (s)")
        plt.ylabel("Rolling mean accesses/epoch")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_prefix + f"_accesses_roll{rolling}.png", dpi=150)

        plt.figure()
        total_miss_roll = df_plot["total_miss_rate"].rolling(rolling, min_periods=1).mean()
        plt.plot(df_plot["time_s"], total_miss_roll, label=f"total_miss_rate_roll{rolling}")
        plt.xlabel("Time (s)")
        plt.ylabel("Rolling mean miss rate")
        plt.ylim(0, 1)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_prefix + f"_missrate_roll{rolling}.png", dpi=150)

        if "ptw_ticks" in df_plot.columns:
            plt.figure()
            ptw_roll = df_plot["ptw_ticks"].rolling(rolling, min_periods=1).mean()
            plt.plot(df_plot["time_s"], ptw_roll, label=f"ptw_ticks_roll{rolling}")
            plt.xlabel("Time (s)")
            plt.ylabel("Rolling mean PTW ticks/epoch")
            plt.legend()
            plt.tight_layout()
            plt.savefig(out_prefix + f"_ptw_ticks_roll{rolling}.png", dpi=150)


def plot_rd_hist(df_hist: pd.DataFrame, out_prefix: str):
    plt.figure()
    plt.bar(df_hist["bin"], df_hist["count"])
    plt.xlabel("Reuse distance bin (log2)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_prefix + "_rd_hist.png", dpi=150)

    total = df_hist["count"].sum()
    if total > 0:
        cdf = df_hist["count"].cumsum() / total
        plt.figure()
        plt.plot(df_hist["bin"], cdf)
        plt.xlabel("Reuse distance bin (log2)")
        plt.ylabel("CDF")
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.savefig(out_prefix + "_rd_hist_cdf.png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to epoch CSV")
    ap.add_argument("--rd-hist", default="", help="Optional path to rd_hist.csv to plot")
    ap.add_argument("--epoch-len-ticks", type=int, required=True, help="Original epoch length (ticks)")
    ap.add_argument("--ticks-per-sec", type=int, default=TICKS_PER_SEC_DEFAULT, help="Tick frequency (ticks/sec)")
    ap.add_argument("--aggregate-to-ticks", type=int, default=0,
                    help="If set, aggregate epochs into this larger tick size (must be multiple of epoch-len-ticks)")
    ap.add_argument("--rolling", type=int, default=0, help="Rolling window (in epochs after aggregation)")
    ap.add_argument("--outdir", default="plots", help="Output directory")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    df = load_epoch_csv(args.csv)

    if args.aggregate_to_ticks and args.aggregate_to_ticks > args.epoch_len_ticks:
        df = aggregate_epochs(df, args.epoch_len_ticks, args.aggregate_to_ticks)

    df = add_time_seconds(df, args.ticks_per_sec)
    df = trim_to_gpu_roi(df, min_accesses=10)



    base = os.path.splitext(os.path.basename(args.csv))[0]
    suffix = ""
    if args.aggregate_to_ticks:
        suffix = f"_agg{args.aggregate_to_ticks}"
    out_prefix = os.path.join(args.outdir, base + suffix)

    df.to_csv(out_prefix + "_processed.csv", index=False)

    plot_epoch_series(df, out_prefix, rolling=args.rolling)

    if args.rd_hist:
        hist = load_rd_hist_csv(args.rd_hist)
        plot_rd_hist(hist, out_prefix)

    print(f"Wrote: {out_prefix}_processed.csv and PNG plots in {args.outdir}/")


if __name__ == "__main__":
    main()
