# rrvd_find_and_convert.py
# pip install pandas pyarrow
import os, glob, json
import pandas as pd
import pyarrow as pa, pyarrow.parquet as pq

# PASTE THE EXACT PATH FROM OPENPLANET SETTINGS:
RRVD_DIR = r"C:\Users\User\OpenplanetNext\PluginStorage\RecordRawVehicleData"
OUT_PARQUET = "tm_sessions.parquet"

def list_everything(root):
    print("\n== Debug: listing directory ==")
    print("Root exists? ", os.path.exists(root), "|", root)
    for dirpath, dirnames, filenames in os.walk(root):
        print("DIR:", dirpath)
        for fn in filenames:
            print("  -", fn)

def find_logs(root):
    # Search recursively, case-insensitive
    pats = ["**/*.csv", "**/*.CSV", "**/*.json", "**/*.JSON"]
    files = []
    for p in pats:
        files.extend(glob.glob(os.path.join(root, p), recursive=True))
    return sorted(set(files))

def load_one(path):
    # Read CSV/JSON with robust defaults
    if path.lower().endswith(".csv"):
        try:
            df = pd.read_csv(path, sep=None, engine="python")
        except Exception:
            df = pd.read_csv(path)
    elif path.lower().endswith(".json"):
        try:
            df = pd.read_json(path, lines=True)
        except ValueError:
            df = pd.read_json(path)
    else:
        return None
    if df.empty:
        return None
    return df

def main():
    list_everything(RRVD_DIR)
    files = find_logs(RRVD_DIR)
    print("\n== Found files ==")
    for f in files: print(f)
    if not files:
        print("\nNo CSV/JSON logs found. Check the folder shown in Openplanet settings and try again.")
        return

    # Minimal convert: just concatenate and save raw for now
    frames = []
    for f in files:
        df = load_one(f)
        if df is not None: frames.append(df)
    if not frames:
        print("\nFiles were found but could not be parsed. Send me one filename and first 3 lines.")
        return

    big = pd.concat(frames, ignore_index=True, sort=False)
    # Save raw columns for inspection (so we can map names precisely)
    print("\nColumns seen:", list(big.columns))
    table = pa.Table.from_pandas(big, preserve_index=False, safe=False)
    pq.write_table(table, OUT_PARQUET, compression="zstd")
    print("\nWrote", OUT_PARQUET, "rows:", table.num_rows)

if __name__ == "__main__":
    main()
