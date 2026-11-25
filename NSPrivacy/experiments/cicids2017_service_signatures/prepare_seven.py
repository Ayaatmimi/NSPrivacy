"""Rebuild the seven-feature benchmark from the eight raw CSVs."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
STEMS = (
    "Monday-WorkingHours", "Tuesday-WorkingHours", "Wednesday-workingHours",
    "Thursday-WorkingHours-Morning-WebAttacks", "Thursday-WorkingHours-Afternoon-Infilteration",
    "Friday-WorkingHours-Morning", "Friday-WorkingHours-Afternoon-PortScan",
    "Friday-WorkingHours-Afternoon-DDos",
)
EXPECTED_COUNTS = {
    "Benign": 2273097, "DoS": 252661, "DDoS": 128027, "PortScan": 158930,
    "Brute Force": 13835, "Botnet": 1966, "Web Attack": 2180,
    "Infiltration": 36, "Heartbleed": 11,
}


def category(value):
    s = value.strip().casefold()
    if s.startswith("web attack"):
        return "Web Attack"
    if s in ("dos hulk", "dos goldeneye", "dos slowloris", "dos slowhttptest"):
        return "DoS"
    return {"benign": "Benign", "ddos": "DDoS", "portscan": "PortScan",
            "ftp-patator": "Brute Force", "ssh-patator": "Brute Force",
            "bot": "Botnet", "infiltration": "Infiltration", "heartbleed": "Heartbleed"}.get(s)

FIELDS = ["Destination Port", "Flow Duration", "Fwd Packet Length Max", "Bwd Packet Length Max",
          "Total Fwd Packets", "Total Backward Packets", "Init_Win_bytes_forward"]
def main(raw, output):
    if output.exists():
        raise FileExistsError(output)
    labels, hashes, inputs = [], [], []
    files = {p.name.casefold(): p for p in raw.glob("*.csv")}
    for stem in STEMS:
        path = files[(stem + ".pcap_ISCX.csv").casefold()]
        print(path.name, flush=True)
        for frame in pd.read_csv(path, encoding="latin-1", low_memory=False, chunksize=60000):
            frame.columns = frame.columns.str.strip()
            y = frame.pop("Label").astype("string").str.strip()
            all_features = frame.astype(np.float64)
            all_features[all_features == 0] = 0
            all_features["_raw_label"] = y
            hashes.append(pd.util.hash_pandas_object(all_features, index=False).to_numpy())
            labels.append(y.map({label:category(label) for label in y.unique()}).astype("category"))
            v = all_features[FIELDS].to_numpy(dtype=float)
            inputs.append(np.where(np.isfinite(v), np.sign(v)*np.log1p(np.abs(v)), -50).astype("float32"))
    y = pd.concat(labels, ignore_index=True)
    if y.value_counts().to_dict() != EXPECTED_COUNTS:
        raise ValueError("Raw counts differ from expected benchmark")
    keep = ~pd.Series(np.concatenate(hashes)).duplicated() & (y != "Heartbleed")
    ids = np.flatnonzero(keep)
    classes = sorted(set(y[keep]))
    codes = pd.Categorical(y[keep], categories=classes).codes.astype(np.int64)
    x = np.concatenate(inputs)[keep]
    train, hold = train_test_split(np.arange(len(ids)), test_size=.2, stratify=codes, random_state=42)
    val, test = train_test_split(hold, test_size=.5, stratify=codes[hold], random_state=42)
    if (len(train), len(val), len(test)) != (2017880,252235,252236):
        raise ValueError("Split sizes differ")
    out = {"classes":classes, "features":FIELDS}
    for name, idx in (("train",train),("val",val),("test",test)):
        out["x_"+name] = x[idx]
        out["y_"+name] = codes[idx].astype(np.uint8)
        out["source_row_"+name] = ids[idx].astype(np.int32)
    np.savez_compressed(output, **out)
    print("Saved", output, flush=True)

if __name__ == "__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
