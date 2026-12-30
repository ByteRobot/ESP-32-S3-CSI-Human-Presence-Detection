import csv
import json
import math
import re
from pathlib import Path

RAW_DIR = Path(r"D:\esp_csi_lab\data_raw")
OUT_CSV = Path(r"D:\esp_csi_lab\csi_dataset.csv")

def parse_logs():
    rows = []
    max_amps = 0
    parsed_records = []

    for log_path in sorted(RAW_DIR.glob("*.log")):
        label = log_path.stem
        text = log_path.read_text(encoding="utf-8", errors="replace")
        # Join wrapped lines inside CSI_DATA frames before matching
        for match in re.finditer(r"CSI_DATA,([^\r\n]*?\"\[[\d,\s\-]+\]\")", text, re.S):
            raw_tail = match.group(1)
            array_match = re.search(r"\"(\[[\d,\s\-]+\])\"", raw_tail)
            if not array_match:
                continue
            arr_str = re.sub(r"\s+", "", array_match.group(1))
            meta_str = re.sub(r"\s+", "", raw_tail[: array_match.start()].rstrip(","))
            meta = meta_str.split(",")
            if len(meta) < 4:
                continue

            iq = json.loads(arr_str)
            amps = [
                round(math.hypot(iq[i], iq[i + 1]), 4)
                for i in range(0, len(iq) - 1, 2)
            ]
            max_amps = max(max_amps, len(amps))
            parsed_records.append((label, log_path.name, meta, amps))

    header = ["label", "source_file", "seq", "mac", "rssi", "channel"] + [
        f"amp_{i}" for i in range(max_amps)
    ]

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for label, src, meta, amps in parsed_records:
            padded = amps + [0.0] * (max_amps - len(amps))
            seq = meta[0]
            mac = meta[1]
            rssi = meta[2]
            channel = meta[3]
            writer.writerow([label, src, seq, mac, rssi, channel] + padded)

    print(f"Saved {len(parsed_records)} rows to {OUT_CSV}")

if __name__ == "__main__":
    parse_logs()
