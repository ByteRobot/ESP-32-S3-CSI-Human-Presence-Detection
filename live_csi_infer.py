"""import json
import math
import re
import time
from collections import deque
import joblib
import numpy as np
import serial

MODEL_PATH = r"D:\esp_csi_lab\model_rf_window.joblib"
PORT = "COM4"
BAUD = 921600
PRINT_INTERVAL_SEC = 0.25
ARRAY_RE = re.compile(r'"(\[[\d,\s\-]+\])"')


def parse_csi_line(line: str):
    if "CSI_DATA," not in line:
        return None
    idx = line.find("CSI_DATA,")
    tail = line[idx + len("CSI_DATA,") :]
    m = ARRAY_RE.search(tail)
    if not m:
        return None
    meta = re.sub(r"\s+", "", tail[: m.start()].rstrip(",")).split(",")
    if len(meta) < 3:
        return None
    try:
        rssi = float(meta[2])
        iq = json.loads(re.sub(r"\s+", "", m.group(1)))
    except Exception:
        return None
    amps = [math.hypot(iq[i], iq[i + 1]) for i in range(0, len(iq) - 1, 2)]
    return rssi, amps


def main():
    bundle = joblib.load(MODEL_PATH)
    clf = bundle["model"]
    active_cols = bundle["active_cols"]
    win_size = int(bundle["win_size"])
    n_amp = len(active_cols)

    rssi_buf = deque(maxlen=win_size)
    amp_buf = deque(maxlen=win_size)

    ser = serial.Serial(PORT, BAUD, timeout=1)
    last_print = 0.0
    print(f"Listening on {PORT} (window={win_size})... Ctrl+C to stop")

    try:
        while True:
            raw = ser.readline().decode("utf-8", errors="replace")
            parsed = parse_csi_line(raw)
            if not parsed:
                continue
            rssi, amps = parsed
            padded = (amps + [0.0] * n_amp)[:n_amp]
            rssi_buf.append(rssi)
            amp_buf.append(padded)

            now = time.monotonic()
            if len(amp_buf) == win_size and (now - last_print) >= PRINT_INTERVAL_SEC:
                w_rssi = np.array(rssi_buf, dtype=np.float32)
                w_amps = np.array(amp_buf, dtype=np.float32)
                feat = np.concatenate([
                    [w_rssi.mean(), w_rssi.std()],
                    w_amps.mean(axis=0),
                    w_amps.std(axis=0),
                    np.ptp(w_amps, axis=0),
                ]).reshape(1, -1)

                probs = clf.predict_proba(feat)[0]
                classes = list(clf.classes_)
                raw_label = classes[int(np.argmax(probs))]
                raw_conf = float(np.max(probs))

                empty_prob = probs[classes.index("baseline")] if "baseline" in classes else 0.0
                occ_prob = 1.0 - empty_prob
                binary_state = "EMPTY" if empty_prob >= 0.5 else "OCCUPIED"
                binary_conf = empty_prob if binary_state == "EMPTY" else occ_prob

                print(
                    f"[{binary_state:8s} {binary_conf*100:5.1f}%] "
                    f"raw={raw_label:10s} ({raw_conf*100:5.1f}%)"
                )
                last_print = now
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        ser.close()


if __name__ == "__main__":
    main()
"""
import json
import math
import re
import time
import warnings
from collections import Counter, deque

warnings.filterwarnings("ignore", category=UserWarning)

import joblib
import numpy as np
import serial

MODEL_PATH = r"D:\esp_csi_lab\model_rf_window.joblib"
PORT = "COM4"
BAUD = 921600
PRINT_INTERVAL_SEC = 0.25
VOTE_WINDOW = 5
EMPTY_THRESHOLD = 0.50
RESET_EMPTY_PROB = 0.55
RESET_STREAK = 4
ARRAY_RE = re.compile(r'"(\[[\d,\s\-]+\])"')


def extract_csi_frames(buffer: str):
    """Extract complete CSI_DATA frames even when lines wrap across reads."""
    frames = []
    start = buffer.find("CSI_DATA,")
    if start == -1:
        return frames, buffer[-32:]

    pos = start
    remainder = ""
    while True:
        idx = buffer.find("CSI_DATA,", pos)
        if idx == -1:
            remainder = buffer[pos:]
            break
        tail = buffer[idx + len("CSI_DATA,") :]
        match = ARRAY_RE.search(tail)
        if not match:
            remainder = buffer[idx:]
            break
        frames.append(tail[: match.end()])
        pos = idx + len("CSI_DATA,") + match.end()

    return frames, remainder


def parse_csi_frame(frame: str):
    match = ARRAY_RE.search(frame)
    if not match:
        return None
    meta = re.sub(r"\s+", "", frame[: match.start()].rstrip(",")).split(",")
    if len(meta) < 3:
        return None
    try:
        rssi = float(meta[2])
        iq = json.loads(re.sub(r"\s+", "", match.group(1)))
    except Exception:
        return None
    amps = [math.hypot(iq[i], iq[i + 1]) for i in range(0, len(iq) - 1, 2)]
    return rssi, amps


def configure_single_thread(estimator):
    if hasattr(estimator, "n_jobs"):
        estimator.n_jobs = 1
    if hasattr(estimator, "estimators_"):
        for est in estimator.estimators_:
            if hasattr(est, "n_jobs"):
                est.n_jobs = 1


def main():
    bundle = joblib.load(MODEL_PATH)
    clf = bundle["model"]
    active_cols = bundle["active_cols"]
    win_size = int(bundle["win_size"])
    n_amp = len(active_cols)
    configure_single_thread(clf)

    rssi_buf = deque(maxlen=win_size)
    amp_buf = deque(maxlen=win_size)
    vote_buf = deque(maxlen=VOTE_WINDOW)

    ser = serial.Serial(PORT, BAUD, timeout=1)
    line_buf = ""
    last_print = 0.0
    empty_streak = 0
    print(
        f"Listening on {PORT} (window={win_size}, vote={VOTE_WINDOW}, "
        f"thresh={EMPTY_THRESHOLD:.2f})... Ctrl+C to stop"
    )

    try:
        while True:
            chunk = ser.read(ser.in_waiting or 1).decode("utf-8", errors="replace")
            if not chunk:
                continue
            line_buf += chunk
            frames, line_buf = extract_csi_frames(line_buf)

            for frame in frames:
                parsed = parse_csi_frame(frame)
                if not parsed:
                    continue
                rssi, amps = parsed
                padded = (amps + [0.0] * n_amp)[:n_amp]
                rssi_buf.append(rssi)
                amp_buf.append(padded)

            now = time.monotonic()
            if len(amp_buf) == win_size and (now - last_print) >= PRINT_INTERVAL_SEC:
                w_rssi = np.array(rssi_buf, dtype=np.float32)
                w_amps = np.array(amp_buf, dtype=np.float32)
                feat = np.concatenate([
                    [w_rssi.mean(), w_rssi.std()],
                    w_amps.mean(axis=0),
                    w_amps.std(axis=0),
                    np.ptp(w_amps, axis=0),
                ]).reshape(1, -1)

                with joblib.parallel_backend("threading", n_jobs=1):
                    probs = clf.predict_proba(feat)[0]

                classes = list(clf.classes_)
                raw_label = str(classes[int(np.argmax(probs))])
                raw_conf = float(np.max(probs))

                empty_prob = float(probs[classes.index("baseline")]) if "baseline" in classes else 0.0
                occ_prob = 1.0 - empty_prob
                instant_state = "EMPTY" if empty_prob >= EMPTY_THRESHOLD else "OCCUPIED"

                if raw_label == "baseline" and empty_prob >= RESET_EMPTY_PROB:
                    empty_streak += 1
                else:
                    empty_streak = 0

                if empty_streak >= RESET_STREAK:
                    vote_buf.clear()
                    vote_buf.extend(["EMPTY"] * VOTE_WINDOW)
                    smooth_state = "EMPTY"
                else:
                    vote_buf.append(instant_state)
                    smooth_state = Counter(vote_buf).most_common(1)[0][0]

                binary_conf = empty_prob if smooth_state == "EMPTY" else occ_prob

                print(
                    f"[{smooth_state:8s} {binary_conf*100:5.1f}%] "
                    f"inst={instant_state:8s} empty={empty_prob*100:5.1f}% "
                    f"raw={raw_label:10s} ({raw_conf*100:5.1f}%)"
                )
                last_print = now
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        ser.close()


if __name__ == "__main__":
    main()
