import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

CSV_PATH = r"D:\esp_csi_lab\csi_dataset.csv"
MODEL_PATH = r"D:\esp_csi_lab\model_rf_window.joblib"
WIN_SIZE = 25
STEP_SIZE = 10
GROUPED_PRESENCE_DEFAULT = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CSI sliding-window Random Forest model.")
    parser.add_argument(
        "--grouped-presence",
        action="store_true",
        default=GROUPED_PRESENCE_DEFAULT,
        help="Train/save binary presence labels ('baseline' vs 'occupied') instead of 4-class labels.",
    )
    parser.add_argument(
        "--csv",
        default=CSV_PATH,
        help="Path to csi_dataset.csv",
    )
    parser.add_argument(
        "--out",
        default=MODEL_PATH,
        help="Output .joblib bundle path",
    )
    return parser.parse_args()


def to_presence_label(label: str) -> str:
    clean = str(label).strip().lower()
    return "baseline" if clean in {"baseline", "empty"} else "occupied"


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.csv)

    amp_cols = [c for c in df.columns if c.startswith("amp_")]
    active_cols = [
        c for c in amp_cols if pd.to_numeric(df[c], errors="coerce").std() > 1e-6
    ]

    X_rows, y_raw_rows, y_grp_rows, groups = [], [], [], []
    for (label, src), g in df.groupby(["label", "source_file"], sort=False):
        g = g.reset_index(drop=True)
        rssi = pd.to_numeric(g["rssi"], errors="coerce").fillna(0.0).to_numpy()
        amps = (
            g[active_cols]
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0.0)
            .to_numpy()
        )

        for start in range(0, len(g) - WIN_SIZE + 1, STEP_SIZE):
            end = start + WIN_SIZE
            w_amps = amps[start:end]
            w_rssi = rssi[start:end]
            # 2 + 3 * len(active_cols) -> with 52 active_cols, total = 158 features
            feat = np.concatenate([
                [w_rssi.mean(), w_rssi.std()],
                w_amps.mean(axis=0),
                w_amps.std(axis=0),
                np.ptp(w_amps, axis=0),
            ])
            X_rows.append(feat)
            y_raw_rows.append(str(label))
            y_grp_rows.append(to_presence_label(str(label)))
            groups.append(f"{src}_{start // 200}")

    X = np.vstack(X_rows)
    y_raw = np.array(y_raw_rows)
    y_grp = np.array(y_grp_rows)
    groups_arr = np.array(groups)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y_raw, groups_arr))

    # 1) Fine-grained 4-class evaluation (for paper / ablation comparison)
    clf_raw = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )
    clf_raw.fit(X[train_idx], y_raw[train_idx])
    preds_raw = clf_raw.predict(X[test_idx])

    print(
        f"[4-Class] Windows: {len(y_raw)} | Features: {X.shape[1]} | "
        f"Accuracy: {accuracy_score(y_raw[test_idx], preds_raw):.4f}"
    )
    print("Labels:", list(clf_raw.classes_))
    print(
        "Confusion Matrix:\n",
        confusion_matrix(y_raw[test_idx], preds_raw, labels=clf_raw.classes_),
    )
    print("\nReport:\n", classification_report(y_raw[test_idx], preds_raw, digits=4))

    # 2) Grouped presence evaluation (baseline vs occupied)
    clf_grp = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )
    clf_grp.fit(X[train_idx], y_grp[train_idx])
    preds_grp = clf_grp.predict(X[test_idx])

    print(
        f"[Grouped Presence] Accuracy: {accuracy_score(y_grp[test_idx], preds_grp):.4f}"
    )
    print("Labels:", list(clf_grp.classes_))
    print(
        "Confusion Matrix:\n",
        confusion_matrix(y_grp[test_idx], preds_grp, labels=clf_grp.classes_),
    )
    print("\nReport:\n", classification_report(y_grp[test_idx], preds_grp, digits=4))

    save_clf = clf_grp if args.grouped_presence else clf_raw
    save_mode = "grouped_presence" if args.grouped_presence else "multi_class"

    joblib.dump(
        {
            "model": save_clf,
            "active_cols": active_cols,
            "win_size": WIN_SIZE,
            "label_mode": save_mode,
        },
        args.out,
    )
    print(f"Saved model ({save_mode}) to {args.out}")


if __name__ == "__main__":
    main()
