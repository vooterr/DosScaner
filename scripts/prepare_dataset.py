# prepare_dataset_min.py — без обработки object-колонок
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ---- CONFIG ----
RAW_DIR   = Path("data/raw/CSE-CIC-IDS2018")  # папка с *.csv/*.parquet
OUT_DIR   = Path("data")                      # базовая папка для вывода
RAND_SEED = 42
TEST_SIZE = 0.20
VAL_SIZE  = 0.20              # от остатка после теста
NAN_DROP_COL = 0.30           # дроп колонок, где NaN > 30%
# ----------------

def map_label(s: str):
    u = str(s).upper()
    if "BENIGN" in u or "NORMAL" in u: return "Normal"
    if "PORTSCAN" in u or "PORT SCAN" in u: return "PortScan"
    if "DDOS" in u: return "DDoS"
    if "DOS" in u or "SLOWLORIS" in u or "SLOWHTTP" in u: return "DoS"
    return None

def read_all_frames(raw_dir: Path) -> pd.DataFrame:
    parts = []
    csvs = sorted(raw_dir.glob("*.csv"))
    pqs  = sorted(raw_dir.glob("*.parquet"))
    if not csvs and not pqs:
        raise FileNotFoundError(f"Нет *.csv/*.parquet в: {raw_dir}")
    for p in csvs:
        parts.append(pd.read_csv(p, low_memory=False))
    for p in pqs:
        try: parts.append(pd.read_parquet(p))
        except Exception: parts.append(pd.read_parquet(p, engine="pyarrow"))
    return pd.concat(parts, ignore_index=True)

def main():
    rng = np.random.RandomState(RAND_SEED)
    (OUT_DIR/"processed").mkdir(parents=True, exist_ok=True)
    (OUT_DIR/"meta").mkdir(parents=True, exist_ok=True)

    # 1) Чтение и базовая чистка имён
    df = read_all_frames(RAW_DIR)
    df.columns = df.columns.str.strip()

    # 2) Таргет по колонке Label
    df["target"] = df["Label"].map(map_label)
    df = df[df["target"].notna()].copy()

    # 3) Удаляем идентификаторы/метки/время/протоколы (если есть)
    drop_like = {
        "flow id","flow_id",
        "src ip","dst ip","source ip","destination ip",
        "src port","dst port","destination port",
        "protocol","timestamp","time","label"
    }
    drop_cols = [c for c in df.columns if c.strip().lower() in drop_like]
    # явно выбросим служебные столбцы
    drop_cols += [c for c in ("Label","Timestamp") if c in df.columns]
    df.drop(columns=list(set(drop_cols)), inplace=True, errors="ignore")

    # 4) Чистка NaN/Inf, удаление констант, даункаст типов
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    na_frac = df.isna().mean()
    df.drop(columns=na_frac[na_frac > NAN_DROP_COL].index.tolist(), inplace=True)
    df.dropna(axis=0, inplace=True)
    df = df.loc[:, ~df.columns.duplicated()]       # дубли имён
    nunique = df.nunique(dropna=False)
    df = df.loc[:, nunique[nunique > 1].index]     # убрать константы
    for c in df.select_dtypes(include=["float64"]).columns:
        df[c] = pd.to_numeric(df[c], downcast="float")
    for c in df.select_dtypes(include=["int64"]).columns:
        df[c] = pd.to_numeric(df[c], downcast="integer")

    # 5) Рандомный стратифицированный сплит
    feats = [c for c in df.columns if c != "target"]
    X, y = df[feats], df["target"]
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RAND_SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=VAL_SIZE, stratify=y_tmp, random_state=RAND_SEED
    )

    train_df = pd.concat([X_train, y_train], axis=1)
    val_df   = pd.concat([X_val,   y_val],   axis=1)
    test_df  = pd.concat([X_test,  y_test],  axis=1)

    # 6) Сохранение
    proc = OUT_DIR/"processed"
    train_df.to_parquet(proc/"train.parquet", index=False)
    val_df.to_parquet(proc/"val.parquet",   index=False)
    test_df.to_parquet(proc/"test.parquet", index=False)
    (OUT_DIR/"meta"/"features.json").write_text(
        json.dumps(feats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 7) Краткий отчёт
    print(f"Saved to {proc} | features: {len(feats)}")
    for name, d in (("train", train_df), ("val", val_df), ("test", test_df)):
        print(f"\n{name} size: {len(d):,}")
        print(d["target"].value_counts())

if __name__ == "__main__":
    main()
