"""Strict parser for the original UCI ZIP, including its spreadsheet padding."""
import csv
import io
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

TARGET = "CO(GT)"
SENSORS = ["PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)", "PT08.S4(NO2)", "PT08.S5(O3)"]
COLUMNS = [
    "Date", "Time", TARGET, SENSORS[0], "NMHC(GT)", "C6H6(GT)", SENSORS[1],
    "NOx(GT)", SENSORS[2], "NO2(GT)", SENSORS[3], SENSORS[4], "T", "RH", "AH",
]


def verify(payload, expected):
    digest = sha256(payload).hexdigest()
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch. Expected {expected}, got {digest}")
    return digest


def load(source):
    archive = Path(source["archive"])
    if not archive.is_file():
        with urlopen(source["url"], timeout=60) as response:
            payload = response.read()
        verify(payload, source["sha256"])
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(payload)
    payload = archive.read_bytes()
    verify(payload, source["sha256"])
    with ZipFile(io.BytesIO(payload)) as z:
        raw = z.read("AirQualityUCI.csv")
    verify(raw, source["csv_sha256"])
    frame, audit = parse_csv(raw)
    if (len(frame) != source["rows"] or frame.index[0] != pd.Timestamp(source["first"])
            or frame.index[-1] != pd.Timestamp(source["last"])):
        raise ValueError("Unexpected coverage for this data release")
    audit.update(url=source["url"], archive_sha256=source["sha256"], csv_sha256=source["csv_sha256"])
    return frame, audit


def parse_csv(raw):
    rows = csv.reader(io.StringIO(raw.decode("ascii")), delimiter=";")
    if next(rows, None) != COLUMNS + ["", ""]:
        raise ValueError("Unexpected CSV header")
    records, padding = [], 0
    for i, row in enumerate(rows, 2):
        if len(row) != len(COLUMNS) + 2 or any(row[-2:]):
            raise ValueError(f"Malformed row {i}")
        if not any(row):
            padding += 1
            continue
        if padding or not all(row[:-2]):
            raise ValueError(f"Unexpected blank at row {i}")
        records.append(row[:-2])
    frame = pd.DataFrame(records, columns=COLUMNS)
    stamp = frame.pop("Date") + " " + frame.pop("Time")
    frame.index = pd.DatetimeIndex(pd.to_datetime(stamp, format="%d/%m/%Y %H.%M.%S"), name="hour")
    if frame.empty or not (np.diff(frame.index.as_unit("s").asi8) == 3600).all():
        raise ValueError("Expected unique, consecutive hourly timestamps in source order")
    frame = frame.apply(lambda x: pd.to_numeric(x.str.replace(",", ".", regex=False))).astype(float)
    if not np.isfinite(frame).all().all():
        raise ValueError("Non-finite raw measurements")
    frame = frame.mask(frame == -200)
    if (frame.drop(columns="T") < 0).any().any() or (frame.RH > 100).any():
        raise ValueError("Unexpected negative measurement or invalid relative humidity")
    audit = {
        "hours": len(frame), "padding_rows": padding, "first": str(frame.index[0]),
        "last": str(frame.index[-1]), "sentinel_counts": frame.isna().sum().to_dict(),
        "min_after_translation": frame.min().to_dict(), "max_after_translation": frame.max().to_dict(),
    }
    return frame, audit


def split(frame, validation_start, test_start):
    val, test = pd.Timestamp(validation_start), pd.Timestamp(test_start)
    if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
        raise ValueError("Out-of-order or duplicate timestamps")
    if not frame.index[0] < val < test <= frame.index[-1] or val not in frame.index or test not in frame.index:
        raise ValueError("Invalid split dates")
    parts = {
        "train": frame.loc[frame.index < val],
        "validation": frame.loc[(frame.index >= val) & (frame.index < test)],
        "test": frame.loc[frame.index >= test],
    }
    for name, part in parts.items():
        if part[TARGET].count() == 0:
            raise ValueError(f"No labels in {name}")
    return parts
