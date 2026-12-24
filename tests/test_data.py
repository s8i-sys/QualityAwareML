"""Tests for raw data validation, sentinel translation, and chronological splits."""
from datetime import datetime, timedelta

import numpy as np
import pytest

from qualityawareml.data import COLUMNS, TARGET, parse_csv, split, verify


def _make_csv(rows_data, trailing_blank_rows=2):
    header = ";".join(COLUMNS + ["", ""])
    lines = [header]
    for r in rows_data:
        lines.append(";".join(r + ["", ""]))
    for _ in range(trailing_blank_rows):
        lines.append(";" * (len(COLUMNS) + 1))
    return ("\n".join(lines) + "\n").encode("ascii")


def _sample_rows(n=12, start=datetime(2004, 3, 10, 18, 0, 0)):
    out = []
    for i in range(n):
        ts = start + timedelta(hours=i)
        co = "-200" if i == 3 else f"{1.5 + 0.1 * i:.1f}".replace(".", ",")
        s1 = "-200" if i == 4 else str(1000 + 10 * i)
        temp = "-1,5" if i == 2 else f"{12.0 + 0.5 * i:.1f}".replace(".", ",")
        out.append([
            ts.strftime("%d/%m/%Y"), ts.strftime("%H.%M.%S"),
            co, s1, "100", "5,2", "900", "120", "850", "95", "1400", "950",
            temp, "50,0", "0,7500",
        ])
    return out


def test_parse_csv_translates_sentinels_and_preserves_negative_temp():
    raw = _make_csv(_sample_rows(8), trailing_blank_rows=3)
    frame, audit = parse_csv(raw)
    assert len(frame) == 8
    assert audit["padding_rows"] == 3
    assert np.isnan(frame.iloc[3][TARGET])
    assert np.isnan(frame.iloc[4]["PT08.S1(CO)"])
    assert frame.iloc[2]["T"] == pytest.approx(-1.5)
    assert audit["sentinel_counts"][TARGET] == 1
    assert audit["sentinel_counts"]["PT08.S1(CO)"] == 1
    assert not (frame == -200).any().any()


def test_parse_csv_rejects_bad_timestamp_gap_or_invalid_values():
    rows = _sample_rows(5)
    rows[2][1] = "21.00.00"  # skips an hour
    with pytest.raises(ValueError, match="consecutive hourly"):
        parse_csv(_make_csv(rows))

    rows_rh = _sample_rows(4)
    rows_rh[1][-2] = "105,0"  # RH > 100
    with pytest.raises(ValueError, match="relative humidity"):
        parse_csv(_make_csv(rows_rh))

    rows_neg = _sample_rows(4)
    rows_neg[1][3] = "-5"  # negative non-sentinel sensor reading
    with pytest.raises(ValueError, match="negative measurement"):
        parse_csv(_make_csv(rows_neg))


def test_verify_detects_checksum_mismatch():
    digest = verify(b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    assert len(digest) == 64
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify(b"tampered", digest)


def test_split_preserves_chronological_order_without_overlap():
    frame, _ = parse_csv(_make_csv(_sample_rows(12)))
    val_start = frame.index[6]
    test_start = frame.index[9]
    parts = split(frame, val_start, test_start)

    assert len(parts["train"]) == 6
    assert len(parts["validation"]) == 3
    assert len(parts["test"]) == 3
    assert parts["train"].index.max() < parts["validation"].index.min()
    assert parts["validation"].index.max() < parts["test"].index.min()
    # Unlabeled row at index 3 stays in timeline to preserve exact gap durations.
    assert parts["train"][TARGET].isna().sum() == 1


def test_split_rejects_shuffled_or_invalid_boundaries():
    frame, _ = parse_csv(_make_csv(_sample_rows(10)))
    shuffled = frame.iloc[::-1]
    with pytest.raises(ValueError, match="Out-of-order"):
        split(shuffled, frame.index[4], frame.index[7])

    with pytest.raises(ValueError, match="Invalid split dates"):
        split(frame, frame.index[7], frame.index[4])
