"""Tests for the Binance download/parse code. No network needed: we build tiny zips in memory."""

from __future__ import annotations

import hashlib
import io
import zipfile
from datetime import date, datetime

import polars as pl
import pytest

from perp_research.binance import daily_url, epoch_unit, parse_zip, verify_sha256

AGG_HEADER = "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n"
AGG_ROWS = (
    "100,90000.1,0.005,500,501,1795651200000,true\n"
    "101,90000.2,0.010,502,502,1795651200250,false\n"
)


def make_zip(csv_text: str, name: str = "file.csv") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, csv_text)
    return buffer.getvalue()


def test_daily_url():
    day = date(2026, 11, 26)
    assert daily_url("aggTrades", "BTCUSDT", day) == (
        "https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/"
        "BTCUSDT-aggTrades-2026-11-26.zip"
    )
    assert daily_url("klines", "BTCUSDT", day) == (
        "https://data.binance.vision/data/futures/um/daily/klines/BTCUSDT/1m/"
        "BTCUSDT-1m-2026-11-26.zip"
    )


def test_verify_sha256_accepts_matching_and_rejects_corrupted():
    payload = b"some zip bytes"
    checksum = f"{hashlib.sha256(payload).hexdigest()}  BTCUSDT-aggTrades-2026-11-26.zip"
    verify_sha256(payload, checksum)  # no error
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_sha256(payload + b"x", checksum)


def test_parse_gives_same_result_with_and_without_header():
    with_header = parse_zip(make_zip(AGG_HEADER + AGG_ROWS), "aggTrades")
    without_header = parse_zip(make_zip(AGG_ROWS), "aggTrades")
    assert with_header.equals(without_header)
    assert with_header.height == 2


def test_parse_types_and_aggressor_side():
    df = parse_zip(make_zip(AGG_HEADER + AGG_ROWS), "aggTrades")
    assert df.schema["is_buyer_maker"] == pl.Boolean
    assert df["is_buyer_maker"].to_list() == [True, False]
    assert df["ts"][0] == datetime(2026, 11, 26, 0, 0, 0)
    assert df["ts"][1] == datetime(2026, 11, 26, 0, 0, 0, 250_000)


def test_epoch_unit_detects_ms_and_us():
    assert epoch_unit(pl.Series([1_795_651_200_000])) == "ms"
    assert epoch_unit(pl.Series([1_795_651_200_000_000])) == "us"


def test_zip_with_two_files_is_rejected():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("a.csv", AGG_ROWS)
        archive.writestr("b.csv", AGG_ROWS)
    with pytest.raises(ValueError):
        parse_zip(buffer.getvalue(), "aggTrades")
