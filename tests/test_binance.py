"""Tests for the Binance download/parse code. No network needed: we build tiny zips in memory."""

from __future__ import annotations

import hashlib
import io
import zipfile
from datetime import date, datetime

import polars as pl
import pytest

from perp_research.binance import epoch_unit, file_url, parse_zip, periods, verify_sha256

AGG_HEADER = "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n"
AGG_ROWS = (
    "100,90000.1,0.005,500,501,1795651200000,true\n"
    "101,90000.2,0.010,502,502,1795651200250,false\n"
)
FUNDING_CSV = (
    "calc_time,funding_interval_hours,last_funding_rate\n"
    "1795651200000,8,0.00010000\n"
    "1795680000005,8,-0.00002500\n"
)
METRICS_CSV = (
    "create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,"
    "sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
    "2026-11-26 00:05:00,BTCUSDT,90000.5,5400000000.1,1.8,1.2,1.9,0.95\n"
)


def make_zip(csv_text: str, name: str = "file.csv") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, csv_text)
    return buffer.getvalue()


def test_file_urls():
    base = "https://data.binance.vision/data/futures/um"
    day, month = date(2026, 11, 26), date(2026, 10, 1)
    assert file_url("aggTrades", "BTCUSDT", day) == (
        f"{base}/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2026-11-26.zip"
    )
    assert file_url("klines", "BTCUSDT", day) == f"{base}/daily/klines/BTCUSDT/1m/BTCUSDT-1m-2026-11-26.zip"
    assert file_url("metrics", "BTCUSDT", day) == f"{base}/daily/metrics/BTCUSDT/BTCUSDT-metrics-2026-11-26.zip"
    assert file_url("klines_1h", "BTCUSDT", month) == f"{base}/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2026-10.zip"
    assert file_url("fundingRate", "BTCUSDT", month) == (
        f"{base}/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2026-10.zip"
    )


def test_periods_daily_and_monthly():
    assert periods("daily", date(2026, 2, 27), date(2026, 3, 1)) == [
        date(2026, 2, 27), date(2026, 2, 28), date(2026, 3, 1)
    ]
    # every month that overlaps the range, including partial months at both ends
    assert periods("monthly", date(2025, 11, 15), date(2026, 2, 3)) == [
        date(2025, 11, 1), date(2025, 12, 1), date(2026, 1, 1), date(2026, 2, 1)
    ]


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


def test_parse_funding_rate():
    df = parse_zip(make_zip(FUNDING_CSV), "fundingRate")
    assert df["ts"].to_list() == [datetime(2026, 11, 26, 0, 0), datetime(2026, 11, 26, 8, 0, 0, 5_000)]
    assert df["last_funding_rate"].to_list() == [0.0001, -0.000025]


def test_parse_metrics_string_timestamp():
    df = parse_zip(make_zip(METRICS_CSV), "metrics")
    assert df["ts"][0] == datetime(2026, 11, 26, 0, 5)
    assert df["sum_open_interest"][0] == 90000.5


def test_unexpected_header_is_rejected():
    renamed = FUNDING_CSV.replace("last_funding_rate", "funding_rate")
    with pytest.raises(ValueError, match="unexpected columns"):
        parse_zip(make_zip(renamed), "fundingRate")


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
