"""TON_IoT adapter (Phase 9)."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

NETWORK_FILE = "Train_Test_datasets/Train_Test_Network_dataset/train_test_network.csv"
IOT_DIR = "Train_Test_datasets/Train_Test_IoT_dataset"
DEVICES = ("Fridge", "Garage_Door", "GPS_Tracker", "Modbus", "Motion_Light", "Thermostat", "Weather")
SENSORS = {   # device -> {column: parser}; booleans become 0/1
    "Fridge": ["fridge_temperature", "temp_condition"],
    "Garage_Door": ["door_state", "sphone_signal"],
    "GPS_Tracker": ["latitude", "longitude"],
    "Modbus": ["FC1_Read_Input_Register", "FC2_Read_Discrete_Value", "FC3_Read_Holding_Register", "FC4_Read_Coil"],
    "Motion_Light": ["motion_status", "light_status"],
    "Thermostat": ["current_temperature", "thermostat_status"],
    "Weather": ["temperature", "pressure", "humidity"],
}
OUR_SENSOR_TYPE = {"fridge_temperature": "temperature_sensor", "current_temperature": "temperature_sensor",
                   "temperature": "temperature_sensor", "humidity": "humidity_sensor", "motion_status": "motion_sensor"}
BOOL_WORDS = {"on": 1, "off": 0, "open": 1, "closed": 0, "true": 1, "false": 0, "high": 1, "low": 0, "1": 1, "0": 0}
COMMON_FEATURES = ["log_duration", "req_packets", "resp_packets", "log_req_bytes", "log_resp_bytes", "log_resp_req_ratio"]
FORBIDDEN_OUTPUT = {"oracle_authorization", "expected_gateway_decision", "attack_success", "effective_escalation",
                    "endpoint_class", "y_ai", "decision"}


def _read(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    d.columns = [c.strip() for c in d.columns]
    d["source_file"] = path.name
    d["source_row"] = np.arange(len(d))
    return d.rename(columns={"label": "ton_label", "type": "ton_type"})


def _bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().map(BOOL_WORDS).astype("float")


def parse_timestamp(date: pd.Series, time: pd.Series) -> pd.Series:
    """TON_IoT IoT dates look like '25-Apr-19' and times like ' 19:19:40 ' or '8:59:02'."""
    s = date.astype(str).str.strip() + " " + time.astype(str).str.strip()
    return pd.to_datetime(s, format="%d-%b-%y %H:%M:%S", errors="coerce", utc=True)


def load_iot(root: str | Path) -> dict[str, pd.DataFrame]:
    out = {}
    for dev in DEVICES:
        d = _read(Path(root) / IOT_DIR / f"Train_Test_IoT_{dev}.csv")
        for c in SENSORS[dev]:
            num = pd.to_numeric(d[c], errors="coerce")
            d[c] = num if num.notna().mean() > 0.99 else _bool(d[c])
        d["timestamp"] = parse_timestamp(d["date"], d["time"])
        d["device"] = dev
        out[dev] = d
    return out


def to_device_activity(iot: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Long format aligned with our device_activity.csv, plus provenance and the original TON_IoT labels."""
    rows = []
    for dev, d in iot.items():
        for c in SENSORS[dev]:
            rows.append(pd.DataFrame({
                "event_source": "ton_iot", "device_id": f"ton-{dev.lower()}", "timestamp": d["timestamp"],
                "sensor_type": OUR_SENSOR_TYPE.get(c, f"ton:{c}"), "ton_field": c, "unit": None, "value": d[c],
                "ton_label": d["ton_label"], "ton_type": d["ton_type"], "source_file": d["source_file"],
                "source_row": d["source_row"]}))
    out = pd.concat(rows, ignore_index=True)
    assert not FORBIDDEN_OUTPUT & set(out.columns)
    return out


def load_network(root: str | Path) -> pd.DataFrame:
    d = _read(Path(root) / NETWORK_FILE)
    for c in ("duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts", "src_port", "dst_port"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def common_features(d: pd.DataFrame, *, duration: str, req_bytes: str, resp_bytes: str, req_pkts: str,
                    resp_pkts: str) -> pd.DataFrame:
    """The behavioural features both datasets measure (no time-to-first-response, no tail time)."""
    rq = d[req_bytes].astype(float).clip(lower=0)
    rs = d[resp_bytes].astype(float).clip(lower=0)
    f = pd.DataFrame({"log_duration": np.log1p(d[duration].astype(float).clip(lower=0)),
                      "req_packets": d[req_pkts].astype(float), "resp_packets": d[resp_pkts].astype(float),
                      "log_req_bytes": np.log1p(rq), "log_resp_bytes": np.log1p(rs)}, index=d.index)
    f["log_resp_req_ratio"] = f["log_resp_bytes"] - f["log_req_bytes"]
    return f[COMMON_FEATURES]


def ton_common(d: pd.DataFrame) -> pd.DataFrame:
    return common_features(d, duration="duration", req_bytes="src_bytes", resp_bytes="dst_bytes", req_pkts="src_pkts",
                           resp_pkts="dst_pkts")


def ours_common(x: pd.DataFrame) -> pd.DataFrame:
    return common_features(x, duration="duration_s", req_bytes="req_payload_bytes", resp_bytes="resp_payload_bytes",
                           req_pkts="req_packets", resp_pkts="resp_packets")


def date_ordinal(ts: pd.Series) -> pd.Series:
    return ts.dt.tz_convert(None).dt.normalize().map(lambda t: t.toordinal() if pd.notna(t) else np.nan)


def time_features(ts: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"day_ordinal": date_ordinal(ts) - dt.date(2019, 1, 1).toordinal(),
                         "seconds_of_day": ts.dt.hour * 3600 + ts.dt.minute * 60 + ts.dt.second}, index=ts.index)
