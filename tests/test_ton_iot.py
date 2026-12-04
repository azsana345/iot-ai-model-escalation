"""Phase 9: TON_IoT adapter (synthetic fixtures always; the real subset only when downloaded and verified)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from iotesc.external import ton_iot as T

from .conftest import ROOT

TON = ROOT / "datasets/external/ton_iot/2024-02-08"


def write_fake(root):
    d = root / T.IOT_DIR
    d.mkdir(parents=True)
    rows = {"Fridge": "fridge_temperature,temp_condition\n9.0,high\n4.5, low ",
            "Garage_Door": "door_state,sphone_signal\nclosed,0\nopen,true",
            "GPS_Tracker": "latitude,longitude\n1.0,2.0\n3.0,4.0",
            "Modbus": "FC1_Read_Input_Register,FC2_Read_Discrete_Value,FC3_Read_Holding_Register,FC4_Read_Coil\n1,2,3,4\n5,6,7,8",
            "Motion_Light": "motion_status,light_status\n0, off\n1, on",
            "Thermostat": "current_temperature,thermostat_status\n30.5,1\n29.0,0",
            "Weather": "temperature,pressure,humidity\n40.8,-0.1,38.3\n41.0,0.2,39.0"}
    for dev, body in rows.items():
        head, *data = body.split("\n")
        lines = ["﻿date,time," + head + ",label,type",
                 f"25-Apr-19, 19:19:40 ,{data[0]},1,ddos", f"31-Mar-19,8:59:02,{data[1]},0,normal"]
        (d / f"Train_Test_IoT_{dev}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    n = root / T.NETWORK_FILE
    n.parent.mkdir(parents=True)
    n.write_text("﻿src_ip,src_port,dst_ip,dst_port,proto,service,duration,src_bytes,dst_bytes,src_pkts,dst_pkts,label,type\n"
                 "1.1.1.1,1,2.2.2.2,80,tcp,http,7.5,1400,2000,2,2,0,normal\n", encoding="utf-8")


def test_iot_adapter_parses_bom_times_booleans_and_keeps_original_labels(tmp_path):
    write_fake(tmp_path)
    iot = T.load_iot(tmp_path)
    f = iot["Fridge"]
    assert list(f["ton_label"]) == [1, 0] and list(f["ton_type"]) == ["ddos", "normal"]
    assert str(f["timestamp"].iloc[0]) == "2019-04-25 19:19:40+00:00" and f["timestamp"].notna().all()
    assert list(f["temp_condition"]) == [1.0, 0.0]                       # 'high'/' low ' -> 1/0
    assert list(iot["Garage_Door"]["sphone_signal"]) == [0.0, 1.0]       # '0'/'true'
    assert list(iot["Motion_Light"]["light_status"]) == [0.0, 1.0]
    assert list(f["source_row"]) == [0, 1] and set(f["source_file"]) == {"Train_Test_IoT_Fridge.csv"}


def test_device_activity_mapping_has_no_authorization_labels(tmp_path):
    write_fake(tmp_path)
    da = T.to_device_activity(T.load_iot(tmp_path))
    assert not T.FORBIDDEN_OUTPUT & set(da.columns)
    assert set(da.loc[da["ton_field"] == "humidity", "sensor_type"]) == {"humidity_sensor"}
    assert set(da.loc[da["ton_field"] == "latitude", "sensor_type"]) == {"ton:latitude"}   # no invented equivalence
    assert da["unit"].isna().all() and set(da["event_source"]) == {"ton_iot"}
    assert len(da) == sum(len(T.SENSORS[d]) * 2 for d in T.DEVICES)


def test_common_features_match_between_datasets(tmp_path):
    write_fake(tmp_path)
    ton = T.ton_common(T.load_network(tmp_path)).iloc[0]
    ours = T.ours_common(pd.DataFrame({"duration_s": [7.5], "req_payload_bytes": [1400], "resp_payload_bytes": [2000],
                                       "req_packets": [2], "resp_packets": [2]})).iloc[0]
    assert np.allclose(ton.to_numpy(), ours.to_numpy())
    assert list(ton.index) == T.COMMON_FEATURES


@pytest.mark.skipif(not (TON / "MANIFEST.json").exists(), reason="TON_IoT subset not downloaded")
def test_real_subset_matches_manifest_and_loads():
    import hashlib
    man = json.loads((ROOT / "configs/external/ton_iot_subset.json").read_text())
    for f in man["files"]:
        assert hashlib.sha256((TON / f["path"]).read_bytes()).hexdigest() == f["sha256"], f["path"]
    iot = T.load_iot(TON)
    assert all(d["timestamp"].notna().all() for d in iot.values())
    assert sum(len(d) for d in iot.values()) == 261119
    assert len(T.load_network(TON)) == 211043
