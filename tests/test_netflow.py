"""HTTP-exchange reconstruction from header-only packets (keep-alive, long inference, chunked bodies, no-data)."""
from __future__ import annotations

from pathlib import Path

from iotesc.dataset.common import Run, Windows
from iotesc.dataset.layers_network import NETWORK_COLUMNS, network_rows
from iotesc.dataset.netflow import FIN, SYN, Pkt, exchanges

C, S = "10.77.1.101", "10.77.1.10"
ACK = 0x10


def pk(t, c2s, payload=0, flags=ACK, cport=40000):
    src, dst, sp, dp = (C, S, cport, 8000) if c2s else (S, C, 8000, cport)
    return Pkt(t, src, dst, sp, dp, flags, 40 + payload, payload, "iotesc-edge")


def test_keepalive_connection_splits_into_exchanges():
    p = [pk(0.0, True, flags=SYN), pk(0.01, False, flags=SYN | ACK), pk(0.02, True),
         pk(0.03, True, 300), pk(0.10, False, 200),                     # exchange 1
         pk(5.00, True, 310), pk(5.20, False, 210),                     # exchange 2 on the same connection
         pk(10.0, True, flags=FIN | ACK), pk(10.01, False, flags=FIN | ACK)]
    ex = exchanges(p)
    assert len(ex) == 2
    assert (ex[0]["req_payload_bytes"], ex[0]["resp_payload_bytes"], ex[0]["new_connection"]) == (300, 200, True)
    assert (ex[1]["req_payload_bytes"], ex[1]["new_connection"]) == (310, False)
    assert ex[0]["end_ts"] == 0.10 and ex[1]["start_ts"] == 5.00


def test_long_inference_silence_stays_one_exchange_and_chunks_merge():
    p = [pk(0.0, True, 100), pk(0.5, True, 100), pk(1.0, True, 100),   # chunked request body
         pk(30.0, False, 500), pk(30.01, False, 80)]                    # response after 29 s of model time
    ex = exchanges(p)
    assert len(ex) == 1
    x = ex[0]
    assert (x["req_packets"], x["req_payload_bytes"], x["resp_packets"]) == (3, 300, 2)
    assert x["time_to_first_response_s"] == 30.0 and x["outcome"] == "response_seen"


def test_packets_without_data_create_no_exchange_and_unknown_ports_ignored():
    p = [pk(0.0, True, flags=SYN), pk(0.01, False, flags=SYN | ACK), pk(1.0, True, flags=FIN | ACK),
         Pkt(2.0, C, S, 40001, 5555, ACK, 140, 100, "iotesc-edge")]
    assert exchanges(p) == []


def test_request_without_response():
    x = exchanges([pk(0.0, True, 120)])[0]
    assert x["outcome"] == "no_response" and x["resp_packets"] == 0


def test_network_rows_window_and_inventory(topo):
    ex = [{"record_type": "exec_started", "exec_id": "xa", "at": "1970-01-01T00:00:00Z"},
          {"record_type": "exec_finished", "exec_id": "xa", "finished_at": "1970-01-01T00:00:02Z"},
          {"record_type": "exec_started", "exec_id": "xb", "at": "1970-01-01T00:00:04Z"},
          {"record_type": "exec_finished", "exec_id": "xb", "finished_at": "1970-01-01T00:00:06Z"}]
    run = Run("r1", Path("."), {}, [], ex, Windows.from_executions("r1", ex), Path("."))
    pkts = [pk(0.5, True, 100), pk(0.6, False, 50), pk(4.5, True, 100, cport=40002), pk(4.6, False, 50, cport=40002),
            pk(9.0, True, 100, cport=40003)]                            # after the run: excluded
    rows = network_rows(run, pkts, topo)
    assert [r["harness_event_id"] for r in rows] == ["xa", "xb"]
    assert set(rows[0]) == set(NETWORK_COLUMNS)
    assert rows[0]["src_inventory_name"] == "agent-01" and rows[0]["dst_inventory_name"] == "ai-gateway"
    assert len({r["exchange_id"] for r in rows}) == 2 and rows[0]["tls_observed"] is False


def test_reused_tls_port_does_not_extend_the_old_exchange():
    c, s = "10.77.3.101", "10.77.3.41"

    def pk(t, up, flags, n, b0=-1):
        return Pkt(t, c, s, 40000, 8443, flags, 52 + n, n, "b", b0) if up else Pkt(t, s, c, 8443, 40000, flags, 52 + n, n, "b", b0)
    one = [pk(0.0, True, 2, 0), pk(0.1, True, 24, 500, 22), pk(0.2, False, 24, 1800, 22), pk(0.3, True, 24, 80, 20),
           pk(0.4, True, 24, 300, 23), pk(0.5, False, 24, 700, 23)]
    two = [Pkt(p.ts + 500, p.src, p.dst, p.sport, p.dport, p.flags, p.ip_len, p.payload, p.bridge, p.b0) for p in one]
    a, b = exchanges(one + two)
    assert (a["duration_s"], a["resp_packets"], a["resp_payload_bytes"]) == (0.1, 1, 700)
    assert (b["duration_s"], b["resp_packets"], b["new_connection"]) == (0.1, 1, True)
