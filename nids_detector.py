import argparse
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from scapy.all import IP, TCP, UDP, sniff
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler

FlowKey = Tuple[str, str, int, int, int]


def shannon_entropy(values: List[int]) -> float:
    if not values:
        return 0.0
    counts = Counter(values)
    total = len(values)
    return -sum((c / total) * math.log2(c / total) for c in counts.values() if c > 0)


@dataclass
class FlowStats:
    start_time: float
    last_seen: float
    packet_count: int = 0
    total_bytes: int = 0
    fwd_bytes: int = 0
    rev_bytes: int = 0
    syn_count: int = 0
    rst_count: int = 0
    ports_seen: List[int] = field(default_factory=list)
    src_ip: str = ""

    def update(self, pkt_len: int, ts: float, src_ip: str, dport: int, tcp_flags: int) -> None:
        self.last_seen = ts
        self.packet_count += 1
        self.total_bytes += pkt_len
        if src_ip == self.src_ip:
            self.fwd_bytes += pkt_len
        else:
            self.rev_bytes += pkt_len
        if dport > 0:
            self.ports_seen.append(dport)
        if tcp_flags & 0x02:  # SYN
            self.syn_count += 1
        if tcp_flags & 0x04:  # RST
            self.rst_count += 1

    def to_features(self) -> np.ndarray:
        duration = max(self.last_seen - self.start_time, 1e-3)
        pkt_rate = self.packet_count / duration
        byte_rate = self.total_bytes / duration
        avg_pkt_size = self.total_bytes / max(self.packet_count, 1)
        byte_ratio = self.fwd_bytes / max(self.rev_bytes, 1)
        syn_ratio = self.syn_count / max(self.packet_count, 1)
        rst_ratio = self.rst_count / max(self.packet_count, 1)
        port_ent = shannon_entropy(self.ports_seen)
        return np.array(
            [
                duration,
                float(self.packet_count),
                float(self.total_bytes),
                pkt_rate,
                byte_rate,
                avg_pkt_size,
                byte_ratio,
                syn_ratio,
                rst_ratio,
                port_ent,
            ],
            dtype=np.float64,
        )


class FlowTracker:
    def __init__(self, flow_timeout: float = 10.0) -> None:
        self.flow_timeout = flow_timeout
        self.flows: Dict[FlowKey, FlowStats] = {}
        self.host_ports: Dict[str, List[int]] = defaultdict(list)

    def _canonical_key(self, src: str, dst: str, sport: int, dport: int, proto: int) -> Tuple[FlowKey, str]:
        if (src, sport) <= (dst, dport):
            return (src, dst, sport, dport, proto), src
        return (dst, src, dport, sport, proto), dst

    def ingest_packet(self, pkt) -> List[Tuple[FlowKey, np.ndarray]]:
        if not pkt.haslayer(IP):
            return []
        now = float(getattr(pkt, "time", time.time()))
        ip = pkt[IP]
        src, dst, proto = ip.src, ip.dst, int(ip.proto)
        sport, dport, tcp_flags = 0, 0, 0

        if pkt.haslayer(TCP):
            sport = int(pkt[TCP].sport)
            dport = int(pkt[TCP].dport)
            tcp_flags = int(pkt[TCP].flags)
        elif pkt.haslayer(UDP):
            sport = int(pkt[UDP].sport)
            dport = int(pkt[UDP].dport)

        key, canonical_src = self._canonical_key(src, dst, sport, dport, proto)
        if key not in self.flows:
            self.flows[key] = FlowStats(start_time=now, last_seen=now, src_ip=canonical_src)

        self.flows[key].update(pkt_len=len(pkt), ts=now, src_ip=src, dport=dport, tcp_flags=tcp_flags)
        if dport > 0:
            self.host_ports[src].append(dport)

        return self.flush_expired(now, force=False)

    def flush_expired(self, now: float, force: bool = False) -> List[Tuple[FlowKey, np.ndarray]]:
        completed: List[Tuple[FlowKey, np.ndarray]] = []
        expired_keys = [
            k for k, v in self.flows.items() if force or (now - v.last_seen) >= self.flow_timeout
        ]
        for k in expired_keys:
            stats = self.flows.pop(k)
            vec = stats.to_features()
            # Replace flow port entropy with source-host destination port entropy to capture scan behavior
            vec[-1] = shannon_entropy(self.host_ports.get(k[0], stats.ports_seen)[-100:])
            completed.append((k, vec))
        return completed


def generate_synthetic_training_data(n_samples: int = 1200) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    # Class 0: Normal traffic
    n_norm = n_samples // 2
    normal = np.column_stack(
        [
            rng.uniform(0.2, 15.0, n_norm),
            rng.integers(5, 120, n_norm),
            rng.integers(500, 150000, n_norm),
            rng.uniform(1.0, 40.0, n_norm),
            rng.uniform(500.0, 50000.0, n_norm),
            rng.uniform(60.0, 1400.0, n_norm),
            rng.uniform(0.2, 3.0, n_norm),
            rng.uniform(0.0, 0.25, n_norm),
            rng.uniform(0.0, 0.1, n_norm),
            rng.uniform(0.0, 1.5, n_norm),
        ]
    )

    # Class 1: Port scan / high-rate flood anomaly
    n_anom = n_samples - n_norm
    anomaly = np.column_stack(
        [
            rng.uniform(0.05, 3.0, n_anom),
            rng.integers(80, 2000, n_anom),
            rng.integers(4000, 900000, n_anom),
            rng.uniform(80.0, 1500.0, n_anom),
            rng.uniform(80000.0, 2000000.0, n_anom),
            rng.uniform(40.0, 500.0, n_anom),
            rng.uniform(5.0, 50.0, n_anom),
            rng.uniform(0.5, 1.0, n_anom),
            rng.uniform(0.2, 0.9, n_anom),
            rng.uniform(2.5, 6.5, n_anom),
        ]
    )

    X = np.vstack([normal, anomaly])
    y = np.array([0] * n_norm + [1] * n_anom, dtype=int)
    return X, y


def train_models(model_path: str) -> None:
    X, y = generate_synthetic_training_data()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    iso = IsolationForest(contamination=0.1, random_state=42)
    iso.fit(X_scaled[y == 0])

    clf = RandomForestClassifier(n_estimators=120, random_state=42)
    clf.fit(X_scaled, y)

    joblib.dump({"scaler": scaler, "iso": iso, "clf": clf}, model_path)
    print(f"Saved trained NIDS models to {model_path}")


def monitor_live(model_path: str, iface: Optional[str], timeout: float, alert_log: str) -> None:
    bundle = joblib.load(model_path)
    scaler = bundle["scaler"]
    iso = bundle["iso"]
    clf = bundle["clf"]

    tracker = FlowTracker(flow_timeout=timeout)

    def process_flows(flows: List[Tuple[FlowKey, np.ndarray]]) -> None:
        if not flows:
            return
        keys = [k for k, _ in flows]
        mat = np.vstack([v for _, v in flows])
        scaled = scaler.transform(mat)
        iso_pred = iso.predict(scaled)  # -1 = anomaly, 1 = normal
        rf_proba = clf.predict_proba(scaled)[:, 1]

        with open(alert_log, "a", encoding="utf-8") as fh:
            for idx, key in enumerate(keys):
                is_anom = (iso_pred[idx] == -1) or (rf_proba[idx] >= 0.7)
                if is_anom:
                    record = {
                        "ts": round(time.time(), 3),
                        "flow": {
                            "src_ip": key[0],
                            "dst_ip": key[1],
                            "sport": key[2],
                            "dport": key[3],
                            "proto": key[4],
                        },
                        "isolation_forest_flag": int(iso_pred[idx]),
                        "attack_probability": round(float(rf_proba[idx]), 4),
                        "port_entropy": round(float(mat[idx, -1]), 4),
                        "pkt_rate": round(float(mat[idx, 3]), 2),
                    }
                    line = json.dumps(record)
                    print(f"[ALERT] {line}")
                    fh.write(line + "\n")

    print("Starting live packet capture (requires root/administrator privileges)...")
    sniff(
        iface=iface,
        filter="ip",
        store=False,
        prn=lambda pkt: process_flows(tracker.ingest_packet(pkt)),
    )
    process_flows(tracker.flush_expired(time.time(), force=True))


def main() -> None:
    parser = argparse.ArgumentParser(description="Python Flow-Based NIDS")
    parser.add_argument("--train", action="store_true", help="Train and save ML models")
    parser.add_argument("--model", default="nids_models.joblib", help="Path to model artifact")
    parser.add_argument("--iface", default=None, help="Network interface (default: all)")
    parser.add_argument("--flow-timeout", type=float, default=10.0, help="Flow idle timeout (sec)")
    parser.add_argument("--alerts", default="nids_alerts.jsonl", help="Alert output file")
    args = parser.parse_args()

    if args.train:
        train_models(args.model)
    else:
        monitor_live(args.model, args.iface, args.flow_timeout, args.alerts)


if __name__ == "__main__":
    main()
