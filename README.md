# Flow-Based Network Intrusion Detection System (NIDS)

A Python Network Intrusion Detection System that captures IP, TCP, and UDP traffic with `scapy`, aggregates bidirectional flow statistics and destination port entropy, and flags suspicious network flows using an `IsolationForest` anomaly detector and a `RandomForestClassifier`.

## How It Works

1. **Packet Capture & Flow Aggregation (`FlowTracker`):** Groups packets into bidirectional flows (`src_ip`, `dst_ip`, `sport`, `dport`, `proto`) and flushes flows after `--flow-timeout` seconds of inactivity or when capture ends.
2. **Feature Engineering (`FlowStats`):** Computes flow duration, packet count, total bytes, packet/byte rates, average packet size, forward-to-reverse byte ratio, SYN/RST flag ratios, and Shannon entropy over observed destination ports.
3. **Hybrid Detection & Alerting:** Scales features with `StandardScaler`, scores flows with `IsolationForest` and `RandomForestClassifier`, and writes alerts to `nids_alerts.jsonl` as well as stdout.

## Repository Layout

```text
python-flow-nids/
├── nids_detector.py
├── requirements.txt
└── README.md
