"""Public forecast target geometry used by the CNET scoring contract."""

TARGETS = (
    ('tx_bytes_s:avg5', 'traffic', 5, 'B/s'),
    ('rx_bytes_s:avg5', 'traffic', 5, 'B/s'),
    ('tx_bytes_s:avg15', 'traffic', 15, 'B/s'),
    ('rx_bytes_s:avg15', 'traffic', 15, 'B/s'),
    ('tx_packets_s:avg5', 'traffic', 5, 'packets/s'),
    ('rx_packets_s:avg5', 'traffic', 5, 'packets/s'),
    ('agent_cpu:avg15', 'resource', 15, 'cores'),
    ('agent_wss:max15', 'resource', 15, 'bytes'),
    ('workload_cpu:avg15', 'resource', 15, 'cores'),
    ('workload_wss:avg15', 'resource', 15, 'bytes'),
    ('cilium_drop:EGRESS:Unsupported L3 protocol:avg5', 'drop', 5, 'observations/s'),
    ('cilium_drop:INGRESS:Service backend not found:avg5', 'drop', 5, 'observations/s'),
    ('cilium_drop:INGRESS:Stale or unroutable IP:avg5', 'drop', 5, 'observations/s'),
)


def target_schema():
    return [
        dict(name=name, family=family, horizon=horizon, unit=unit)
        for name, family, horizon, unit in TARGETS
    ]
