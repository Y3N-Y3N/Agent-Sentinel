"""
Validate Agent-Sentinel flow extraction against a matching Zeek conn.log.

Place this file beside extracted_flows.csv and conn.log, then run:
    python validate_flows.py

If your files are elsewhere, edit PCAP_FLOWS and ZEEK_CONN_LOG below.
The script writes:
    validation_matches.csv
    validation_unmatched_extracted.csv
    validation_unmatched_zeek.csv
"""

import csv
import ipaddress
import math
from collections import defaultdict
from pathlib import Path

PCAP_FLOWS = Path("extracted_flows.csv")
ZEEK_CONN_LOG = Path("conn.log")

# A flow's start time should be close in both files. Increase this if
# the two files have slightly different capture start offsets.
START_TIME_TOLERANCE = 2.0

# Treat a numeric protocol field as an IP protocol number.
IP_PROTOCOLS = {
    "1": "icmp",
    "6": "tcp",
    "17": "udp",
    " icmp": "icmp",
    "58": "icmp6",
    "tcp": "tcp",
    "udp": "udp",
    "icmp": "icmp",
    "icmp6": "icmp6",
    "ipv6-icmp": "icmp6",
}


def normalise_protocol(value):
    value = str(value).strip().lower()
    return IP_PROTOCOLS.get(value, value)


def normalise_ip(value):
    value = str(value).strip()
    try:
        return str(ipaddress.ip_address(value))
    except ValueError:
        return value


def endpoint_key(src_ip, src_port, dst_ip, dst_port, proto):
    """Direction-independent 5-tuple key."""
    a = (normalise_ip(src_ip), str(src_port).strip())
    b = (normalise_ip(dst_ip), str(dst_port).strip())
    return (normalise_protocol(proto),) + tuple(sorted((a, b)))


def to_float(row, field):
    value = row.get(field, "")
    if value in ("", "-", "(empty)", None):
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def to_int(row, field):
    value = to_float(row, field)
    return None if value is None else int(value)


def read_zeek_conn(path):
    """Read Zeek TSV, discovering its columns from the #fields line."""
    fields = None
    records = []

    with path.open("r", encoding="utf-8", errors="replace", newline="") as file:
        for line in file:
            line = line.rstrip("\r\n")
            if not line:
                continue

            if line.startswith("#fields"):
                fields = line.split("\t")[1:]
                continue

            if line.startswith("#") or fields is None:
                continue

            values = line.split("\t")
            if len(values) != len(fields):
                continue

            row = dict(zip(fields, values))
            # Ignore malformed/incomplete records.
            required = (
                "ts", "id.orig_h", "id.orig_p", "id.resp_h",
                "id.resp_p", "proto",
            )
            if any(row.get(name) in (None, "", "-") for name in required):
                continue

            row["_start"] = to_float(row, "ts")
            row["_duration"] = to_float(row, "duration")
            row["_orig_pkts"] = to_int(row, "orig_pkts")
            row["_resp_pkts"] = to_int(row, "resp_pkts")
            row["_orig_bytes"] = to_int(row, "orig_ip_bytes")
            row["_resp_bytes"] = to_int(row, "resp_ip_bytes")
            row["_key"] = endpoint_key(
                row["id.orig_h"], row["id.orig_p"],
                row["id.resp_h"], row["id.resp_p"], row["proto"],
            )
            if row["_start"] is not None:
                records.append(row)

    if fields is None:
        raise ValueError("Could not find a Zeek #fields header in conn.log")
    return records


def read_extracted_flows(path):
    records = []
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            required = (
                "start_time", "src_ip", "src_port", "dst_ip",
                "dst_port", "proto",
            )
            if any(row.get(name) in (None, "") for name in required):
                continue

            row["_start"] = to_float(row, "start_time")
            row["_duration"] = to_float(row, "dur")
            row["_spkts"] = to_int(row, "spkts")
            row["_dpkts"] = to_int(row, "dpkts")
            row["_sbytes"] = to_int(row, "sbytes")
            row["_dbytes"] = to_int(row, "dbytes")
            row["_key"] = endpoint_key(
                row["src_ip"], row["src_port"],
                row["dst_ip"], row["dst_port"], row["proto"],
            )
            if row["_start"] is not None:
                records.append(row)
    return records


def direction_metrics(extracted, zeek):
    """Return errors for the best of forward or reversed directions."""
    options = []

    for direction, e_pkts, d_pkts, e_bytes, d_bytes in (
        ("same", "_orig_pkts", "_resp_pkts", "_orig_bytes", "_resp_bytes"),
        ("reversed", "_resp_pkts", "_orig_pkts", "_resp_bytes", "_orig_bytes"),
    ):
        comparisons = []
        for e_field, z_field in (
            ("_spkts", e_pkts),
            ("_dpkts", d_pkts),
            ("_sbytes", e_bytes),
            ("_dbytes", d_bytes),
        ):
            e_value = extracted.get(e_field)
            z_value = zeek.get(z_field)
            if e_value is not None and z_value is not None:
                comparisons.append((e_field, e_value, z_value))

        exact = sum(e == z for _, e, z in comparisons)
        absolute_error = sum(abs(e - z) for _, e, z in comparisons)
        options.append((exact, -absolute_error, direction, comparisons))

    best = max(options, key=lambda item: (item[0], item[1]))
    result = {
        "direction": best[2],
        "packet_count_match": "",
        "packet_count_abs_error": "",
        "ip_byte_match": "",
        "ip_byte_abs_error": "",
    }

    packet_pairs = [
        (extracted.get("_spkts"), zeek.get("_orig_pkts")),
        (extracted.get("_dpkts"), zeek.get("_resp_pkts")),
    ]
    byte_pairs = [
        (extracted.get("_sbytes"), zeek.get("_orig_bytes")),
        (extracted.get("_dbytes"), zeek.get("_resp_bytes")),
    ]
    if best[2] == "reversed":
        packet_pairs.reverse()
        byte_pairs.reverse()

    valid_packets = [(a, b) for a, b in packet_pairs if a is not None and b is not None]
    valid_bytes = [(a, b) for a, b in byte_pairs if a is not None and b is not None]

    if valid_packets:
        result["packet_count_match"] = all(a == b for a, b in valid_packets)
        result["packet_count_abs_error"] = sum(abs(a - b) for a, b in valid_packets)
    if valid_bytes:
        result["ip_byte_match"] = all(a == b for a, b in valid_bytes)
        result["ip_byte_abs_error"] = sum(abs(a - b) for a, b in valid_bytes)

    return result


def main():
    if not PCAP_FLOWS.exists():
        raise FileNotFoundError(f"Cannot find {PCAP_FLOWS.resolve()}")
    if not ZEEK_CONN_LOG.exists():
        raise FileNotFoundError(f"Cannot find {ZEEK_CONN_LOG.resolve()}")

    extracted = read_extracted_flows(PCAP_FLOWS)
    zeek = read_zeek_conn(ZEEK_CONN_LOG)

    # Group by direction-independent 5-tuple, then match each flow to the
    # closest unused start timestamp in the same group.
    extracted_groups = defaultdict(list)
    zeek_groups = defaultdict(list)

    for i, row in enumerate(extracted):
        extracted_groups[row["_key"]].append((i, row))
    for i, row in enumerate(zeek):
        zeek_groups[row["_key"]].append((i, row))

    matched_extracted = set()
    matched_zeek = set()
    output_rows = []

    common_keys = extracted_groups.keys() & zeek_groups.keys()

    for key in common_keys:
        e_group = extracted_groups[key]
        z_group = zeek_groups[key]

        # Candidate pairs within the time tolerance; nearest pairs win.
        candidates = []
        for e_index, e_row in e_group:
            for z_index, z_row in z_group:
                delta = abs(e_row["_start"] - z_row["_start"])
                if delta <= START_TIME_TOLERANCE:
                    candidates.append((delta, e_index, z_index))

        candidates.sort()
        for delta, e_index, z_index in candidates:
            if e_index in matched_extracted or z_index in matched_zeek:
                continue

            matched_extracted.add(e_index)
            matched_zeek.add(z_index)
            e_row = extracted[e_index]
            z_row = zeek[z_index]
            metrics = direction_metrics(e_row, z_row)

            duration_error = ""
            if e_row["_duration"] is not None and z_row["_duration"] is not None:
                duration_error = abs(e_row["_duration"] - z_row["_duration"])

            output_rows.append({
                "extracted_row": e_index + 2,
                "zeek_row": z_index + 1,
                "proto": normalise_protocol(e_row["proto"]),
                "src_ip": e_row["src_ip"],
                "src_port": e_row["src_port"],
                "dst_ip": e_row["dst_ip"],
                "dst_port": e_row["dst_port"],
                "start_time_difference_seconds": delta,
                "duration_abs_error_seconds": duration_error,
                **metrics,
            })

    matches_path = Path("validation_matches.csv")
    if output_rows:
        with matches_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(output_rows[0].keys()))
            writer.writeheader()
            writer.writerows(output_rows)
    else:
        matches_path.write_text("No matching flows found.\n", encoding="utf-8")

    def write_unmatched(path, rows, matched):
        with path.open("w", newline="", encoding="utf-8") as file:
            if not rows:
                file.write("")
                return
            # Keep original CSV columns only.
            keys = [k for k in rows[0] if not k.startswith("_")]
            writer = csv.DictWriter(file, fieldnames=keys)
            writer.writeheader()
            for index, row in enumerate(rows):
                if index not in matched:
                    writer.writerow({k: row.get(k, "") for k in keys})

    write_unmatched(
        Path("validation_unmatched_extracted.csv"), extracted, matched_extracted
    )
    write_unmatched(
        Path("validation_unmatched_zeek.csv"), zeek, matched_zeek
    )

    packet_matches = [
        row["packet_count_match"] for row in output_rows
        if row["packet_count_match"] != ""
    ]
    byte_matches = [
        row["ip_byte_match"] for row in output_rows
        if row["ip_byte_match"] != ""
    ]
    duration_errors = [
        float(row["duration_abs_error_seconds"])
        for row in output_rows if row["duration_abs_error_seconds"] != ""
    ]

    def percentage(values):
        return 100.0 * sum(bool(v) for v in values) / len(values) if values else 0.0

    print("\n========== FLOW VALIDATION ==========")
    print(f"Extracted flows loaded:       {len(extracted):,}")
    print(f"Zeek connections loaded:      {len(zeek):,}")
    print(f"Matched flows:                {len(output_rows):,}")
    print(f"Unmatched extracted flows:    {len(extracted) - len(matched_extracted):,}")
    print(f"Unmatched Zeek connections:   {len(zeek) - len(matched_zeek):,}")
    print(f"Packet counts exactly match: {percentage(packet_matches):.2f}%")
    print(f"IP bytes exactly match:       {percentage(byte_matches):.2f}%")
    if duration_errors:
        print(f"Mean duration absolute error: {sum(duration_errors) / len(duration_errors):.6f} seconds")
        print(f"Max duration absolute error:  {max(duration_errors):.6f} seconds")
    print("\nDetailed results:")
    print(f"  {matches_path.resolve()}")
    print(f"  {Path('validation_unmatched_extracted.csv').resolve()}")
    print(f"  {Path('validation_unmatched_zeek.csv').resolve()}")
    print("\nNote: unmatched flows and mismatches are expected where flow")
    print("timeouts, capture boundaries, or connection termination differ.")


if __name__ == "__main__":
    main()
