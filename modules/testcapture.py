
from scapy.utils import PcapReader
from modules.packetCap import FlowExtractor
import csv
import time
import os

PCAP_FILE = "sample_pcap.pcap"
OUTPUT_FILE = "extracted_flows.csv"

PROGRESS_INTERVAL = 100_000


def main():
    if not os.path.exists(PCAP_FILE):
        print(f"PCAP not found: {PCAP_FILE}")
        return

    extractor = FlowExtractor()

    packet_count = 0
    completed_count = 0
    start_time = time.perf_counter()

    file_size = os.path.getsize(PCAP_FILE) / (1024 ** 3)

    print(f"Processing: {PCAP_FILE}")
    print(f"File size: {file_size:.2f} GB")

    fieldnames = [
        "src_ip", "dst_ip", "src_port", "dst_port", "proto",
        "start_time", "end_time", "dur",
        "spkts", "dpkts", "sbytes", "dbytes",
        "smean", "dmean", "sinpkt", "dinpkt",
        "sjit", "djit", "smin", "smax", "dmin", "dmax",
        "syn", "ack", "fin", "rst",
        "total_packets", "total_bytes"
    ]

    try:
        with open(OUTPUT_FILE, "w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fieldnames)
            writer.writeheader()

            with PcapReader(PCAP_FILE) as packets:

                for packet in packets:
                    completed = extractor.process_packet(packet) or []

                    for flow in completed:
                        writer.writerow(flow)

                    packet_count += 1
                    completed_count += len(completed)

                    if packet_count % PROGRESS_INTERVAL == 0:
                        elapsed = time.perf_counter() - start_time

                        print(
                            f"Packets: {packet_count:,} | "
                            f"Flows: {completed_count:,} | "
                            f"Speed: {packet_count / elapsed:,.0f} packets/sec"
                        )

            # Save flows that have not expired or terminated.
            remaining = extractor.close() or []

            for flow in remaining:
                writer.writerow(flow)

            completed_count += len(remaining)

    except KeyboardInterrupt:
        print("\nInterrupted. Saving remaining flows...")

        remaining = extractor.close() or []

        with open(OUTPUT_FILE, "a", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fieldnames)

            for flow in remaining:
                writer.writerow(flow)

        completed_count += len(remaining)

    elapsed = time.perf_counter() - start_time

    print("\n========== RESULTS ==========")
    print(f"Packets processed: {packet_count:,}")
    print(f"Flows saved: {completed_count:,}")
    print(f"Time: {elapsed:.2f} seconds")
    print(f"Average speed: {packet_count / elapsed:,.0f} packets/sec")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
