
from scapy.all import sniff, get_if_list
from modules.packetCap import FlowExtractor

# Create the flow extractor
extractor = FlowExtractor()

# Find available interfaces
interfaces = get_if_list()

print("Available network interfaces:\n")

for i, interface in enumerate(interfaces):
    print(f"{i}: {interface}")

# Select an interface
choice = int(input("\nSelect interface number: "))
selected_interface = interfaces[choice]

print(f"\nListening on: {selected_interface}")
print("Press CTRL+C to stop.\n")


def handle_packet(packet):
    """Pass captured packets into the flow extractor."""

    completed_flows = extractor.process_packet(packet)

    for flow in completed_flows:
        print("\nCompleted flow:")
        print(flow)


try:
    sniff(
        iface=selected_interface,
        prn=handle_packet,
        store=False
    )

except KeyboardInterrupt:
    print("\nStopping packet capture...")

    remaining_flows = extractor.close()

    for flow in remaining_flows:
        print("\nCompleted flow:")
        print(flow)

    print("\nCapture stopped.")
