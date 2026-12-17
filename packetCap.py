
import heapq
import itertools
from dataclasses import dataclass, field
from typing import Optional

from scapy.all import IP, IPv6, TCP, UDP


# ============================================================
# Direction statistics
# ============================================================

@dataclass
class DirectionStats:
    """Maintain traffic statistics without storing every packet."""

    packets: int = 0
    bytes: int = 0

    min_size: Optional[int] = None
    max_size: int = 0

    previous_timestamp: Optional[float] = None
    interval_sum: float = 0.0
    interval_count: int = 0

    previous_interval: Optional[float] = None
    jitter_sum: float = 0.0
    jitter_count: int = 0

    syn: int = 0
    ack: int = 0
    fin: int = 0
    rst: int = 0
    psh: int = 0

    # New packet-level features
    ttl: Optional[int] = None
    tcp_window: Optional[int] = None
    tcp_initial_seq: Optional[int] = None

    def add_packet(self, timestamp, size, ttl=None, tcp=None):
        self.packets += 1
        self.bytes += size

        self.min_size = (
            size if self.min_size is None
            else min(self.min_size, size)
        )
        self.max_size = max(self.max_size, size)

        # Record the first observed TTL in this direction.
        if self.ttl is None and ttl is not None:
            self.ttl = ttl

        # Inter-arrival time and jitter.
        if self.previous_timestamp is not None:
            interval = timestamp - self.previous_timestamp

            # Ignore negative intervals caused by out-of-order timestamps.
            if interval >= 0:
                self.interval_sum += interval
                self.interval_count += 1

                if self.previous_interval is not None:
                    self.jitter_sum += abs(
                        interval - self.previous_interval
                    )
                    self.jitter_count += 1

                self.previous_interval = interval

        if (
            self.previous_timestamp is None
            or timestamp > self.previous_timestamp
        ):
            self.previous_timestamp = timestamp

        # TCP statistics.
        if tcp is not None:
            flags = int(tcp.flags)

            if self.tcp_window is None:
                self.tcp_window = int(tcp.window)

            if flags & 0x02:  # SYN
                self.syn += 1

                if self.tcp_initial_seq is None:
                    self.tcp_initial_seq = int(tcp.seq)

            if flags & 0x10:  # ACK
                self.ack += 1

            if flags & 0x01:  # FIN
                self.fin += 1

            if flags & 0x04:  # RST
                self.rst += 1

            if flags & 0x08:  # PSH
                self.psh += 1

    def average_packet_size(self):
        return self.bytes / self.packets if self.packets else 0

    def average_interarrival(self):
        return (
            self.interval_sum / self.interval_count
            if self.interval_count else 0
        )

    def jitter(self):
        return (
            self.jitter_sum / self.jitter_count
            if self.jitter_count else 0
        )


# ============================================================
# Network flow
# ============================================================

@dataclass
class NetworkFlow:
    """A bidirectional network flow with a TCP closing period."""

    src_ip: str
    dst_ip: str
    src_port: Optional[int]
    dst_port: Optional[int]
    protocol: str

    first_seen: float
    last_seen: float

    forward: DirectionStats = field(default_factory=DirectionStats)
    backward: DirectionStats = field(default_factory=DirectionStats)

    fin_directions: set = field(default_factory=set)
    expiry_version: int = 0

    close_deadline: Optional[float] = None

    @property
    def duration(self):
        return max(0, self.last_seen - self.first_seen)

    def total_packets(self):
        return self.forward.packets + self.backward.packets

    def total_bytes(self):
        return self.forward.bytes + self.backward.bytes

    def to_dict(self):
        return {
            # Flow identification
            "src_ip": self.src_ip,
            "dst_ip": self.dst_ip,
            "src_port": self.src_port,
            "dst_port": self.dst_port,
            "proto": self.protocol,

            # Timing
            "start_time": self.first_seen,
            "end_time": self.last_seen,
            "dur": self.duration,

            # Packet counts
            "spkts": self.forward.packets,
            "dpkts": self.backward.packets,

            # Byte counts
            "sbytes": self.forward.bytes,
            "dbytes": self.backward.bytes,

            # Packet sizes
            "smean": self.forward.average_packet_size(),
            "dmean": self.backward.average_packet_size(),

            "smin": self.forward.min_size or 0,
            "smax": self.forward.max_size,
            "dmin": self.backward.min_size or 0,
            "dmax": self.backward.max_size,

            # Timing statistics
            "sinpkt": self.forward.average_interarrival(),
            "dinpkt": self.backward.average_interarrival(),
            "sjit": self.forward.jitter(),
            "djit": self.backward.jitter(),

            # TCP flags
            "syn": self.forward.syn,
            "ack": self.forward.ack,
            "fin": self.forward.fin,
            "rst": self.forward.rst,

            # New UNSW-NB15-related features
            "sttl": self.forward.ttl or 0,
            "dttl": self.backward.ttl or 0,

            "swin": self.forward.tcp_window or 0,
            "dwin": self.backward.tcp_window or 0,

            "stcpb": (
                self.forward.tcp_initial_seq
                if self.forward.tcp_initial_seq is not None else 0
            ),
            "dtcpb": (
                self.backward.tcp_initial_seq
                if self.backward.tcp_initial_seq is not None else 0
            ),

            # Totals
            "total_packets": self.total_packets(),
            "total_bytes": self.total_bytes(),
        }


# ============================================================
# Flow extractor
# ============================================================

class FlowExtractor:

    def __init__(
        self,
        tcp_timeout=120,
        udp_timeout=60,
        other_timeout=60,
        tcp_close_timeout=2.0,
    ):
        self.flows = {}

        self.tcp_timeout = tcp_timeout
        self.udp_timeout = udp_timeout
        self.other_timeout = other_timeout
        self.tcp_close_timeout = tcp_close_timeout

        self.expiry_heap = []
        self.counter = itertools.count()

    # --------------------------------------------------------
    # Packet information
    # --------------------------------------------------------

    def extract_packet_info(self, packet):

        if IP in packet:
            ip = packet[IP]

            src_ip = ip.src
            dst_ip = ip.dst
            packet_size = int(ip.len or len(ip))
            protocol_number = int(ip.proto)
            ttl = int(ip.ttl)

        elif IPv6 in packet:
            ip = packet[IPv6]

            src_ip = ip.src
            dst_ip = ip.dst
            packet_size = int(ip.plen) + 40
            protocol_number = int(ip.nh)
            ttl = int(ip.hlim)

        else:
            return None

        src_port = None
        dst_port = None
        tcp = None

        if TCP in packet:
            protocol = "tcp"
            tcp = packet[TCP]

            src_port = int(tcp.sport)
            dst_port = int(tcp.dport)

        elif UDP in packet:
            protocol = "udp"

            src_port = int(packet[UDP].sport)
            dst_port = int(packet[UDP].dport)

        else:
            protocol = str(protocol_number)

        return {
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "src_port": src_port,
            "dst_port": dst_port,
            "protocol": protocol,
            "protocol_number": protocol_number,
            "packet_size": packet_size,
            "timestamp": float(packet.time),
            "ttl": ttl,
            "tcp": tcp,
        }

    # --------------------------------------------------------
    # Flow identification
    # --------------------------------------------------------

    def make_key(self, info):

        source = (
            info["src_ip"],
            info["src_port"] if info["src_port"] is not None else -1,
        )

        destination = (
            info["dst_ip"],
            info["dst_port"] if info["dst_port"] is not None else -1,
        )

        return info["protocol"], tuple(sorted((source, destination)))

    def get_timeout(self, protocol):

        if protocol == "tcp":
            return self.tcp_timeout

        if protocol == "udp":
            return self.udp_timeout

        return self.other_timeout

    # --------------------------------------------------------
    # Expiration management
    # --------------------------------------------------------

    def schedule_expiry(self, key, flow):

        flow.expiry_version += 1

        idle_expiry = (
            flow.last_seen + self.get_timeout(flow.protocol)
        )

        expiry = idle_expiry

        if flow.close_deadline is not None:
            expiry = min(expiry, flow.close_deadline)

        heapq.heappush(
            self.expiry_heap,
            (
                expiry,
                next(self.counter),
                key,
                flow.expiry_version,
            ),
        )

        self.compact_heap_if_needed()

    def compact_heap_if_needed(self):

        if len(self.expiry_heap) <= max(
            10_000,
            len(self.flows) * 3
        ):
            return

        self.expiry_heap = []

        for key, flow in self.flows.items():

            idle_expiry = (
                flow.last_seen + self.get_timeout(flow.protocol)
            )

            expiry = idle_expiry

            if flow.close_deadline is not None:
                expiry = min(expiry, flow.close_deadline)

            self.expiry_heap.append(
                (
                    expiry,
                    next(self.counter),
                    key,
                    flow.expiry_version,
                )
            )

        heapq.heapify(self.expiry_heap)

    def flush_expired(self, current_time):

        completed = []

        while (
            self.expiry_heap
            and self.expiry_heap[0][0] <= current_time
        ):

            _, _, key, version = heapq.heappop(
                self.expiry_heap
            )

            flow = self.flows.get(key)

            if flow is None or flow.expiry_version != version:
                continue

            completed.append(flow.to_dict())
            del self.flows[key]

        return completed

    # --------------------------------------------------------
    # Packet processing
    # --------------------------------------------------------

    @staticmethod
    def is_new_tcp_connection(tcp):

        """A SYN without ACK indicates a new TCP connection attempt."""

        flags = int(tcp.flags)

        return (
            bool(flags & 0x02)
            and not bool(flags & 0x10)
        )

    def create_flow(self, info):

        return NetworkFlow(
            src_ip=info["src_ip"],
            dst_ip=info["dst_ip"],
            src_port=info["src_port"],
            dst_port=info["dst_port"],
            protocol=info["protocol"],
            first_seen=info["timestamp"],
            last_seen=info["timestamp"],
        )

    def process_packet(self, packet):

        """Process one packet and return completed flow dictionaries."""

        info = self.extract_packet_info(packet)

        if info is None:
            return []

        timestamp = info["timestamp"]

        completed = self.flush_expired(timestamp)

        key = self.make_key(info)

        flow = self.flows.get(key)
        tcp = info["tcp"]

        # Handle TCP connection reuse.
        if flow is not None and flow.protocol == "tcp":

            if (
                flow.close_deadline is not None
                and tcp is not None
                and self.is_new_tcp_connection(tcp)
            ):

                completed.append(flow.to_dict())

                del self.flows[key]

                flow = None

        # Create or update flow.
        if flow is None:

            flow = self.create_flow(info)
            self.flows[key] = flow

            self.schedule_expiry(key, flow)

        elif timestamp > flow.last_seen:

            flow.last_seen = timestamp

            self.schedule_expiry(key, flow)

        # Determine packet direction.
        if (
            info["src_ip"] == flow.src_ip
            and info["src_port"] == flow.src_port
        ):
            direction = "forward"

        else:
            direction = "backward"

        stats = (
            flow.forward
            if direction == "forward"
            else flow.backward
        )

        stats.add_packet(
            timestamp,
            info["packet_size"],
            ttl=info["ttl"],
            tcp=tcp,
        )

        # TCP connection termination handling.
        if tcp is not None:

            flags = int(tcp.flags)

            if flags & 0x01:
                flow.fin_directions.add(direction)

            if (
                flags & 0x04
                or len(flow.fin_directions) == 2
            ):

                new_deadline = (
                    timestamp + self.tcp_close_timeout
                )

                if (
                    flow.close_deadline is None
                    or new_deadline < flow.close_deadline
                ):
                    flow.close_deadline = new_deadline

                self.schedule_expiry(key, flow)

        return completed

    # --------------------------------------------------------
    # Shutdown
    # --------------------------------------------------------

    def close(self):

        """Return all remaining flows and clear internal state."""

        completed = [
            flow.to_dict()
            for flow in self.flows.values()
        ]

        self.flows.clear()
        self.expiry_heap.clear()

        return completed
