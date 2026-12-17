
from collections import deque
from typing import Optional

import numpy as np
import pandas as pd
import torch


# ============================================================
# Model feature order
# Must match the order used when training the model.
# ============================================================

FEATURE_COLUMNS = [
    "dur",
    "proto",
    "service",
    "state",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "sttl",
    "dttl",
    "sload",
    "dload",
    "sloss",
    "dloss",
    "sinpkt",
    "dinpkt",
    "sjit",
    "djit",
    "swin",
    "stcpb",
    "dtcpb",
    "dwin",
    "tcprtt",
    "synack",
    "ackdat",
    "smean",
    "dmean",
    "trans_depth",
    "response_body_len",
    "ct_srv_src",
    "ct_state_ttl",
    "ct_dst_ltm",
    "ct_src_dport_ltm",
    "ct_dst_sport_ltm",
    "ct_dst_src_ltm",
    "is_ftp_login",
    "ct_ftp_cmd",
    "ct_flw_http_mthd",
    "ct_src_ltm",
    "ct_srv_dst",
    "is_sm_ips_ports",
]


# ============================================================
# Helpers
# ============================================================

def safe_float(value, default=np.nan):
    """Convert a value to float without raising an exception."""

    if value is None:
        return default

    try:
        result = float(value)

        if not np.isfinite(result):
            return default

        return result

    except (TypeError, ValueError):
        return default


def safe_int(value, default=np.nan):
    """Convert a value to integer-like float."""

    result = safe_float(value, default)

    if pd.isna(result):
        return default

    return int(result)


def get_service(dst_port):
    """
    Infer a likely service from the destination port.

    This is an approximation. Port numbers do not guarantee
    which application protocol is actually being used.
    """

    services = {
        20: "ftp-data",
        21: "ftp",
        22: "ssh",
        23: "telnet",
        25: "smtp",
        53: "dns",
        67: "dhcp",
        68: "dhcp",
        69: "tftp",
        80: "http",
        110: "pop3",
        123: "ntp",
        143: "imap",
        161: "snmp",
        162: "snmp",
        179: "bgp",
        443: "https",
        445: "smb",
        465: "smtps",
        514: "syslog",
        587: "smtp",
        993: "imaps",
        995: "pop3s",
        1433: "mssql",
        1521: "oracle",
        3306: "mysql",
        3389: "rdp",
        5353: "mdns",
        5432: "postgresql",
        5900: "vnc",
        8080: "http",
        8443: "https",
    }

    port = safe_int(dst_port, default=None)

    if port is None or pd.isna(port):
        return "-"

    return services.get(port, "-")


def get_connection_state(flow):
    """
    Approximate the UNSW-NB15 connection state.

    These are inferred from observed flow-level TCP flags.
    They are not equivalent to a complete TCP state machine.
    """

    proto = str(flow.get("proto", "")).lower()

    syn = safe_int(flow.get("syn", 0), default=0)
    ack = safe_int(flow.get("ack", 0), default=0)
    fin = safe_int(flow.get("fin", 0), default=0)
    rst = safe_int(flow.get("rst", 0), default=0)

    spkts = safe_float(flow.get("spkts"), 0)
    dpkts = safe_float(flow.get("dpkts"), 0)

    # TCP connection states
    if proto == "tcp":

        if rst > 0:
            return "RST"

        if fin > 0:
            return "FIN"

        if syn > 0 and ack == 0:
            return "REQ"

        if spkts > 0 and dpkts > 0:
            return "CON"

        return "INT"

    # Approximate UDP states
    if proto == "udp":

        if spkts > 0 and dpkts > 0:
            return "CON"

        return "INT"

    return "INT"


# ============================================================
# Historical connection features
# ============================================================

class FlowContextTracker:
    """
    Maintains information about the previous 100 flows.

    Calculates the UNSW-NB15-style connection count features.

    IMPORTANT:
    These are approximations of the original dataset's
    historical features. Exact reproduction requires matching
    its original connection ordering and feature-generation rules.
    """

    def __init__(self, window_size=100):

        self.window_size = window_size
        self.history = deque(maxlen=window_size)

    def reset(self):
        """Clear historical connection information."""

        self.history.clear()

    def calculate(self, flow, service, state):

        src_ip = flow.get("src_ip")
        dst_ip = flow.get("dst_ip")

        src_port = flow.get("src_port")
        dst_port = flow.get("dst_port")

        sttl = flow.get("sttl")

        features = {
            "ct_srv_src": 0,
            "ct_state_ttl": 0,
            "ct_dst_ltm": 0,
            "ct_src_dport_ltm": 0,
            "ct_dst_sport_ltm": 0,
            "ct_dst_src_ltm": 0,
            "ct_src_ltm": 0,
            "ct_srv_dst": 0,
        }

        # Compare against previous connections.
        # The current flow is added only after counting.

        for previous in self.history:

            if (
                previous["service"] == service
                and previous["src_ip"] == src_ip
            ):
                features["ct_srv_src"] += 1

            if (
                previous["state"] == state
                and previous["sttl"] == sttl
            ):
                features["ct_state_ttl"] += 1

            if previous["dst_ip"] == dst_ip:
                features["ct_dst_ltm"] += 1

            if (
                previous["src_ip"] == src_ip
                and previous["dst_port"] == dst_port
            ):
                features["ct_src_dport_ltm"] += 1

            if (
                previous["dst_ip"] == dst_ip
                and previous["src_port"] == src_port
            ):
                features["ct_dst_sport_ltm"] += 1

            if (
                previous["src_ip"] == src_ip
                and previous["dst_ip"] == dst_ip
            ):
                features["ct_dst_src_ltm"] += 1

            if previous["src_ip"] == src_ip:
                features["ct_src_ltm"] += 1

            if (
                previous["service"] == service
                and previous["dst_ip"] == dst_ip
            ):
                features["ct_srv_dst"] += 1

        self.history.append({
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "src_port": src_port,
            "dst_port": dst_port,
            "service": service,
            "state": state,
            "sttl": sttl,
        })

        return features


# Persistent tracker for live capture.
# It retains context between calls to flows_to_features().
DEFAULT_CONTEXT_TRACKER = FlowContextTracker(window_size=100)


# ============================================================
# Individual flow feature extraction
# ============================================================

def flow_to_feature_dict(
    flow,
    context_tracker: Optional[FlowContextTracker] = None
):
    """
    Convert one extracted network flow into the 42 model features.

    Expected flow keys are produced by packetCap.py.
    """

    if context_tracker is None:
        context_tracker = DEFAULT_CONTEXT_TRACKER

    # --------------------------------------------------------
    # Basic flow information
    # --------------------------------------------------------

    proto = str(flow.get("proto", "")).lower()

    src_ip = flow.get("src_ip")
    dst_ip = flow.get("dst_ip")

    src_port = flow.get("src_port")
    dst_port = flow.get("dst_port")

    dur = safe_float(flow.get("dur"))

    spkts = safe_float(flow.get("spkts"), 0)
    dpkts = safe_float(flow.get("dpkts"), 0)

    sbytes = safe_float(flow.get("sbytes"), 0)
    dbytes = safe_float(flow.get("dbytes"), 0)

    total_packets = spkts + dpkts

    # --------------------------------------------------------
    # Service and connection state
    # --------------------------------------------------------

    service = get_service(dst_port)
    state = get_connection_state(flow)

    # --------------------------------------------------------
    # Packet rates and loads
    # --------------------------------------------------------

    if not pd.isna(dur) and dur > 0:

        rate = total_packets / dur

        sload = (sbytes * 8) / dur
        dload = (dbytes * 8) / dur

    else:
        rate = np.nan
        sload = np.nan
        dload = np.nan

    # --------------------------------------------------------
    # Packet averages
    # --------------------------------------------------------

    smean = safe_float(flow.get("smean"))

    if pd.isna(smean):
        smean = sbytes / spkts if spkts > 0 else np.nan

    dmean = safe_float(flow.get("dmean"))

    if pd.isna(dmean):
        dmean = dbytes / dpkts if dpkts > 0 else np.nan

    # --------------------------------------------------------
    # TTL values
    # --------------------------------------------------------

    sttl = safe_float(flow.get("sttl"))
    dttl = safe_float(flow.get("dttl"))

    # --------------------------------------------------------
    # Inter-packet timing and jitter
    # --------------------------------------------------------

    sinpkt = safe_float(flow.get("sinpkt"))
    dinpkt = safe_float(flow.get("dinpkt"))

    sjit = safe_float(flow.get("sjit"))
    djit = safe_float(flow.get("djit"))

    # --------------------------------------------------------
    # TCP information
    # --------------------------------------------------------

    swin = safe_float(flow.get("swin"))
    dwin = safe_float(flow.get("dwin"))

    stcpb = safe_float(flow.get("stcpb"))
    dtcpb = safe_float(flow.get("dtcpb"))

    # These require handshake timing information.
    # Do not invent values when the extractor has not calculated them.
    tcprtt = safe_float(flow.get("tcprtt"))
    synack = safe_float(flow.get("synack"))
    ackdat = safe_float(flow.get("ackdat"))

    # Packet loss requires retransmission or sequence-gap tracking.
    sloss = safe_float(flow.get("sloss"))
    dloss = safe_float(flow.get("dloss"))

    # --------------------------------------------------------
    # Application-layer features
    # --------------------------------------------------------

    is_http = service in ("http", "https")
    is_ftp = service in ("ftp", "ftp-data")

    # These features need application-layer inspection.
    trans_depth = safe_float(flow.get("trans_depth"))
    response_body_len = safe_float(flow.get("response_body_len"))

    is_ftp_login = safe_float(flow.get("is_ftp_login"))
    ct_ftp_cmd = safe_float(flow.get("ct_ftp_cmd"))
    ct_flw_http_mthd = safe_float(flow.get("ct_flw_http_mthd"))

    # If the flow definitely isn't using the relevant service,
    # these application-specific features are zero.
    if not is_http and pd.isna(trans_depth):
        trans_depth = 0

    if not is_http and pd.isna(response_body_len):
        response_body_len = 0

    if not is_http and pd.isna(ct_flw_http_mthd):
        ct_flw_http_mthd = 0

    if not is_ftp and pd.isna(is_ftp_login):
        is_ftp_login = 0

    if not is_ftp and pd.isna(ct_ftp_cmd):
        ct_ftp_cmd = 0

    # --------------------------------------------------------
    # Historical connection features
    # --------------------------------------------------------

    context = context_tracker.calculate(
        flow=flow,
        service=service,
        state=state,
    )

    # --------------------------------------------------------
    # Same source/destination IP and port
    # --------------------------------------------------------

    if (
        src_ip is not None
        and dst_ip is not None
        and src_port is not None
        and dst_port is not None
    ):
        is_sm_ips_ports = int(
            src_ip == dst_ip and src_port == dst_port
        )
    else:
        is_sm_ips_ports = np.nan

    # --------------------------------------------------------
    # Final feature dictionary
    # --------------------------------------------------------

    features = {
        "dur": dur,
        "proto": proto,
        "service": service,
        "state": state,

        "spkts": spkts,
        "dpkts": dpkts,
        "sbytes": sbytes,
        "dbytes": dbytes,

        "rate": rate,

        "sttl": sttl,
        "dttl": dttl,

        "sload": sload,
        "dload": dload,

        "sloss": sloss,
        "dloss": dloss,

        "sinpkt": sinpkt,
        "dinpkt": dinpkt,

        "sjit": sjit,
        "djit": djit,

        "swin": swin,
        "stcpb": stcpb,
        "dtcpb": dtcpb,
        "dwin": dwin,

        "tcprtt": tcprtt,
        "synack": synack,
        "ackdat": ackdat,

        "smean": smean,
        "dmean": dmean,

        "trans_depth": trans_depth,
        "response_body_len": response_body_len,

        "ct_srv_src": context["ct_srv_src"],
        "ct_state_ttl": context["ct_state_ttl"],
        "ct_dst_ltm": context["ct_dst_ltm"],
        "ct_src_dport_ltm": context["ct_src_dport_ltm"],
        "ct_dst_sport_ltm": context["ct_dst_sport_ltm"],
        "ct_dst_src_ltm": context["ct_dst_src_ltm"],

        "is_ftp_login": is_ftp_login,
        "ct_ftp_cmd": ct_ftp_cmd,
        "ct_flw_http_mthd": ct_flw_http_mthd,

        "ct_src_ltm": context["ct_src_ltm"],
        "ct_srv_dst": context["ct_srv_dst"],

        "is_sm_ips_ports": is_sm_ips_ports,
    }

    return features


# ============================================================
# Public feature extraction functions
# ============================================================

def flow_to_features(
    flow,
    context_tracker: Optional[FlowContextTracker] = None
):
    """Convert a single flow into a one-row DataFrame."""

    features = flow_to_feature_dict(
        flow,
        context_tracker=context_tracker,
    )

    return pd.DataFrame(
        [features],
        columns=FEATURE_COLUMNS,
    )


def flows_to_features(
    flows,
    context_tracker: Optional[FlowContextTracker] = None
):
    """
    Convert multiple flows into a DataFrame.

    The default tracker persists between calls, allowing live
    capture to build historical connection features over time.
    """

    if context_tracker is None:
        context_tracker = DEFAULT_CONTEXT_TRACKER

    rows = []

    for flow in flows:

        features = flow_to_feature_dict(
            flow,
            context_tracker=context_tracker,
        )

        rows.append(features)

    return pd.DataFrame(
        rows,
        columns=FEATURE_COLUMNS,
    )


# ============================================================
# Convert features into model input
# ============================================================

def flows_to_model_input(
    flows,
    preprocessor,
    device="cpu",
):
    """
    Convert extracted flows into a PyTorch tensor.

    Uses the same fitted preprocessor used during training.
    """

    if isinstance(flows, pd.DataFrame):
        feature_df = flows
    else:
        feature_df = flows_to_features(flows)

    # Guarantee correct column order.
    feature_df = feature_df[FEATURE_COLUMNS]

    # Apply the fitted training preprocessor.
    X = preprocessor.transform(feature_df)

    # OneHotEncoder may produce a sparse matrix.
    if hasattr(X, "toarray"):
        X = X.toarray()

    X = np.asarray(X, dtype=np.float32)

    return torch.tensor(
        X,
        dtype=torch.float32,
        device=device,
    )
