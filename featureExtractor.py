
import numpy as np
import pandas as pd
import torch

# ============================================================
# UNSW-NB15 feature schema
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
# Convert an extracted flow into the 42 model features
# ============================================================

def flow_to_features(flow):
    """
    Convert one flow dictionary from FlowExtractor into
    a one-row DataFrame containing the 42 UNSW-NB15 features.

    Features that cannot currently be calculated are NaN.
    The fitted preprocessor handles missing values.
    """

    duration = flow["dur"]

    forward_packets = flow["spkts"]
    backward_packets = flow["dpkts"]

    forward_bytes = flow["sbytes"]
    backward_bytes = flow["dbytes"]

    total_packets = forward_packets + backward_packets

    # Avoid division by zero.
    if duration > 0:
        rate = total_packets / duration
        forward_load = (forward_bytes * 8) / duration
        backward_load = (backward_bytes * 8) / duration
    else:
        rate = np.nan
        forward_load = np.nan
        backward_load = np.nan

    protocol = str(flow["proto"]).lower()

    is_tcp = protocol == "tcp"

    # --------------------------------------------------------
    # Features currently available from packetCap.py
    # --------------------------------------------------------

    features = {
        "dur": duration,

        "proto": protocol,

        # Application-level features are not available yet.
        "service": np.nan,
        "state": np.nan,

        "spkts": forward_packets,
        "dpkts": backward_packets,

        "sbytes": forward_bytes,
        "dbytes": backward_bytes,

        "rate": rate,

        "sttl": (
            flow["sttl"] if forward_packets > 0 else np.nan
        ),
        "dttl": (
            flow["dttl"] if backward_packets > 0 else np.nan
        ),

        "sload": forward_load,
        "dload": backward_load,

        # Loss estimates need additional packet tracking.
        "sloss": np.nan,
        "dloss": np.nan,

        "sinpkt": flow["sinpkt"],
        "dinpkt": flow["dinpkt"],

        "sjit": flow["sjit"],
        "djit": flow["djit"],

        # TCP-specific features.
        "swin": (
            flow["swin"] if is_tcp else np.nan
        ),
        "stcpb": (
            flow["stcpb"]
            if is_tcp and flow.get("syn", 0) > 0
            else np.nan
        ),
        "dtcpb": np.nan,

        "dwin": (
            flow["dwin"] if is_tcp else np.nan
        ),

        # Handshake features not implemented yet.
        "tcprtt": np.nan,
        "synack": np.nan,
        "ackdat": np.nan,

        "smean": flow["smean"],
        "dmean": flow["dmean"],

        # Application-level features.
        "trans_depth": np.nan,
        "response_body_len": np.nan,

        # Historical traffic features.
        "ct_srv_src": np.nan,
        "ct_state_ttl": np.nan,
        "ct_dst_ltm": np.nan,
        "ct_src_dport_ltm": np.nan,
        "ct_dst_sport_ltm": np.nan,
        "ct_dst_src_ltm": np.nan,

        # FTP/HTTP features.
        "is_ftp_login": np.nan,
        "ct_ftp_cmd": np.nan,
        "ct_flw_http_mthd": np.nan,

        "ct_src_ltm": np.nan,
        "ct_srv_dst": np.nan,

        # Same source/destination IP and port.
        "is_sm_ips_ports": int(
            flow["src_ip"] == flow["dst_ip"]
            and flow["src_port"] == flow["dst_port"]
        ),
    }

    # Preserve the exact training feature order.
    return pd.DataFrame(
        [features],
        columns=FEATURE_COLUMNS,
    )


# ============================================================
# Transform features into a PyTorch model input
# ============================================================

def flow_to_model_input(
    flow,
    preprocessor,
    device="cpu",
):
    """
    Convert an extracted flow into a preprocessed
    PyTorch tensor ready for IntrusionDetector.

    Args:
        flow: Dictionary returned by FlowExtractor.
        preprocessor: Fitted sklearn preprocessor.
        device: PyTorch device.

    Returns:
        Tensor with shape (1, number_of_preprocessed_features).
    """

    # Convert flow dictionary into the training schema.
    feature_df = flow_to_features(flow)

    # Apply the exact preprocessing fitted during training.
    transformed = preprocessor.transform(feature_df)

    # Convert sparse matrices into dense arrays if necessary.
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    transformed = np.asarray(
        transformed,
        dtype=np.float32,
    )

    # Convert into a PyTorch tensor.
    tensor = torch.tensor(
        transformed,
        dtype=torch.float32,
        device=device,
    )

    return tensor
