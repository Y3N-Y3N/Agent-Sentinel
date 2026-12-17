
import time
import joblib
import torch
import numpy as np

from collections import Counter
from scapy.all import sniff

from modules.model import IntrusionDetector
from modules.packetCap import FlowExtractor
from modules.featureExtractor import (
    flows_to_features,
    flows_to_model_input,
)


# ============================================================
# Configuration
# ============================================================

MODEL_PATH = "modules/model_artifacts/intrusion_model.pth"
PREPROCESSOR_PATH = "modules/model_artifacts/preprocessor.pkl"
LABEL_ENCODER_PATH = "modules/model_artifacts/label_encoder.pkl"

NETWORK_INTERFACE = None

BATCH_SIZE = 128
FLUSH_INTERVAL = 2.0

CAPTURE_FILTER = "tcp or udp"

# Number of flows to display individually per batch.
SHOW_INDIVIDUAL_PREDICTIONS = True

# Number of most likely classes to display.
TOP_K = 3


# ============================================================
# Device selection
# ============================================================

def get_device():

    if torch.cuda.is_available():
        return torch.device("cuda")

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")

    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return torch.device("mps")

    return torch.device("cpu")


# ============================================================
# Load model and preprocessing artifacts
# ============================================================

def load_artifacts(device):

    print("[INFO] Loading preprocessing artifacts...")

    preprocessor = joblib.load(PREPROCESSOR_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)

    input_size = len(preprocessor.get_feature_names_out())

    print(f"[INFO] Preprocessed input size: {input_size}")

    print("[INFO] Loading trained model...")

    model = IntrusionDetector(input_size=input_size)

    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=device,
            weights_only=True,
        )
    except TypeError:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=device,
        )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    print("[INFO] Model loaded successfully.")
    print(f"[INFO] Classes: {list(label_encoder.classes_)}")

    return model, preprocessor, label_encoder


# ============================================================
# Prediction
# ============================================================

def predict_batch(
    flows,
    model,
    preprocessor,
    label_encoder,
    device,
):
    """Preprocess and classify a batch of network flows."""

    if not flows:
        return []

    # --------------------------------------------------------
    # Inspect raw features
    # --------------------------------------------------------

    feature_df = flows_to_features(flows)

    missing_counts = feature_df.isna().sum()
    total_missing = int(missing_counts.sum())

    total_values = feature_df.size

    print("\n========== FEATURE DIAGNOSTICS ==========")

    print(f"Flows in batch: {len(flows)}")
    print(f"Features per flow: {feature_df.shape[1]}")

    print(
        f"Missing values: {total_missing}/{total_values} "
        f"({total_missing / total_values:.2%})"
    )

    missing_features = missing_counts[missing_counts > 0]

    if not missing_features.empty:
        print("\nFeatures containing missing values:")

        for feature, count in missing_features.items():
            print(f"  {feature}: {count}/{len(flows)}")

    print("=========================================")

    # --------------------------------------------------------
    # Preprocess features
    # --------------------------------------------------------

    X = flows_to_model_input(
        flows,
        preprocessor,
        device=device,
    )

    print(f"[INFO] Model input shape: {tuple(X.shape)}")

    # --------------------------------------------------------
    # Neural network inference
    # --------------------------------------------------------

    with torch.no_grad():

        logits = model(X)

        probabilities = torch.softmax(logits, dim=1)

        confidences, predictions = torch.max(
            probabilities,
            dim=1,
        )

    predicted_indices = predictions.cpu().numpy()

    labels = label_encoder.inverse_transform(
        predicted_indices
    )

    probability_values = probabilities.cpu().numpy()
    confidence_values = confidences.cpu().numpy()

    # --------------------------------------------------------
    # Display individual predictions
    # --------------------------------------------------------

    if SHOW_INDIVIDUAL_PREDICTIONS:

        for flow, label, confidence, probs in zip(
            flows,
            labels,
            confidence_values,
            probability_values,
        ):

            print("\n-----------------------------------------")

            print(
                f"Flow: {flow['src_ip']}:{flow['src_port']} "
                f"-> {flow['dst_ip']}:{flow['dst_port']}"
            )

            print(f"Protocol: {flow['proto'].upper()}")

            print(
                f"Prediction: {label} "
                f"({confidence:.2%})"
            )

            top_indices = np.argsort(probs)[-TOP_K:][::-1]

            print("Top predictions:")

            for index in top_indices:

                attack_name = label_encoder.inverse_transform(
                    [index]
                )[0]

                print(
                    f"  {attack_name}: {probs[index]:.2%}"
                )

    return labels.tolist()


# ============================================================
# Live network capture
# ============================================================

def capture_live(
    model,
    preprocessor,
    label_encoder,
    device,
):

    flow_extractor = FlowExtractor()

    pending_flows = []

    packets_processed = 0
    flows_processed = 0

    prediction_counts = Counter()

    last_flush = time.monotonic()

    print("\n======================================")
    print("       AGENT-SENTINEL IDS")
    print("======================================")

    print("[INFO] Starting live capture...")
    print(f"[INFO] Interface: {NETWORK_INTERFACE or 'Default'}")
    print(f"[INFO] Batch size: {BATCH_SIZE}")
    print(f"[INFO] Flush interval: {FLUSH_INTERVAL}s")
    print("[INFO] Press CTRL+C to stop.\n")

    def process_pending():

        nonlocal flows_processed

        if not pending_flows:
            return

        batch = pending_flows.copy()
        pending_flows.clear()

        try:

            labels = predict_batch(
                batch,
                model,
                preprocessor,
                label_encoder,
                device,
            )

            prediction_counts.update(labels)

            flows_processed += len(labels)

        except Exception as error:

            print(f"[ERROR] Prediction failed: {error}")

    def process_packet(packet):

        nonlocal packets_processed
        nonlocal last_flush

        packets_processed += 1

        completed = flow_extractor.process_packet(packet)

        if completed:

            if isinstance(completed, dict):
                pending_flows.append(completed)
            else:
                pending_flows.extend(completed)

        # Flush when batch is full.
        if len(pending_flows) >= BATCH_SIZE:

            process_pending()
            last_flush = time.monotonic()

    try:

        while True:

            # Timeout allows periodic flushing even when traffic
            # is quiet.
            sniff(
                iface=NETWORK_INTERFACE,
                prn=process_packet,
                store=False,
                filter=CAPTURE_FILTER,
                timeout=1,
            )

            # Flush smaller batches periodically.
            if (
                pending_flows
                and time.monotonic() - last_flush >= FLUSH_INTERVAL
            ):

                process_pending()
                last_flush = time.monotonic()

    except KeyboardInterrupt:

        print("\n[INFO] Stopping capture...")

    finally:

        # Process completed flows waiting in the buffer.
        process_pending()

        # Finalise remaining active flows.
        remaining = flow_extractor.close()

        if remaining:

            if isinstance(remaining, dict):
                pending_flows.append(remaining)
            else:
                pending_flows.extend(remaining)

        # Process final flows.
        process_pending()

    # --------------------------------------------------------
    # Capture summary
    # --------------------------------------------------------

    print("\n======================================")
    print("          CAPTURE SUMMARY")
    print("======================================")

    print(f"Packets captured: {packets_processed}")
    print(f"Flows classified: {flows_processed}")

    print("\nPrediction distribution:")

    if prediction_counts:

        for label, count in prediction_counts.most_common():

            percentage = count / flows_processed * 100

            print(
                f"{label}: {count} "
                f"({percentage:.2f}%)"
            )

    else:

        print("No flows were classified.")

    print("======================================")


# ============================================================
# Main entry point
# ============================================================

def main():

    print("\n======================================")
    print("       AGENT-SENTINEL IDS")
    print("======================================")

    device = get_device()

    print(f"[INFO] Device: {device}")

    model, preprocessor, label_encoder = load_artifacts(
        device
    )

    capture_live(
        model,
        preprocessor,
        label_encoder,
        device,
    )


if __name__ == "__main__":
    main()
