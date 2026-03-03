"""CLI: synapse-send — stream a model to a receiver.

Usage: python -m synapse.send <model_or_synapse_file> <host:port> [--min-level N]
"""

import argparse
import os
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description="SYNAPSE sender — stream model progressively")
    parser.add_argument("model_path", help="Path to model file (.safetensors, .pt, .bin) or .synapse file")
    parser.add_argument("target", help="Target host:port (e.g., localhost:9100)")
    parser.add_argument("--min-level", type=int, default=0, help="Minimum quality level to send (default: 0)")
    args = parser.parse_args()

    host, port = args.target.rsplit(":", 1)
    port = int(port)

    synapse_path = args.model_path

    # If input is not already a .synapse file, encode it first
    if not args.model_path.endswith(".synapse"):
        from synapse.encoder import SynapseEncoder
        encoder = SynapseEncoder()
        synapse_path = args.model_path + ".synapse"
        print(f"Encoding {args.model_path} -> {synapse_path}...")
        encoder.encode(args.model_path, synapse_path)
        print("Encoding complete.")

    from synapse.protocol import SynapseSender
    sender = SynapseSender(synapse_path)

    def on_level(level: int):
        print(f"  Sent level {level}")

    print(f"Connecting to {host}:{port}...")
    sender.send(host, port, min_level=args.min_level, on_level_sent=on_level)
    print("Transmission complete.")


if __name__ == "__main__":
    main()
