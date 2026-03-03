"""CLI: synapse-recv — receive a model stream progressively.

Usage: python -m synapse.recv <port> <output_path> [--stop-at-level N]
"""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="SYNAPSE receiver — receive model progressively")
    parser.add_argument("port", type=int, help="Port to listen on")
    parser.add_argument("output_path", help="Output file path (.safetensors)")
    parser.add_argument("--stop-at-level", type=int, default=None,
                        help="Stop after receiving this quality level (default: receive all)")
    args = parser.parse_args()

    from synapse.protocol import SynapseReceiver
    receiver = SynapseReceiver(args.port)

    def on_level(level: int, tensors: dict):
        total_params = sum(t.size for t in tensors.values())
        print(f"  Received level {level} — {len(tensors)} tensors, {total_params:,} params reconstructed")

    print(f"Listening on port {args.port}...")
    result = receiver.receive(
        args.output_path,
        stop_at_level=args.stop_at_level,
        on_level_received=on_level,
    )
    print(f"Saved to {args.output_path} — {len(result)} tensors")


if __name__ == "__main__":
    main()
