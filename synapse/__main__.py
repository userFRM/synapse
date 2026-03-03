"""SYNAPSE CLI entry point.

Usage:
    python -m synapse encode <model_path> <output.synapse> [--levels N]
    python -m synapse decode <file.synapse> <output_path> [--level N]
    python -m synapse analyze <model_path>
    python -m synapse send <model_or_synapse> <host:port> [--min-level N]
    python -m synapse recv <port> <output_path> [--stop-at-level N]
"""

import argparse
import json
import sys


def cmd_encode(args):
    from synapse.encoder import SynapseEncoder
    encoder = SynapseEncoder()
    print(f"Encoding {args.model_path} -> {args.output}")
    encoder.encode(args.model_path, args.output, quality_levels=args.levels)
    import os
    size = os.path.getsize(args.output)
    print(f"Done. Output: {size:,} bytes")


def cmd_decode(args):
    from synapse.decoder import SynapseDecoder
    decoder = SynapseDecoder()
    if args.level is not None:
        print(f"Decoding {args.synapse_path} at level {args.level}")
        tensors = decoder.decode_level(args.synapse_path, args.level, args.output)
    else:
        print(f"Decoding {args.synapse_path} (full)")
        tensors = decoder.decode_full(args.synapse_path, args.output)
    print(f"Reconstructed {len(tensors)} tensors -> {args.output}")


def cmd_analyze(args):
    from synapse.analyzer import ModelAnalyzer
    analyzer = ModelAnalyzer()
    manifest = analyzer.analyze(args.model_path)
    print(f"Model: {args.model_path}")
    print(f"Total parameters: {manifest.total_params:,}")
    print(f"Original size: {manifest.original_size_bytes:,} bytes")
    print(f"Tensors: {len(manifest.tensors)}")
    print()
    for name, meta in manifest.tensors.items():
        rank_str = f"rank~{meta.estimated_rank}" if meta.is_decomposable else "non-SVD"
        print(f"  {name}: shape={meta.shape} dtype={meta.dtype} "
              f"importance={meta.importance:.1f} sparsity={meta.sparsity:.3f} {rank_str}")


def cmd_send(args):
    from synapse.send import main as send_main
    sys.argv = ["synapse-send", args.model_path, args.target, "--min-level", str(args.min_level)]
    send_main()


def cmd_recv(args):
    from synapse.recv import main as recv_main
    sys.argv = ["synapse-recv", str(args.port), args.output, "--stop-at-level", str(args.stop_at_level)]
    recv_main()


def main():
    parser = argparse.ArgumentParser(prog="synapse", description="SYNAPSE — Progressive Neural Network Weight Transmission")
    sub = parser.add_subparsers(dest="command", required=True)

    # encode
    p_enc = sub.add_parser("encode", help="Encode model to .synapse format")
    p_enc.add_argument("model_path")
    p_enc.add_argument("output")
    p_enc.add_argument("--levels", type=int, default=4)

    # decode
    p_dec = sub.add_parser("decode", help="Decode .synapse to model")
    p_dec.add_argument("synapse_path")
    p_dec.add_argument("output")
    p_dec.add_argument("--level", type=int, default=None)

    # analyze
    p_ana = sub.add_parser("analyze", help="Analyze model structure")
    p_ana.add_argument("model_path")

    # send
    p_snd = sub.add_parser("send", help="Stream model to receiver")
    p_snd.add_argument("model_path")
    p_snd.add_argument("target", help="host:port")
    p_snd.add_argument("--min-level", type=int, default=0)

    # recv
    p_rcv = sub.add_parser("recv", help="Receive model stream")
    p_rcv.add_argument("port", type=int)
    p_rcv.add_argument("output")
    p_rcv.add_argument("--stop-at-level", type=int, default=None)

    args = parser.parse_args()

    commands = {
        "encode": cmd_encode,
        "decode": cmd_decode,
        "analyze": cmd_analyze,
        "send": cmd_send,
        "recv": cmd_recv,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
