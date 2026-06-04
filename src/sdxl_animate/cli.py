from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import torch
import yaml

from .checkpoint import inspect_checkpoint
from .config import CheckpointConfig, load_config
from .generation import generate
from .sakugabooru import build_arg_parser as build_sakugabooru_arg_parser
from .sakugabooru import config_from_args as sakugabooru_config_from_args
from .sakugabooru import prepare_sakugabooru_dataset
from .training import train


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="sdxl-animate")
    sub = parser.add_subparsers(dest="command", required=True)

    inspect_p = sub.add_parser(
        "inspect-checkpoint",
        help="Inspect SDXL checkpoint loading metadata.",
    )
    inspect_p.add_argument("--checkpoint", required=True)
    inspect_p.add_argument("--single-file", action="store_true", default=None)
    inspect_p.add_argument("--allow-remote", action="store_true")

    train_p = sub.add_parser("train", help="Train a temporal adapter.")
    train_p.add_argument("--config", required=True)

    gen_p = sub.add_parser("generate", help="Generate frames with a trained or zero-init adapter.")
    gen_p.add_argument("--config", required=True)
    gen_p.add_argument("--adapter", default=None)

    export_p = sub.add_parser("export-adapter", help="Export adapter-only checkpoint.")
    export_p.add_argument("--checkpoint", required=True)
    export_p.add_argument("--output", required=True)

    sub.add_parser(
        "prepare-sakugabooru",
        help="Download Sakugabooru videos, split scenes, and WD-tag middle frames.",
        parents=[build_sakugabooru_arg_parser()],
        add_help=False,
    )

    args = parser.parse_args(argv)
    if args.command == "inspect-checkpoint":
        cfg = CheckpointConfig(
            path=args.checkpoint,
            single_file=args.single_file,
            local_files_only=not args.allow_remote,
        )
        print(yaml.safe_dump(inspect_checkpoint(cfg), sort_keys=False))
    elif args.command == "train":
        train(load_config(args.config, kind="train"))
    elif args.command == "generate":
        generate(load_config(args.config, kind="generate"), adapter_checkpoint=args.adapter)
    elif args.command == "export-adapter":
        try:
            payload = torch.load(args.checkpoint, map_location="cpu")
        except pickle.UnpicklingError:
            payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        output_payload = {
            "adapter_state_dict": payload.get("adapter_state_dict", payload),
            "adapter_config": payload.get("adapter_config"),
            "format": "sdxl-animate-adapter-v1",
        }
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        torch.save(output_payload, args.output)
        print(f"wrote {args.output}")
    elif args.command == "prepare-sakugabooru":
        sakugabooru_config = sakugabooru_config_from_args(args)
        rows = prepare_sakugabooru_dataset(sakugabooru_config)
        if not args.dry_run:
            print(f"wrote {len(rows)} manifest rows to {sakugabooru_config.manifest}")


if __name__ == "__main__":
    main()
