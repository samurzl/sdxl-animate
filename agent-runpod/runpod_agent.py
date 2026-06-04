#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any


AGENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = AGENT_DIR.parent
DEFAULT_ENV_FILE = AGENT_DIR / "runpod.env"


DEFAULTS = {
    "RUNPODCTL": "runpodctl",
    "RUNPOD_POD_NAME": "sdxl-animate-agent",
    "RUNPOD_CLOUD_TYPE": "SECURE",
    "RUNPOD_COMPUTE_TYPE": "GPU",
    "RUNPOD_GPU_ID": "NVIDIA RTX 4090",
    "RUNPOD_GPU_COUNT": "1",
    "RUNPOD_IMAGE": "runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel-ubuntu22.04",
    "RUNPOD_CONTAINER_DISK_GB": "40",
    "RUNPOD_VOLUME_GB": "100",
    "RUNPOD_VOLUME_MOUNT_PATH": "/workspace",
    "RUNPOD_PORTS": "22/tcp",
    "RUNPOD_REMOTE_ROOT": "/workspace/sdxl-animate",
    "RUNPOD_MODEL_ROOT": "/workspace/models",
    "SDXL_MODEL_ID": "stabilityai/stable-diffusion-xl-base-1.0",
    "SDXL_MODEL_DIR": "/workspace/models/sdxl-base-1.0",
    "RUNPOD_OUTPUT_DIR": "runs/runpod-sdxl-temporal-adapter",
    "RUNPOD_MANIFEST": "examples/manifest.jsonl",
}


SSH_OPTIONS_WITH_VALUES = {
    "-b",
    "-B",
    "-c",
    "-D",
    "-E",
    "-e",
    "-F",
    "-I",
    "-i",
    "-J",
    "-L",
    "-l",
    "-m",
    "-O",
    "-o",
    "-p",
    "-Q",
    "-R",
    "-S",
    "-W",
    "-w",
}


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or key in os.environ:
            continue
        try:
            parsed = shlex.split(value, comments=False, posix=True)
            os.environ[key] = " ".join(parsed) if parsed else ""
        except ValueError:
            os.environ[key] = value.strip("\"'")


def cfg(name: str) -> str:
    return os.environ.get(name, DEFAULTS.get(name, ""))


def truthy(name: str) -> bool:
    return cfg(name).lower() in {"1", "true", "yes", "on"}


def display_command(args: list[str]) -> str:
    command = shlex.join(args)
    token = os.environ.get("HF_TOKEN")
    if token:
        command = command.replace(token, "***")
    return command


def run(args: list[str], *, env: dict[str, str] | None = None) -> None:
    print("+ " + display_command(args), file=sys.stderr)
    subprocess.run(args, check=True, env=env)


def capture(args: list[str]) -> str:
    return subprocess.check_output(args, text=True)


def command_from_info(value: Any) -> str | None:
    if isinstance(value, dict):
        for key in (
            "sshCommand",
            "ssh_command",
            "sshConnectCommand",
            "ssh_connect_command",
            "command",
            "cmd",
            "ssh",
        ):
            item = value.get(key)
            if isinstance(item, str) and item.strip().startswith("ssh "):
                return item.strip()
        for item in value.values():
            found = command_from_info(item)
            if found:
                return found
    elif isinstance(value, list):
        for item in value:
            found = command_from_info(item)
            if found:
                return found
    elif isinstance(value, str) and value.strip().startswith("ssh "):
        return value.strip()
    return None


def ssh_command(pod_id: str) -> str:
    if cfg("RUNPOD_SSH_COMMAND"):
        return cfg("RUNPOD_SSH_COMMAND")

    raw = capture([cfg("RUNPODCTL"), "ssh", "info", pod_id, "--output", "json"])
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = None

    command = command_from_info(parsed) if parsed is not None else None
    if not command:
        for line in raw.splitlines():
            stripped = line.strip()
            if stripped.startswith("ssh "):
                command = stripped
                break
    if not command:
        raise SystemExit(
            "Could not find an ssh command in `runpodctl ssh info` output. "
            "Set RUNPOD_SSH_COMMAND in agent-runpod/runpod.env and retry."
        )
    return command


def ssh_argv(pod_id: str) -> list[str]:
    command = ssh_command(pod_id)
    argv = shlex.split(command)
    if not argv or Path(argv[0]).name != "ssh":
        raise SystemExit(f"Expected ssh command, got: {command}")
    return argv


def split_ssh_for_rsync(argv: list[str]) -> tuple[list[str], str]:
    remote_shell = [argv[0]]
    destination = None
    index = 1
    while index < len(argv):
        token = argv[index]
        if token in SSH_OPTIONS_WITH_VALUES and index + 1 < len(argv):
            remote_shell.extend([token, argv[index + 1]])
            index += 2
            continue
        if token.startswith("-"):
            remote_shell.append(token)
            index += 1
            continue
        if destination is None:
            destination = token
        index += 1

    if not destination:
        raise SystemExit("Could not find the SSH destination in the RunPod ssh command.")
    return remote_shell, destination


def remote_env_assignments() -> str:
    names = [
        "HF_TOKEN",
        "HF_REVISION",
        "HF_ALLOW_PATTERNS",
        "HF_IGNORE_PATTERNS",
        "RUNPOD_MODEL_ROOT",
        "SDXL_MODEL_ID",
        "SDXL_MODEL_DIR",
        "RUNPOD_OUTPUT_DIR",
        "RUNPOD_MANIFEST",
        "RUNPOD_CHECKPOINT_SINGLE_FILE",
    ]
    assignments = []
    for name in names:
        if os.environ.get(name):
            assignments.append(f"{name}={shlex.quote(os.environ[name])}")
    return " ".join(assignments)


def remote_exec(pod_id: str, command: str) -> None:
    run(ssh_argv(pod_id) + [command])


def create_pod(_: argparse.Namespace) -> None:
    args = [
        cfg("RUNPODCTL"),
        "pod",
        "create",
        "--name",
        cfg("RUNPOD_POD_NAME"),
        "--cloud-type",
        cfg("RUNPOD_CLOUD_TYPE"),
        "--compute-type",
        cfg("RUNPOD_COMPUTE_TYPE"),
        "--container-disk-in-gb",
        cfg("RUNPOD_CONTAINER_DISK_GB"),
        "--volume-mount-path",
        cfg("RUNPOD_VOLUME_MOUNT_PATH"),
        "--ssh",
    ]
    if cfg("RUNPOD_TEMPLATE_ID"):
        args.extend(["--template-id", cfg("RUNPOD_TEMPLATE_ID")])
    else:
        args.extend(["--image", cfg("RUNPOD_IMAGE")])
    if cfg("RUNPOD_COMPUTE_TYPE").upper() == "GPU":
        args.extend(["--gpu-id", cfg("RUNPOD_GPU_ID"), "--gpu-count", cfg("RUNPOD_GPU_COUNT")])
    if cfg("RUNPOD_VOLUME_GB") and cfg("RUNPOD_VOLUME_GB") != "0":
        args.extend(["--volume-in-gb", cfg("RUNPOD_VOLUME_GB")])
    if cfg("RUNPOD_PORTS"):
        args.extend(["--ports", cfg("RUNPOD_PORTS")])
    if cfg("RUNPOD_DATA_CENTER_IDS"):
        args.extend(["--data-center-ids", cfg("RUNPOD_DATA_CENTER_IDS")])
    if cfg("RUNPOD_ENV_JSON"):
        args.extend(["--env", cfg("RUNPOD_ENV_JSON")])
    if truthy("RUNPOD_GLOBAL_NETWORKING"):
        args.append("--global-networking")
    if truthy("RUNPOD_PUBLIC_IP"):
        args.append("--public-ip")
    run(args)


def list_pods(args: argparse.Namespace) -> None:
    command = [cfg("RUNPODCTL"), "pod", "list"]
    if args.all:
        command.append("--all")
    run(command)


def ssh_info(args: argparse.Namespace) -> None:
    run([cfg("RUNPODCTL"), "ssh", "info", args.pod_id, "--output", "json"])


def ssh_shell(args: argparse.Namespace) -> None:
    command = ssh_argv(args.pod_id)
    if args.command:
        command.append(" ".join(args.command))
    run(command)


def exec_remote(args: argparse.Namespace) -> None:
    remote_exec(args.pod_id, " ".join(args.command))


def sync_repo(args: argparse.Namespace) -> None:
    remote_root = args.remote_root or cfg("RUNPOD_REMOTE_ROOT")
    remote_exec(args.pod_id, f"mkdir -p {shlex.quote(remote_root)}")
    shell, destination = split_ssh_for_rsync(ssh_argv(args.pod_id))
    rsync_args = [
        "rsync",
        "-az",
        "--delete",
        "--exclude-from",
        str(AGENT_DIR / "rsync-exclude.txt"),
        "-e",
        shlex.join(shell),
        f"{REPO_ROOT}/",
        f"{destination}:{remote_root}/",
    ]
    run(rsync_args)


def remote_script(args: argparse.Namespace, script: str, extra: str = "") -> None:
    remote_root = cfg("RUNPOD_REMOTE_ROOT")
    env = remote_env_assignments()
    command = f"cd {shlex.quote(remote_root)} && "
    if env:
        command += env + " "
    command += f"bash {shlex.quote(script)}"
    if extra:
        command += " " + extra
    remote_exec(args.pod_id, command)


def bootstrap(args: argparse.Namespace) -> None:
    remote_script(args, "agent-runpod/remote/bootstrap.sh")


def download_models(args: argparse.Namespace) -> None:
    remote_script(args, "agent-runpod/remote/download_models.sh")


def smoke_test(args: argparse.Namespace) -> None:
    remote_script(args, "agent-runpod/remote/smoke_test.sh")


def train(args: argparse.Namespace) -> None:
    config = args.config or "agent-runpod/.generated/runpod_train.yaml"
    remote_script(args, "agent-runpod/remote/train.sh", shlex.quote(config))


def write_config(args: argparse.Namespace) -> None:
    remote_root = cfg("RUNPOD_REMOTE_ROOT")
    env = remote_env_assignments()
    command = f"cd {shlex.quote(remote_root)} && "
    if env:
        command += env + " "
    command += "python agent-runpod/remote/write_runpod_config.py"
    remote_exec(args.pod_id, command)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RunPod helper for sdxl-animate agents.")
    parser.add_argument(
        "--env-file",
        default=os.environ.get("RUNPOD_AGENT_ENV", str(DEFAULT_ENV_FILE)),
        help="Path to a KEY=VALUE env file. Defaults to agent-runpod/runpod.env.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    create = sub.add_parser("create", help="Create a RunPod pod using runpodctl.")
    create.set_defaults(func=create_pod)

    list_parser = sub.add_parser("list", help="List RunPod pods.")
    list_parser.add_argument("--all", action="store_true", help="Include exited pods.")
    list_parser.set_defaults(func=list_pods)

    info = sub.add_parser("ssh-info", help="Show RunPod SSH info for a pod.")
    info.add_argument("pod_id")
    info.set_defaults(func=ssh_info)

    ssh_parser = sub.add_parser("ssh", help="Open SSH or run a remote command.")
    ssh_parser.add_argument("pod_id")
    ssh_parser.add_argument("command", nargs=argparse.REMAINDER)
    ssh_parser.set_defaults(func=ssh_shell)

    exec_parser = sub.add_parser("exec", help="Run a remote command over SSH.")
    exec_parser.add_argument("pod_id")
    exec_parser.add_argument("command", nargs=argparse.REMAINDER)
    exec_parser.set_defaults(func=exec_remote)

    sync = sub.add_parser("sync", help="Rsync this repo to the pod.")
    sync.add_argument("pod_id")
    sync.add_argument("--remote-root", default=None)
    sync.set_defaults(func=sync_repo)

    for name, func, help_text in (
        ("bootstrap", bootstrap, "Install Python dependencies on the pod."),
        ("download-models", download_models, "Download SDXL weights on the pod."),
        ("smoke-test", smoke_test, "Run a lightweight remote validation."),
        ("write-config", write_config, "Write the generated RunPod training config."),
    ):
        item = sub.add_parser(name, help=help_text)
        item.add_argument("pod_id")
        item.set_defaults(func=func)

    train_parser = sub.add_parser("train", help="Start training on the pod.")
    train_parser.add_argument("pod_id")
    train_parser.add_argument("config", nargs="?")
    train_parser.set_defaults(func=train)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    load_env_file(Path(args.env_file).expanduser())
    args.func(args)


if __name__ == "__main__":
    main()
