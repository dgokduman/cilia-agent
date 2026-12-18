"""Check that this machine is ready for the campaign. Prints one OK / WARN / FAIL line per check.

    python scripts/check_env.py

Checks: Python and OS; torch with MPS (the main machine, Apple Silicon) or CUDA (GPU name, VRAM, whether this
torch build has kernels for the GPU); the pinned ultralytics/optuna versions; the Ollama server version, the
pinned model and its digest; that Ollama is bound to loopback ONLY (FAIL if its port answers on a
non-loopback address of this machine, or if OLLAMA_HOST - in this shell or, on macOS, in launchctl - names a
non-loopback host); the training data (yaml with train/val and no test key, image/label counts); the pilot
cost file; the fixed training args (warmup_bias_lr, overlap_mask, max_det); free disk space; nvidia-smi;
git state (the real campaign refuses a dirty tree).
Exit code 1 if any check FAILs. Nothing path-like about the data is printed.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata as md
import ipaddress
import os
import platform
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # works without `pip install -e .`

from cilia_agent.agent.llm_client import LLMError, OllamaClient  # noqa: E402
from cilia_agent.campaign import CAMPAIGNS_DIR, PILOT_COSTS, build_client, load_config, nvidia_smi_memory  # noqa: E402
from cilia_agent.core.env_info import git_state  # noqa: E402
from cilia_agent.core.space import SearchSpace  # noqa: E402
from cilia_agent.core.store import read_json  # noqa: E402
from cilia_agent.data.fingerprint import DataFingerprintError, data_fingerprint  # noqa: E402

PINNED = {"ultralytics": "8.4.239", "optuna": "5.1.0"}
MIN_FREE_GB = 20

failures = 0


def report(level: str, text: str) -> None:
    global failures
    failures += level == "FAIL"
    print(f"{level:<4} {text}")


def version(pkg: str) -> str | None:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def check_python() -> None:
    ok = sys.version_info >= (3, 11)
    report(
        "OK" if ok else "FAIL",
        f"python {platform.python_version()} on {platform.system()} {platform.release()}",
    )
    for pkg, pinned in PINNED.items():
        v = version(pkg)
        if v is None:
            report("FAIL", f"{pkg} is not installed (pinned {pinned})")
        else:
            report(
                "OK" if v == pinned else "WARN", f"{pkg} {v}" + ("" if v == pinned else f" (pinned {pinned})")
            )


def check_torch(device: str) -> None:
    try:
        import torch
    except ImportError:
        report("FAIL", "torch is not installed")
        return
    report("OK", f"torch {torch.__version__} (CUDA build {torch.version.cuda or 'none'})")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        major, minor = torch.cuda.get_device_capability(0)
        report(
            "OK",
            f"CUDA GPU 0: {props.name}, {props.total_memory / 2**30:.1f} GB, compute capability {major}.{minor}",
        )
        arch = f"sm_{major}{minor}"
        archs = torch.cuda.get_arch_list()
        if arch in archs:
            report("OK", f"this torch build has kernels for {arch}")
        else:  # e.g. an RTX 50xx (sm_120) needs a CUDA 12.8+ build of torch
            report(
                "FAIL",
                f"this torch build has no {arch} kernels ({' '.join(archs)}); install a newer CUDA build",
            )
        try:
            float((torch.ones(2, device="cuda") * 2).sum())
            report("OK", "a small CUDA computation works")
        except RuntimeError as e:
            report("FAIL", f"CUDA computation failed: {type(e).__name__}")
    mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    if mps:
        try:
            float((torch.ones(2, device="mps") * 2).sum())
            report("OK", "Apple MPS is available and a small computation works (main machine)")
        except RuntimeError as e:
            report("FAIL", f"MPS computation failed: {type(e).__name__}")
    elif not torch.cuda.is_available():
        report("WARN", "no CUDA or MPS device: training would run on the CPU")
    if device == "mps" and not mps:
        report("FAIL", "campaign.yaml device is 'mps' but MPS is not available (use --device for tests)")
    if device not in ("cpu", "mps") and not torch.cuda.is_available():
        report(
            "FAIL", f"campaign.yaml device is {device!r} but CUDA is not available (use --device for tests)"
        )


def non_loopback_addresses() -> set[str]:
    """This machine's own non-loopback IP addresses (to test that Ollama is NOT reachable on them)."""
    addrs: set[str] = set()
    with contextlib.suppress(OSError):
        for info in socket.getaddrinfo(socket.gethostname(), None):
            addrs.add(str(info[4][0]))
    with contextlib.suppress(OSError):  # primary interface; a UDP connect sends no packet
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))  # TEST-NET-1 documentation address
            addrs.add(s.getsockname()[0])
    out = set()
    for a in addrs:
        with contextlib.suppress(ValueError):
            ip = ipaddress.ip_address(a.split("%")[0])
            if not ip.is_loopback and not ip.is_unspecified:
                out.add(a)
    return out


def reachable(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def ollama_host_is_loopback(value: str) -> bool:
    """OLLAMA_HOST as Ollama parses it: an empty host (":11434") or 0.0.0.0 binds every interface."""
    host = urlparse(value if "://" in value else f"http://{value}").hostname or ""
    return host == "localhost" or _is_loopback_ip(host)


def launchctl_ollama_host() -> str | None:
    """macOS: OLLAMA_HOST set for GUI apps (the Ollama menu-bar app reads it), or None."""
    exe = shutil.which("launchctl") if sys.platform == "darwin" else None
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, "getenv", "OLLAMA_HOST"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def check_ollama_host() -> None:
    for where, value in (
        ("this shell", os.environ.get("OLLAMA_HOST")),
        ("launchctl", launchctl_ollama_host()),
    ):
        if not value:
            continue
        if ollama_host_is_loopback(value):
            report("OK", f"OLLAMA_HOST={value} ({where}) is a loopback address")
        else:
            report(
                "FAIL",
                f"OLLAMA_HOST={value} ({where}) makes Ollama listen beyond loopback; unset it and restart Ollama",
            )


def check_exposure(port: int, loopback_up: bool) -> None:
    """FAIL if Ollama's port answers on any non-loopback address of this machine."""
    addresses = non_loopback_addresses()
    exposed = [a for a in sorted(addresses) if reachable(a, port)]
    if exposed:
        report(
            "FAIL",
            f"port {port} is reachable on non-loopback address(es) {exposed}: restrict Ollama to 127.0.0.1",
        )
    elif not addresses:
        report("WARN", "found no network address of this machine to probe; check that Ollama binds 127.0.0.1")
    elif loopback_up:
        report("OK", f"port {port} answers on loopback only (probed {len(addresses)} network address(es))")
    else:
        report("WARN", f"port {port} answers on no probed address, not even loopback (is Ollama running?)")


def check_ollama(cfg) -> None:
    try:
        client: OllamaClient = build_client(cfg)
    except ValueError as e:  # non-loopback base_url
        report("FAIL", str(e))
        return
    port = urlparse(client.base_url).port or 11434
    check_ollama_host()
    check_exposure(port, reachable("127.0.0.1", port))  # also when the model check below fails
    try:
        info = client.verify_model()
    except LLMError as e:
        report("FAIL", f"Ollama: {e}")
        return
    report("OK", f"Ollama server {info['server_version']} on loopback port {port}")
    details = info.get("details") or {}
    report(
        "OK",
        f"model {info['model']} digest {info['digest'][:12]} ({details.get('parameter_size', '?')}, "
        f"{details.get('quantization_level', '?')}) matches the pinned prefix {cfg.llm.expected_digest_prefix}",
    )
    loaded = client.loaded_models()
    report("OK" if not loaded else "WARN", f"models loaded right now: {loaded or 'none'}")


def _is_loopback_ip(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


# class name a dataset id is expected to have (a mismatch means CILIA_DATA_YAML and dataset_id disagree)
EXPECTED_CLASS = {"cilia": "cilia", "bbbc038": "nucleus"}


def check_data(cfg) -> None:
    value = os.environ.get(cfg.data_yaml_env)
    if not value:
        report(
            "WARN", f"{cfg.data_yaml_env} is not set (needed for real training; see scripts/prepare_data.py)"
        )
        return
    path = Path(value)
    if not path.is_file():
        report("FAIL", f"{cfg.data_yaml_env} does not point to an existing file")
        return
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    missing = [k for k in ("path", "train", "val", "names") if k not in data]
    if missing:
        report("FAIL", f"training data yaml lacks {missing}")
    elif data.get("test"):
        report("FAIL", "training data yaml has a 'test' key: the test split must stay out of the search")
    else:
        report("OK", f"training data yaml has train/val, {len(data['names'])} class(es), no test key")
        try:
            fp = data_fingerprint(path, ("train", "val"))
        except DataFingerprintError as e:
            report("FAIL", f"training data: {e}")
        else:
            counts = ", ".join(
                f"{k} {v['images']} images / {v['labels']} labels" for k, v in fp["splits"].items()
            )
            report("OK", f"training data content {fp['sha256'][:12]}: {counts}")
        names = data["names"].values() if isinstance(data["names"], dict) else data["names"]
        expected = next((c for k, c in EXPECTED_CLASS.items() if cfg.dataset_id.startswith(k)), None)
        if expected is not None and expected not in [str(n) for n in names]:
            report(
                "WARN",
                f"campaign.yaml dataset_id {cfg.dataset_id!r} but the data yaml has no class {expected!r}: "
                "does CILIA_DATA_YAML point at the right dataset (and llm.task_description describe it)?",
            )
    if os.environ.get("CILIA_TEST_YAML"):
        report(
            "WARN", "CILIA_TEST_YAML is set; it is only needed for scripts/evaluate_test.py after the freeze"
        )


def check_files(cfg) -> None:
    space = SearchSpace.from_yaml(ROOT / "configs" / "search_space.yaml")
    report(
        "OK",
        f"campaign {cfg.campaign_id} on dataset {cfg.dataset_id}, device {cfg.device}: {len(cfg.methods)} "
        f"methods x {cfg.repeats} repeats, {cfg.budget_gpu_seconds:.0f} GPU s per search, space "
        f"{space.size} configs ({space.version()})",
    )
    if PILOT_COSTS.exists():
        pilot = read_json(PILOT_COSTS)
        sug = pilot.get("suggested_min_trial_seconds")
        same = sug is None or abs(sug - cfg.min_trial_seconds) < 1
        report(
            "OK" if same else "WARN",
            f"pilot costs present (device {pilot.get('device')}); suggested min_trial "
            f"{sug}, campaign.yaml has {cfg.min_trial_seconds:g}",
        )
        if pilot.get("dataset_id") != cfg.dataset_id or pilot.get("device") != cfg.device:
            report(
                "WARN",
                f"pilot costs were measured for dataset {pilot.get('dataset_id')!r} on {pilot.get('device')!r}, "
                f"the campaign uses {cfg.dataset_id!r} on {cfg.device!r}: rerun scripts/pilot_costs.py --force",
            )
    else:
        report("WARN", "results/pilot_costs.json missing: run scripts/pilot_costs.py before the campaign")
    fixed = yaml.safe_load((ROOT / "configs" / "fixed_train_args.yaml").read_text(encoding="utf-8")) or {}
    if fixed.get("optimizer", "auto") != "auto" and fixed.get("warmup_bias_lr", 0.1) != 0:
        report(
            "FAIL",
            "fixed_train_args.yaml: an explicit optimizer needs warmup_bias_lr: 0.0 (the default 0.1 destroys "
            "the pretrained mask head)",
        )
    if fixed.get("overlap_mask", True) is not False:
        report(
            "WARN" if cfg.device == "mps" else "OK",
            "fixed_train_args.yaml: overlap_mask is not false"
            + (" (on MPS in-training validation is ~30x slower)" if cfg.device == "mps" else ""),
        )
    max_det = fixed.get("max_det", 300)
    if cfg.dataset_id.startswith("bbbc038") and (not isinstance(max_det, int) or max_det < 400):
        report("FAIL", f"fixed_train_args.yaml: max_det {max_det} caps recall on BBBC038 (up to 375 nuclei)")
    else:
        report(
            "OK", f"fixed args: batch {fixed.get('batch')}, max_det {max_det}, workers {fixed.get('workers')}"
        )
    CAMPAIGNS_DIR.mkdir(exist_ok=True)
    free = shutil.disk_usage(CAMPAIGNS_DIR).free / 2**30
    report(
        "OK" if free >= MIN_FREE_GB else "WARN", f"{free:.0f} GB free for campaigns/ (want >= {MIN_FREE_GB})"
    )
    mem = nvidia_smi_memory()
    if mem is not None:
        for g in mem:
            report("OK", f"nvidia-smi GPU {g['index']}: {g['used_mib']} / {g['total_mib']} MiB in use")
    git = git_state(ROOT)
    refuse = f"; run_campaign refuses to start {cfg.campaign_id} runs on a dirty tree"
    if git["git_sha"] is None:
        report("WARN", "no git commit yet: manifests would record git_sha null" + refuse)
    else:
        report(
            "OK" if not git["git_dirty"] else "WARN",
            f"git {git['git_sha'][:10]}"
            + (" (uncommitted changes" + refuse + ")" if git["git_dirty"] else ""),
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-ollama", action="store_true", help="skip the Ollama checks")
    ap.add_argument("--device", help="device to check instead of campaign.yaml's (e.g. mps on a Mac)")
    args = ap.parse_args(argv)
    cfg = load_config()
    check_python()
    check_torch(args.device or cfg.device)
    if not args.skip_ollama:
        check_ollama(cfg)
    check_data(cfg)
    check_files(cfg)
    print("FAILED" if failures else "ready (read any WARN lines above)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
