"""Execute real notebooks with live stdout/stderr (including tqdm), no cell timeout."""

import argparse
import fcntl
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
os.environ["PYTHONUNBUFFERED"] = "1"
for name in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
]:
    os.environ[name] = "1"
import nbformat
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient


class LocalPython(KernelSpecManager):
    def get_kernel_spec(self, kernel_name):
        spec = super().get_kernel_spec(kernel_name)
        spec.argv = [
            sys.executable,
            "-m",
            "ipykernel_launcher",
            "-f",
            "{connection_file}",
        ]
        return spec


class LiveNotebook(NotebookClient):
    def process_message(self, msg, cell, cell_index):
        if msg["msg_type"] == "stream":
            buf = msg["content"]["text"]
            sys.stdout.write(buf)
            sys.stdout.flush()
        if msg["msg_type"] == "error":
            print(
                "ERROR", msg["content"]["ename"], msg["content"]["evalue"], flush=True
            )
        return super().process_message(msg, cell, cell_index)


from study import LOCK, OUT, boot


def run(path):
    from jupyter_client import AsyncKernelManager

    out = OUT / "executed" / path.name
    out.parent.mkdir(parents=True, exist_ok=True)
    print("\n▶", path.name, flush=True)
    nb = nbformat.read(path, as_version=4)
    km = AsyncKernelManager(kernel_name="python3", kernel_spec_manager=LocalPython())
    client = LiveNotebook(
        nb,
        km=km,
        kernel_name="python3",
        timeout=None,
        allow_errors=False,
        record_timing=True,
    )
    try:
        client.execute(cwd=str(HERE), cleanup_kc=True)
    finally:
        tmp = out.with_suffix(".tmp")
        nbformat.write(nb, tmp)
        tmp.replace(out)
    print("\n✓", out, flush=True)


def main():
    os.environ["MDS_JOURNAL_RUNNER"] = "1"
    notebooks = {p.name[:2]: p for p in sorted(HERE.glob("[0-9][0-9]_*.ipynb"))}
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", nargs="?", choices=["all", *notebooks], default="all")
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True, parents=True)
    lock = open(OUT / "run.lock", "a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("Journal already running")
    boot(1)
    stages = [s for s in notebooks if int(s) < 90] if stage == "all" else [stage]
    for s in stages:
        nb = notebooks[s]
        if (
            stage == "all"
            and (LOCK / (s + ".ok")).exists()
            and (OUT / "executed" / nb.name).exists()
        ):
            print("✓ checkpoint", s)
            continue
        run(nb)
    if stages[-1] in ("06", "90"):
        from package_results import package

        package()


if __name__ == "__main__":
    main()
