"""
Lets a running worker move to a newer version without the volunteer doing
anything.

The training server can only say "version N is out". The code itself always
comes over HTTPS from the project's public GitHub repo -- the same place the
Docker image is built from -- so neither the server nor the relay in between
can supply code to run. `--no-auto-update` turns all of this off.
"""
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile

import requests

SOURCE_URL = os.environ.get(
    "RLBOT_UPDATE_URL", "https://codeload.github.com/robc17/rlbot-community/tar.gz/refs/heads/main"
)
UPDATE_ROOT = "/tmp/rlbot-update"
CURRENT_FILE = os.path.join(UPDATE_ROOT, "current")  # read by launcher.py
UPDATE_EXIT_CODE = 75  # tells launcher.py to start the version in CURRENT_FILE
MAX_DOWNLOAD_BYTES = 50_000_000
SELF_TEST_TIMEOUT_SECONDS = 300
WANTED = re.compile(r"^(distributed/[\w]+\.py|distributed/logo|rlbot_training/[\w]+\.py)$")


class NeedsRestart(Exception):
    """The new version needs a new Docker image."""


def read_versions(text: str) -> tuple[int, int]:
    worker = re.search(r"^WORKER_VERSION = (\d+)$", text, re.M)
    deps = re.search(r"^DEPS_VERSION = (\d+)$", text, re.M)
    if not worker or not deps:
        raise ValueError("no version information in the downloaded code")
    return int(worker[1]), int(deps[1])


def download() -> dict[str, bytes]:
    """The worker's source files from GitHub, as {relative path: content}."""
    with requests.get(SOURCE_URL, timeout=60, stream=True) as resp:
        resp.raise_for_status()
        data = bytearray()
        for chunk in resp.iter_content(1 << 16):
            data += chunk
            if len(data) > MAX_DOWNLOAD_BYTES:
                raise ValueError("download is unexpectedly large")
    files = {}
    with tarfile.open(fileobj=io.BytesIO(bytes(data)), mode="r:gz") as tar:
        for member in tar:
            path = member.name.partition("/")[2]  # drop the "<repo>-<branch>/" prefix
            if member.isfile() and WANTED.match(path):
                files[path] = tar.extractfile(member).read()
    return files


def prepare(current_version: int, current_deps: int) -> int | None:
    """Downloads and tests the newest version. Returns its number once it's
    ready for launcher.py, or None if GitHub has nothing newer. Raises if
    anything is wrong, in which case the running version just carries on."""
    files = download()
    version, deps = read_versions(files["distributed/worker_version.py"].decode())
    if version <= current_version:
        return None
    if deps != current_deps:
        raise NeedsRestart()
    target = os.path.join(UPDATE_ROOT, f"v{version}")
    shutil.rmtree(target, ignore_errors=True)
    for path, content in files.items():
        full = os.path.join(target, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as f:
            f.write(content)
    test = subprocess.run(
        [sys.executable, os.path.join(target, "distributed", "worker.py"), "--self-test"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=SELF_TEST_TIMEOUT_SECONDS,
    )
    if test.returncode != 0:
        raise RuntimeError(f"version {version} failed its self-test: {test.stderr[-300:]}")
    with open(CURRENT_FILE + ".tmp", "w") as f:
        f.write(target)
    os.replace(CURRENT_FILE + ".tmp", CURRENT_FILE)
    return version
