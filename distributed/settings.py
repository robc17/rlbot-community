"""
Remembers the volunteer's username between runs.

In Docker the folder is /data, kept in a volume (`-v csbot:/data`), because a
container can't see the computer's own folders. Outside Docker it's
%APPDATA%\\csbot on Windows and ~/.csbot elsewhere.
"""
import json
import os
import re
import uuid

from points import ANONYMOUS

NAME_RULE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.\-]{0,23}$")
NAME_HELP = "1-24 characters: letters, numbers, spaces, and _ . - (starting with a letter or number)"


def folder() -> str:
    if os.environ.get("CSBOT_HOME"):
        return os.environ["CSBOT_HOME"]
    if os.name == "nt" and os.environ.get("APPDATA"):
        return os.path.join(os.environ["APPDATA"], "csbot")
    return os.path.expanduser("~/.csbot")


def _path() -> str:
    return os.path.join(folder(), "settings.json")


def load() -> dict:
    try:
        with open(_path()) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save(data: dict) -> bool:
    try:
        os.makedirs(folder(), exist_ok=True)
        with open(_path() + ".tmp", "w") as f:
            json.dump(data, f, indent=2)
        os.replace(_path() + ".tmp", _path())
        return True
    except OSError:
        return False


def will_persist() -> bool:
    """False in a container started without the volume."""
    return not os.path.exists("/.dockerenv") or os.path.ismount(folder())


def valid_name(name: str) -> bool:
    return bool(NAME_RULE.match(name)) and name == name.strip()


class NoUser(Exception):
    pass


def resolve_user(user: str | None, anonymous: bool) -> tuple[str, str]:
    """(username, where it came from). A given username is saved for next
    time; going anonymous leaves the saved one alone."""
    if anonymous:
        return ANONYMOUS, "anonymous"
    data = load()
    if user:
        if not valid_name(user):
            raise NoUser(f"'{user}' can't be used as a username. Allowed: {NAME_HELP}.")
        if user.lower() == ANONYMOUS:
            return ANONYMOUS, "anonymous"
        if data.get("user") != user:
            data["user"] = user
            save(data)
        return user, "given"
    saved = data.get("user")
    if isinstance(saved, str) and valid_name(saved):
        return saved, "saved"
    raise NoUser("No username yet.")


def machine_id() -> str:
    data = load()
    if not isinstance(data.get("machine"), str):
        data["machine"] = uuid.uuid4().hex
        save(data)
    return data["machine"]
