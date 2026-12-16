"""What contributors and the coordinator send each other: plain dicts of
tensors and simple values. weights_only=True because results arrive from the
open internet, and ordinary unpickling would let a sender run code here."""
import io

import torch

MAX_BYTES = 8_000_000


def dump(obj: dict) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def load(data: bytes) -> dict:
    obj = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    if not isinstance(obj, dict):
        raise ValueError("expected a dict")
    return obj
