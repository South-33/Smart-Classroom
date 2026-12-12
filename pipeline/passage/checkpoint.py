"""Keep all experts bound to the exact bytes of their containing checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
from typing import Any, Mapping

import torch


@dataclass(frozen=True, slots=True)
class PassageCheckpoint:
    path: Path
    sha256: str
    payload: Mapping[str, Any]

    @classmethod
    def read(cls, source: str | Path | PassageCheckpoint) -> PassageCheckpoint:
        if isinstance(source, cls):
            return source
        path = Path(source).expanduser().resolve()
        data = path.read_bytes()
        payload = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
        if not isinstance(payload, Mapping):
            raise ValueError(f"Passage checkpoint must be a mapping: {path}")
        return cls(path, hashlib.sha256(data).hexdigest(), payload)

    def component(self, name: str) -> PassageCheckpoint:
        # Each expert has its own kernel cache. The parent digest identifies
        # exactly one version of each expert, even across isolated replays.
        payload = self.payload.get(name)
        if not isinstance(payload, Mapping):
            raise ValueError(f"Invalid {name} in Passage checkpoint: {self.path}")
        return PassageCheckpoint(self.path, self.sha256, payload)

