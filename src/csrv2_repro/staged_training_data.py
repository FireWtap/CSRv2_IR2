"""Stage immutable embedding shards locally without changing dataset identities."""

import os
import shutil
import time
from pathlib import Path

from .training_data import RetrievalTrainingDataset


class StagedRetrievalTrainingDataset(RetrievalTrainingDataset):
    def __init__(self, path, stage_root, partition="train"):
        self.stage_root = Path(stage_root).resolve()
        self.stage_root.mkdir(parents=True, exist_ok=True)
        self.staging = []
        super().__init__(path, partition)

    def _open_shard(self, spec):
        original = spec["path"]
        identity = (spec["sha256"], tuple(spec["shape"]), spec["dtype"])
        if original in self._fingerprints:
            if self._fingerprints[original] != identity:
                raise ValueError(f"Conflicting embedding descriptors: {original}")
            return
        destination = self.stage_root / f"{spec['sha256']}.npy"
        if destination.resolve().parent != self.stage_root:
            raise ValueError("staged shard escapes staging directory")
        start = time.monotonic()
        reused = destination.exists()
        if not reused:
            temporary = destination.with_suffix(f".tmp-{os.getpid()}")
            try:
                shutil.copyfile(original, temporary)
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
        # The original loader verifies checksum, dtype and dimensions on the LOCAL
        # file, then mmaps it. All indexing/membership logic remains inherited.
        local_spec = {**spec, "path": str(destination)}
        super()._open_shard(local_spec)
        self._arrays[original] = self._arrays.pop(str(destination))
        self._fingerprints[original] = self._fingerprints.pop(str(destination))
        self.staging.append({
            "source": original, "local": str(destination), "sha256": spec["sha256"],
            "bytes": destination.stat().st_size, "reused": reused,
            "seconds": time.monotonic() - start,
        })
        print(f"Staged verified shard: {destination.name} ({destination.stat().st_size} bytes)",
              flush=True)
