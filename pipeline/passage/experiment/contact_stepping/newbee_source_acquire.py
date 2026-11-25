"""Acquire only the first NEWBEE Course C motion, pressure and label CSVs."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import requests


URL = "https://api.figshare.com/v2/file/download/35246209"
SIZE = 35_823_913_732
PREFIX = "multi_modal_gait_database/data_set/courseC/id02/"
MEMBERS = {"xsens.csv": (131_878_410, 56_552_309),
           "insoles.csv": (23_755_126, 10_538_843),
           "labels.csv": (2_158_705, 178_273)}


class RangeZip(io.RawIOBase):
    """Seekable, bounded HTTP byte ranges; never fall back to a full GET."""

    def __init__(self, session):
        self.session, self.pos, self.transferred = session, 0, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        pos = {0: 0, 1: self.pos, 2: SIZE}[whence] + offset
        if not 0 <= pos <= SIZE:
            raise ValueError("seek outside archive")
        self.pos = pos
        return pos

    def read(self, n=-1):
        n = min(SIZE - self.pos, n if n >= 0 else SIZE)
        if not n:
            return b""
        if n > 60_000_000 or self.transferred + n > 68_000_000:
            raise ValueError("source acquisition byte budget exceeded")
        end = self.pos + n - 1
        with self.session.get(URL, headers={"Range": f"bytes={self.pos}-{end}"},
                              stream=True, timeout=(20, 60)) as response:
            expected = f"bytes {self.pos}-{end}/{SIZE}"
            if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError("server did not honor exact byte range")
            data = response.raw.read(n + 1)
        if len(data) != n:
            raise ValueError("range length mismatch")
        self.pos += n
        self.transferred += n
        return data


def acquire(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in (*MEMBERS, "metadata.json")):
        raise ValueError("refuse to overwrite existing source files")
    with requests.Session() as session:
        remote = RangeZip(session)
        with zipfile.ZipFile(remote) as archive:
            files = {}
            for name, sizes in MEMBERS.items():
                member = archive.getinfo(PREFIX + name)
                if (member.file_size, member.compress_size) != sizes:
                    raise ValueError("archive member extent changed")
                data = archive.read(member)  # zipfile validates member CRC
                (output / name).write_bytes(data)
                files[name] = dict(member=member.filename, bytes=len(data),
                                   compressed_bytes=member.compress_size,
                                   crc32=f"{member.CRC:08x}", sha256=hashlib.sha256(data).hexdigest())
                print(name, files[name]["sha256"], flush=True)
            metadata = dict(dataset_doi="10.6084/m9.figshare.19834324.v1", license="CC0",
                            archive_url=URL, archive_bytes=SIZE, archive_entries=len(archive.infolist()),
                            transferred_bytes=remote.transferred, files=files,
                            limits="ZIP member CRC and local SHA-256 verified; full archive MD5 not checked.")
    (output / "metadata.json").write_bytes((json.dumps(metadata, indent=2) + "\n").encode())
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    acquire(parser.parse_args().output)
