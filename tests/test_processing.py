from __future__ import annotations

import hashlib
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rfbench.bsonlite import parse_document
from rfbench.common import ensure_portable_relative, instance_zscore_iq, select_smoke_groups
from rfbench.h5io import PortableH5Writer
from rfbench.validate import validate_h5


def manifest_row(sample_id: str, group: str, role: str, partition: str) -> dict[str, str]:
    return {
        "dataset": "synthetic",
        "sample_id": sample_id,
        "group_id": group,
        "device_id": "d1" if role == "known" else "u1",
        "device_role": role,
        "domain_id": "source" if partition == "train" else "target",
        "partition": partition,
        "source_path": "../data/source.bin",
        "source_locator": sample_id,
        "start": "",
        "length": "64",
        "sample_sha256": hashlib.sha256(sample_id.encode("utf-8")).hexdigest(),
        "split_version": "test-v1",
    }


class CommonTests(unittest.TestCase):
    def test_relative_path_policy(self) -> None:
        self.assertEqual(ensure_portable_relative("../data/file.h5", field="x"), Path("../data/file.h5"))
        with self.assertRaises(ValueError):
            ensure_portable_relative("".join(("Z", ":", "/data/file.h5")), field="x")

    def test_zscore(self) -> None:
        rng = np.random.default_rng(7)
        x = instance_zscore_iq(rng.normal(size=(2, 128)).astype(np.float32))
        np.testing.assert_allclose(x.mean(axis=1), 0.0, atol=1.0e-6)
        np.testing.assert_allclose(x.std(axis=1), 1.0, atol=1.0e-5)

    def test_smoke_keeps_whole_group(self) -> None:
        rows = [
            manifest_row("a0", "g1", "known", "train"),
            manifest_row("a1", "g1", "known", "train"),
            manifest_row("b0", "g2", "known", "train"),
        ]
        selected = select_smoke_groups(rows, 1)
        self.assertEqual([row["sample_id"] for row in selected], ["a0", "a1"])


class BsonTests(unittest.TestCase):
    def test_minimal_robyns_document(self) -> None:
        chirp = np.asarray([1 + 2j, 3 + 4j], dtype="<c8").tobytes()
        body = bytearray()
        body += b"\x07_id\x00" + bytes.fromhex("00112233445566778899aabb")
        body += b"\x05chirp\x00" + struct.pack("<i", len(chirp)) + b"\x00" + chirp
        for key, value in (("field", "preamble"), ("tag", "lora7")):
            encoded = value.encode("utf-8") + b"\x00"
            body += b"\x02" + key.encode("utf-8") + b"\x00" + struct.pack("<i", len(encoded)) + encoded
        body += b"\x10fn\x00" + struct.pack("<i", 4)
        document = struct.pack("<i", 4 + len(body) + 1) + body + b"\x00"
        parsed = parse_document(document)
        self.assertEqual(parsed["_id"], "00112233445566778899aabb")
        self.assertEqual(parsed["field"], "preamble")
        self.assertEqual(parsed["tag"], "lora7")
        self.assertEqual(parsed["fn"], 4)
        self.assertEqual(parsed["chirp"], chirp)


class H5Tests(unittest.TestCase):
    def test_writer_and_validator(self) -> None:
        rows = [
            manifest_row("known-0", "known-group", "known", "train"),
            manifest_row("unknown-0", "unknown-group", "unknown_device", "unknown_query_device"),
        ]
        rng = np.random.default_rng(11)
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "synthetic.h5"
            with PortableH5Writer(
                output,
                rows,
                64,
                dataset_name="synthetic",
                schema_version="rfbench-h5-v1",
                manifest_sha256="0" * 64,
                preprocessing_sha256="1" * 64,
                compression="lzf",
                compression_level=4,
                chunk_samples=2,
                write_batch_size=2,
                selection_mode="unit-test",
                force=False,
            ) as writer:
                for row in rows:
                    writer.append(row, instance_zscore_iq(rng.normal(size=(2, 64))))
            result = validate_h5(output)
            self.assertEqual(result["status"], "PASS", result["failures"])
            self.assertEqual(result["known_samples"], 1)
            self.assertEqual(result["unknown_samples"], 1)


if __name__ == "__main__":
    unittest.main()
