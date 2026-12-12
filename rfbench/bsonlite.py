from __future__ import annotations

import struct
from typing import Any


def _cstring(buffer: bytes, offset: int) -> tuple[str, int]:
    end = buffer.index(0, offset)
    return buffer[offset:end].decode("utf-8"), end + 1


def parse_document(document: bytes) -> dict[str, Any]:
    """Parse only the BSON types and fields needed by Robyns LoRa-22."""
    result: dict[str, Any] = {}
    offset = 4
    end = len(document) - 1
    while offset < end:
        element_type = document[offset]
        offset += 1
        key, offset = _cstring(document, offset)
        if element_type == 0x01:
            value = struct.unpack_from("<d", document, offset)[0]
            offset += 8
        elif element_type == 0x02:
            length = struct.unpack_from("<i", document, offset)[0]
            offset += 4
            value = document[offset : offset + length - 1].decode("utf-8")
            offset += length
        elif element_type in (0x03, 0x04):
            length = struct.unpack_from("<i", document, offset)[0]
            value = None
            offset += length
        elif element_type == 0x05:
            length = struct.unpack_from("<i", document, offset)[0]
            offset += 4
            subtype = document[offset]
            offset += 1
            payload = document[offset : offset + length]
            offset += length
            value = payload if key == "chirp" else {"length": length, "subtype": subtype}
        elif element_type == 0x07:
            value = document[offset : offset + 12].hex()
            offset += 12
        elif element_type == 0x08:
            value = bool(document[offset])
            offset += 1
        elif element_type == 0x09:
            value = struct.unpack_from("<q", document, offset)[0]
            offset += 8
        elif element_type == 0x0A:
            value = None
        elif element_type == 0x10:
            value = struct.unpack_from("<i", document, offset)[0]
            offset += 4
        elif element_type in (0x11, 0x12):
            value = struct.unpack_from("<q", document, offset)[0]
            offset += 8
        elif element_type == 0x13:
            value = None
            offset += 16
        else:
            raise ValueError(f"Unsupported BSON type 0x{element_type:02x} for field {key}")
        if key in {"_id", "chirp", "field", "tag", "date", "fn"}:
            result[key] = value
    return result
