import struct
import zlib


def _chunks(data: bytes):
    pos = 8
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        yield data[pos + 4:pos + 8].decode("ascii"), data[pos:pos + 12 + length]
        pos += 12 + length


def png_chunks(data: bytes) -> list[str]:
    return [name for name, _ in _chunks(data)]


def with_text_chunks(png: bytes, text: dict[str, str]) -> bytes:
    extra = b""
    for key, value in text.items():
        body = key.encode() + b"\0" + value.encode()
        extra += (struct.pack(">I", len(body)) + b"tEXt" + body
                  + struct.pack(">I", zlib.crc32(b"tEXt" + body)))
    ihdr_end = 8 + 12 + 13
    return png[:ihdr_end] + extra + png[ihdr_end:]
