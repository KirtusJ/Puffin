"""Two Profile 1 encoders from Emperor tests/cases.py and tests/control.py."""
import struct


def cell(op, x=0, y=0, z=0, k=0):
    return bytes([op, x, y, z]) + k.to_bytes(4, "little")


def image(*ops, size=0, output=0):
    return struct.pack("<4sBBHHHHH", b"\xa7CR\x1a", 1, 1, 0,
                       len(ops), size, output, 0) + b"".join(ops)
