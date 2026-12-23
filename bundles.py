"""Read the Metal shader bundles shipped with the game.

Most GPU-particle shaders never reach Cache/ShaderCacheMetal: the game loads
them precompiled from Bundles2/ShadersMetal. Those bundles are Oodle streams.
This module reads them with a separate decoder library not included here:
tools/libooz.dylib, using its Ooz_Decompress entry point.
Nothing in the game folder is changed, and the game never loads the decoder.
"""
import ctypes
import struct

FOLDER = 'Bundles2/ShadersMetal'
SLACK = 64           # the decoder may read and write this far past a block
HEAD = 60            # bytes in front of the table of block sizes
LARGEST = 1 << 31    # no bundle of the game comes near this


def decoder(state):
    """Return the local Oodle decoder function, or None if it has not been built."""
    path = state / 'tools/libooz.dylib'
    if path.is_symlink() or not path.is_file():
        return None
    try:
        entry = ctypes.CDLL(str(path)).Ooz_Decompress
    except (OSError, AttributeError):
        return None
    entry.restype = ctypes.c_int
    entry.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                      ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
                      ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    return entry


def unpack(decode, raw):
    """Return one bundle's contents; raise ValueError if the bundle is unreadable."""
    if len(raw) < HEAD:
        raise ValueError('too short for a bundle')
    size, payload, head = struct.unpack_from('<III', raw, 0)
    _, _, size2, payload2, blocks, grain = struct.unpack_from('<IIQQII', raw, 12)
    if (size != size2 or payload != payload2 or head != 48 + 4 * blocks or not 0 < grain <= 1 << 24
            or size > LARGEST or blocks != -(-size // grain) or 12 + head + payload != len(raw)):
        raise ValueError('not a bundle')
    sizes = struct.unpack_from('<%dI' % blocks, raw, HEAD)
    if sum(sizes) != payload:
        raise ValueError('block sizes do not add up')
    out = bytearray(size)
    room = ctypes.create_string_buffer(grain + SLACK)
    at, done = 12 + head, 0
    for packed in sizes:
        want = min(grain, size - done)
        source = ctypes.create_string_buffer(raw[at:at + packed], packed + SLACK)
        if decode(source, packed, room, want, 0, 0, 0, None, 0, None, None, None, 0, 0) != want:
            raise ValueError('a block could not be decoded')
        out[done:done + want] = room[:want]
        at += packed
        done += want
    return bytes(out)


def libraries(data):
    """Yield each Metal library in the bundle as a separate bytes object."""
    at = data.find(b'MTLB')
    while at >= 0:
        size = struct.unpack_from('<Q', data, at + 16)[0] if at + 24 <= len(data) else 0
        if 88 <= size <= len(data) - at:
            yield data[at:at + size]
            at = data.find(b'MTLB', at + size)
        else:
            at = data.find(b'MTLB', at + 4)


def shipped(root):
    """The shader bundles of the installed game, in a stable order."""
    base = root / FOLDER
    if not base.is_dir():
        return []
    return sorted(p for p in base.rglob('*.bundle.bin') if p.is_file() and not p.is_symlink())
