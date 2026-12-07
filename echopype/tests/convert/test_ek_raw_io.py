import struct

from echopype.convert.utils.ek_raw_io import RawSimradFile


def test_peek_raw3_reads_channel_id(tmp_path):
    """peek() on a RAW3 datagram returns its channel id and leaves the position unchanged.

    It is what the parser calls to resync after a bad datagram; it used to fail with
    ``'tuple' object has no attribute 'strip'`` (EX1903L2_EK60-D20190625-T190855.raw).
    """
    channel_id = "WBT 746998-15 ES70-7C"
    body = channel_id.encode("latin_1").ljust(128, b"\x00") + b"\x00" * 32
    path = tmp_path / "raw3.raw"
    path.write_bytes(struct.pack("=l", 8 + len(body)) + b"RAW3" + struct.pack("=2L", 1, 2) + body)

    with RawSimradFile(str(path)) as fid:
        header = fid.peek()
        assert header["type"] == "RAW3"
        assert header["channel_id"] == channel_id
        assert fid._tell_bytes() == 0
