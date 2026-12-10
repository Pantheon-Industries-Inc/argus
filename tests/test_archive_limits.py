"""An archive built to cost the server: one whose damaged ZIP directory makes recovery check the same member again
and again, and one that unpacks past the disk it is written to. Each stops with a plain reason, early."""
import shutil
import struct
import time
import zipfile
import zlib
from collections import namedtuple

import pytest

from prepare import archive_recovery, formats


def crafted(path, entries: int, size: int) -> None:
    """One stored member whose checksum is wrong, followed by 32K fake ZIP signatures (each a place its data could
    start), and `entries` directory entries that all point at it under other names."""
    local = struct.pack('<4sHHHHHIIIHH', b'PK\x03\x04', 20, 0, 0, 0, 0, zlib.crc32(b'other'), size, size, 1, 0) + b'a'
    body = local + b'\0' * size + b'PK\x05\x06' * (1 << 15) + b'\0' * size
    cd = b''
    for i in range(entries):
        name = f'n{i}'.encode()
        cd += struct.pack('<4sHHHHHHIIIHHHHHII', b'PK\x01\x02', 20, 20, 0, 0, 0, 0, zlib.crc32(b'other'), size, size,
                          len(name), 0, 0, 0, 0, 0, 0) + name
    path.write_bytes(body + cd + struct.pack('<4sHHHHIIH', b'PK\x05\x06', 0, 0, entries, entries, len(cd), len(body), 0))


def test_a_directory_pointing_every_entry_at_one_member_is_recovered_in_bounded_time(tmp_path):
    # before the bound each entry inflated the member once per fake signature: 32K x 256KB per entry, about a minute
    # for these 100 entries and months for a 100MB archive of 65K entries
    path = tmp_path / 'up.zip'
    crafted(path, 100, 256 << 10)
    t = time.monotonic()
    root, notes, apart = formats.open_archives(path, tmp_path / 'unpacked')
    assert time.monotonic() - t < 10
    assert any('damaged ZIP directory' in n for n in notes), notes


def test_recovery_stops_at_its_byte_and_time_budget_with_a_plain_reason(tmp_path, monkeypatch):
    path = tmp_path / 'up.zip'
    crafted(path, 20, 64 << 10)
    monkeypatch.setattr(archive_recovery, 'RECOVERY_READ_FACTOR', 0)
    monkeypatch.setattr(archive_recovery, 'RECOVERY_READ_FLOOR', 1 << 20)
    root, notes, apart = formats.open_archives(path, tmp_path / 'a')
    assert notes == ['up.zip is damaged in a way that would take too long to recover, so it was not opened.'], notes
    monkeypatch.setattr(archive_recovery, 'RECOVERY_READ_FLOOR', 1 << 40)
    monkeypatch.setattr(archive_recovery, 'RECOVERY_SECONDS', -1)
    root, notes, apart = formats.open_archives(path, tmp_path / 'b')
    assert notes == ['up.zip is damaged in a way that would take too long to recover, so it was not opened.'], notes


def test_a_directory_listing_more_files_than_an_upload_holds_is_not_checked(tmp_path, monkeypatch):
    path = tmp_path / 'up.zip'
    crafted(path, 60, 1 << 10)
    monkeypatch.setattr(formats, 'UNPACK_MAX_FILES', 50)
    root, notes, apart = formats.open_archives(path, tmp_path / 'unpacked')
    assert notes == ['up.zip lists more files than one upload may hold, so it was not opened.'], notes


def zip_of(path, sizes):
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        for i, n in enumerate(sizes):
            z.writestr(f'rec/f{i}.bin', b'\0' * n)


def written(folder):
    return [p for p in folder.rglob('*') if p.is_file() and not p.name.startswith('.')] if folder.exists() else []


def test_an_archive_that_declares_more_than_the_disk_has_free_is_refused_before_a_byte_is_written(tmp_path, monkeypatch):
    # 3MB of zeros compress to a few KB: the archive is small, what it unpacks to is not
    path = tmp_path / 'up.zip'
    zip_of(path, [1 << 20] * 3)
    free = shutil.disk_usage(tmp_path).free
    monkeypatch.setattr(formats, 'UNPACK_MIN_FREE', free - (2 << 20), raising=False)
    with pytest.raises(formats.UnpackLimit, match='more than the disk has room for'):
        formats.open_archives(path, tmp_path / 'unpacked')
    assert written(tmp_path / 'unpacked') == []
    monkeypatch.setattr(formats, 'UNPACK_MIN_FREE', free - (64 << 20), raising=False)   # room: it unpacks
    root, notes, apart = formats.open_archives(path, tmp_path / 'unpacked2')
    assert sorted(p.name for p in written(root)) == ['f0.bin', 'f1.bin', 'f2.bin']


def test_unpacking_stops_when_another_writer_fills_the_disk_and_leaves_no_partial_file(tmp_path, monkeypatch):
    path = tmp_path / 'up.zip'
    zip_of(path, [4 << 20, 4 << 20])
    real = shutil.disk_usage
    calls = []
    Usage = namedtuple('Usage', 'total used free')

    def filling(where):
        calls.append(where)
        u = real(where)
        return u if len(calls) == 1 else Usage(u.total, u.total, 0)    # full once unpacking has begun
    monkeypatch.setattr(shutil, 'disk_usage', filling)
    monkeypatch.setattr(formats, 'UNPACK_RECHECK', 1 << 20, raising=False)
    with pytest.raises(formats.UnpackLimit, match='more than the disk has room for'):
        formats.open_archives(path, tmp_path / 'unpacked')
    assert len(calls) >= 2
    assert written(tmp_path / 'unpacked') == []
