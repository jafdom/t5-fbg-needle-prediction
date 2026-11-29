"""Read-only OSA TXT bridge. No device commands or invented device frame counter.

FBG3R wire fields: version, bridge session, bridge sequence, OSA text epoch ms,
bridge publish epoch ms, source=TXT, ports 11/12/13, nine wavelengths, FNV1a32.
The OSA text time is an unverified software label, not a hardware sample time.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
import re
import secrets
import socket
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Callable

CHANNELS = (11, 12, 13)
ROW = re.compile(rb"^T(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3})\t(.+)$")
FILE = re.compile(r"^CH_(11|12|13)_(\d{12})_(\d{6})\.txt$", re.IGNORECASE)
WINDOWS = ((1532.0, 1538.0), (1542.0, 1548.0), (1552.0, 1558.0))
MAX_PENDING_LABELS = 10_000


def fnv1a32(data: bytes) -> int:
    value = 2166136261
    for byte in data:
        value = ((value ^ byte) * 16777619) & 0xFFFFFFFF
    return value


def stamp_ms(label: str) -> int:
    # OSA writes local wall-clock-looking text. Its clock source is unknown.
    return round(dt.datetime.strptime(label, "%Y-%m-%d %H:%M:%S.%f").timestamp() * 1000)


@dataclasses.dataclass
class Row:
    channel: int
    text_time: str
    text_epoch_ms: int
    wavelength_nm: list[float]
    unknown_fields: list[float]
    raw_line: str
    source_path: str
    source_offset: int
    receive_unix_ns: int
    receive_monotonic_ns: int


def parse_row(raw: bytes, channel: int, path: str, offset: int) -> Row:
    match = ROW.fullmatch(raw.rstrip(b"\r"))
    if not match:
        raise ValueError("row_format")
    label = match[1].decode("ascii")
    fields = match[2].split(b"\t")
    if len(fields) != 6:
        raise ValueError("peak_count")
    try:
        values = [float(field.decode("ascii")) for field in fields]
        millis = stamp_ms(label)
    except (UnicodeError, ValueError, OverflowError) as exc:
        raise ValueError("number_or_time") from exc
    if not all(math.isfinite(value) for value in values):
        raise ValueError("nonfinite")
    peaks = values[::2]
    if not peaks[0] < peaks[1] < peaks[2]:
        raise ValueError("peak_order")
    if any(not (low < value < high) for value, (low, high) in zip(peaks, WINDOWS)):
        raise ValueError("peak_window")
    return Row(channel, label, millis, peaks, values[1::2],
               raw.decode("ascii"), path, offset, time.time_ns(), time.monotonic_ns())


@dataclasses.dataclass
class Tail:
    path: Path
    offset: int = 0
    pending: bytes = b""
    pending_offset: int = 0
    identity: tuple[int, int] | None = None
    skip_first_line: bool = False

    def read(self, limit: int = 256 * 1024) -> tuple[list[tuple[int, bytes]], bool, bool]:
        stat = self.path.stat()
        # Windows st_ctime_ns can advance on an append (confirmed on this host),
        # so it is not a stable file identity. NTFS volume + file ID is stable.
        if self.identity == (stat.st_dev, stat.st_ino) and self.offset == stat.st_size:
            return [], False, False
        with self.path.open("rb") as stream:
            stat = os.fstat(stream.fileno())  # Identity must match the opened handle.
            identity = (stat.st_dev, stat.st_ino)
            restarted = self.identity is not None and (identity != self.identity or stat.st_size < self.offset)
            if restarted:
                self.offset = 0
                self.pending = b""
                self.pending_offset = 0
                self.skip_first_line = False
            self.identity = identity
            if self.offset >= stat.st_size:
                return [], False, restarted
            stream.seek(self.offset)
            chunk = stream.read(limit)
        chunk_start = self.offset
        self.offset += len(chunk)
        data = self.pending + chunk
        start = self.pending_offset if self.pending else chunk_start
        pieces = data.split(b"\n")
        lines = []
        for piece in pieces[:-1]:
            if self.skip_first_line:
                self.skip_first_line = False
            else:
                lines.append((start, piece))
            start += len(piece) + 1
        self.pending = pieces[-1]
        self.pending_offset = start
        return lines, bool(chunk), restarted


class Jsonl:
    def __init__(self, path: Path | None):
        self.path = path
        self.stream = None
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.stream = path.open("a", encoding="utf-8", buffering=1)

    def write(self, obj: dict) -> None:
        if self.stream:
            self.stream.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")

    def close(self) -> None:
        if self.stream:
            self.stream.close()


class TcpSink:
    def __init__(self, host: str, port: int, events: Callable[..., None]):
        self.host, self.port, self.events = host, port, events
        self.connection: socket.socket | None = None
        self.next_attempt = 0.0

    def send(self, packet: bytes) -> bool:
        if self.connection is None:
            if time.monotonic() < self.next_attempt:
                return False
            try:
                connection = socket.create_connection((self.host, self.port), timeout=0.5)
                connection.settimeout(0.5)
                greeting = b""
                while b"FBG2R_READY,1\n" not in greeting and len(greeting) < 256:
                    greeting += connection.recv(128)
                if b"FBG2R_READY,1\n" not in greeting:
                    raise ConnectionError("legacy sensor greeting missing")
                connection.sendall(b"FBG3R_HELLO,1\n")
                greeting = b""
                while b"FBG3R_READY,1\n" not in greeting and len(greeting) < 256:
                    greeting += connection.recv(128)
                if b"FBG3R_READY,1\n" not in greeting:
                    raise ConnectionError("FBG3R_READY missing")
                self.connection = connection
                self.events("qt_connected", host=self.host, port=self.port)
            except (OSError, ConnectionError) as exc:
                self.events("qt_unavailable", detail=str(exc))
                self.next_attempt = time.monotonic() + 1
                return False
        try:
            self.connection.sendall(packet)
            return True
        except OSError as exc:
            self.events("qt_disconnected", detail=str(exc))
            self.connection.close()
            self.connection = None
            self.next_attempt = time.monotonic() + 1
            return False

    def close(self) -> None:
        if self.connection:
            self.connection.close()


class Bridge:
    def __init__(self, directory: Path, *, mode: str, start: str, frames: Jsonl,
                 raw: Jsonl, events: Jsonl, tcp: tuple[str, int] | None = None,
                 pending_ms: int = 600, stale_ms: int = 1000, quiet: bool = False,
                 pace_ms: float = 0):
        self.directory = directory
        self.mode = mode
        self.start = start
        self.frames, self.raw, self.events = frames, raw, events
        self.pending_ns = pending_ms * 1_000_000
        self.stale_ns = stale_ms * 1_000_000
        self.quiet = quiet
        self.pace_ms = pace_ms
        self.session = secrets.token_hex(4)
        self.sequence = 0
        self.tails: dict[Path, Tail] = {}
        self.active_paths: list[tuple[int, Path]] = []
        self.next_discovery_ns = 0
        self.last_directory_mtime_ns: int | None = None
        self.last_full_discovery_ns = 0
        self.initial_discovery_done = False
        self.pending: dict[str, dict[int, Row]] = {}
        self.pending_since: dict[str, int] = {}
        self.closed_times: set[str] = set()
        self.last_emitted: str | None = None
        self.highest_emitted: str | None = None
        self.last_source_ns = time.monotonic_ns()
        self.last_complete_ns = self.last_source_ns
        self.stalled = False
        self.complete_stalled = False
        self.recovery_segment_started = False
        self.stats: Counter[str] = Counter()
        self.tcp = TcpSink(*tcp, self.event) if tcp else None

    def event(self, kind: str, **details) -> None:
        self.stats[kind] += 1
        entry = {"event": kind, "bridge_session": self.session,
                 "unix_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns(), **details}
        self.events.write(entry)
        if not self.quiet and kind not in {"timestamp_gap"}:
            print(json.dumps(entry, ensure_ascii=False), file=sys.stderr, flush=True)

    def discover(self) -> list[tuple[int, Tail]]:
        now_ns = time.monotonic_ns()
        if self.mode == "live" and now_ns < self.next_discovery_ns:
            return [(channel, self.tails[path]) for channel, path in self.active_paths]
        self.next_discovery_ns = now_ns + 250_000_000
        if self.mode == "live":
            directory_mtime = self.directory.stat().st_mtime_ns
            recovery_scan_due = (now_ns - self.last_complete_ns > self.stale_ns and
                                 now_ns - self.last_full_discovery_ns >= 2_000_000_000)
            if (self.initial_discovery_done and
                directory_mtime == self.last_directory_mtime_ns and
                now_ns - self.last_full_discovery_ns < 60_000_000_000 and
                not recovery_scan_due):
                # On NTFS directory mtime can stay cached when OSA creates a new
                # minute's files. Probe predictable current/previous-minute names
                # as well as siblings of the newest known file. This is constant
                # work even after years of minute files accumulate.
                minute = dt.datetime.now().replace(second=0, microsecond=0)
                suffixes = {path.name[6:] for _, path in self.active_paths}
                for instant in (minute, minute - dt.timedelta(minutes=1)):
                    suffixes.add(instant.strftime("%Y%m%d%H%M_%H%M00.txt"))
                if not any(
                    (candidate := self.directory / f"CH_{channel}_{suffix}") not in self.tails
                    and candidate.is_file()
                    for suffix in suffixes for channel in CHANNELS
                ):
                    return [(channel, self.tails[path]) for channel, path in self.active_paths]
            self.last_directory_mtime_ns = directory_mtime
            self.last_full_discovery_ns = now_ns
        matches: dict[int, list[Path]] = {channel: [] for channel in CHANNELS}
        for entry in os.scandir(self.directory):
            match = FILE.fullmatch(entry.name)
            if not match or not entry.is_file():
                continue
            channel = int(match[1])
            matches[channel].append(Path(entry.path))
        selected = []
        for channel in CHANNELS:
            paths = sorted(matches[channel])
            if self.mode == "live":
                paths = paths[-3:]
            selected.extend((channel, path) for path in paths)
        active = {path for _, path in selected}
        for path in list(self.tails):
            if path not in active:
                del self.tails[path]
        result = []
        for channel, path in selected:
            if path not in self.tails:
                tail = Tail(path)
                if self.mode == "live" and self.start == "latest" and not self.initial_discovery_done:
                    stat = path.stat()
                    tail.offset = stat.st_size
                    tail.pending_offset = stat.st_size
                    tail.identity = (stat.st_dev, stat.st_ino)
                    if stat.st_size:
                        with path.open("rb") as stream:
                            stream.seek(stat.st_size - 1)
                            tail.skip_first_line = stream.read(1) != b"\n"
                self.tails[path] = tail
                self.event("file_opened", channel=channel, path=str(path), offset=tail.offset)
            result.append((channel, self.tails[path]))
        self.initial_discovery_done = True
        self.active_paths = [(channel, tail.path) for channel, tail in result]
        return sorted(result, key=lambda item: (item[1].path.name[6:], item[0]))

    def scan(self) -> bool:
        progressed = False
        read_batches = []
        restarted_files = []
        for channel, tail in self.discover():
            try:
                lines, changed, restarted = tail.read()
            except OSError as exc:
                self.event("file_unavailable", channel=channel, path=str(tail.path), detail=str(exc))
                continue
            progressed |= changed
            if restarted:
                self.event("file_reset", channel=channel, path=str(tail.path))
                restarted_files.append(str(tail.path))
            read_batches.append((channel, tail.path, lines))
        if restarted_files:
            self._new_segment("file_reset", paths=restarted_files)
        for channel, path, lines in read_batches:
            for offset, raw_line in lines:
                if not raw_line:
                    continue
                self._accept_line(channel, path, offset, raw_line)
        self._drain(expire=self.mode == "live")
        if self.mode == "live":
            age = time.monotonic_ns() - self.last_source_ns
            if age > self.stale_ns and not self.stalled:
                self.stalled = True
                self.event("source_stalled", age_ms=round(age / 1e6))
            complete_age = time.monotonic_ns() - self.last_complete_ns
            if complete_age > self.stale_ns and not self.complete_stalled:
                self.complete_stalled = True
                self.recovery_segment_started = False
                self.event("complete_frame_stalled", age_ms=round(complete_age / 1e6),
                           last_text_time=self.highest_emitted)
        return progressed

    def _new_segment(self, reason: str, **details) -> None:
        previous_session = self.session
        for label, rows in self.pending.items():
            self.event("incomplete_frame", text_time=label, channels=sorted(rows), reason=reason)
        self.pending.clear()
        self.pending_since.clear()
        self.closed_times.clear()
        self.last_emitted = None
        self.session = secrets.token_hex(4)
        if self.complete_stalled:
            self.recovery_segment_started = True
        self.event("new_segment", previous_session=previous_session, reason=reason, **details)

    def _accept_line(self, channel: int, path: Path, offset: int, raw_line: bytes) -> None:
        try:
            row = parse_row(raw_line, channel, str(path), offset)
        except ValueError as exc:
            self.event(str(exc), channel=channel, path=str(path), offset=offset,
                       raw_hex=raw_line[:256].hex())
            return
        self.last_source_ns = row.receive_monotonic_ns
        if self.stalled:
            self.stalled = False
            self.event("source_resumed")
        stale = (self.mode == "live" and
                 time.time_ns() - row.text_epoch_ms * 1_000_000 > self.stale_ns)
        if (self.complete_stalled and not self.recovery_segment_started and
            row.receive_monotonic_ns - self.last_complete_ns >= 1_600_000_000 and
            not stale and
            (self.highest_emitted is None or row.text_time > self.highest_emitted)):
            self._new_segment("feedback_recovered_after_stall",
                              outage_ms=round((row.receive_monotonic_ns - self.last_complete_ns) / 1e6),
                              last_text_time=self.highest_emitted)
        self.raw.write(dataclasses.asdict(row) | {"bridge_session": self.session})
        if stale:
            self.event("stale_record", channel=channel, text_time=row.text_time,
                       path=str(path), offset=offset)
            return
        label = row.text_time
        if label in self.closed_times or (self.last_emitted is not None and label <= self.last_emitted):
            self.event("late_or_duplicate", channel=channel, text_time=label, path=str(path), offset=offset)
            return
        if self.highest_emitted is not None and label <= self.highest_emitted:
            self.event("replayed_or_old_label", channel=channel, text_time=label,
                       path=str(path), offset=offset, highest=self.highest_emitted)
            return
        batch = self.pending.setdefault(label, {})
        if channel in batch:
            self.event("duplicate", channel=channel, text_time=label, path=str(path), offset=offset)
            return
        batch[channel] = row
        self.pending_since.setdefault(label, row.receive_monotonic_ns)
        if len(self.pending) > MAX_PENDING_LABELS:
            oldest = min(self.pending)
            lost = self.pending.pop(oldest)
            self.pending_since.pop(oldest, None)
            self.closed_times.add(oldest)
            self.event("incomplete_frame", text_time=oldest, channels=sorted(lost),
                       missing=[c for c in CHANNELS if c not in lost], reason="pending_limit")
            self._bound_closed_times()

    def _bound_closed_times(self) -> None:
        if len(self.closed_times) > MAX_PENDING_LABELS:
            self.closed_times = set(sorted(self.closed_times)[-MAX_PENDING_LABELS // 2:])

    def _drain(self, *, expire: bool, final: bool = False) -> None:
        now = time.monotonic_ns()
        for label in sorted(self.pending):
            rows = self.pending[label]
            complete = all(channel in rows for channel in CHANNELS)
            aged = expire and now - self.pending_since[label] >= self.pending_ns
            if not (complete or aged or final):
                break
            del self.pending[label], self.pending_since[label]
            self.closed_times.add(label)
            if not complete:
                self.event("incomplete_frame", text_time=label, channels=sorted(rows),
                           missing=[c for c in CHANNELS if c not in rows], reason="timeout" if aged else "end_of_replay")
                continue
            if self.last_emitted is not None and label <= self.last_emitted:
                self.event("out_of_order", text_time=label, previous=self.last_emitted)
                continue
            previous = self.last_emitted
            self.last_emitted = label
            self.highest_emitted = label
            self.last_complete_ns = time.monotonic_ns()
            if self.complete_stalled:
                self.complete_stalled = False
                self.recovery_segment_started = False
                self.event("complete_frame_resumed", text_time=label)
            if previous:
                delta = rows[11].text_epoch_ms - stamp_ms(previous)
                if delta != 40:
                    self.event("timestamp_gap", previous=previous, text_time=label, delta_ms=delta)
            self.sequence += 1
            receive_ns = max(row.receive_unix_ns for row in rows.values())
            monotonic_ns = max(row.receive_monotonic_ns for row in rows.values())
            frame = {
                "protocol": "FBG3R", "source_kind": "OSA_TXT", "bridge_session": self.session,
                "bridge_sequence": self.sequence, "device_sequence": None,
                "device_time_ns": None, "osa_text_time": label,
                "osa_text_epoch_ms_unverified": rows[11].text_epoch_ms,
                "bridge_receive_unix_ns": receive_ns,
                "bridge_receive_monotonic_ns": monotonic_ns,
                "bridge_publish_unix_ns": time.time_ns(),
                "bridge_publish_monotonic_ns": time.monotonic_ns(),
                "channels": {str(c): dataclasses.asdict(rows[c]) for c in CHANNELS},
                "wavelength_nm": [peak for c in CHANNELS for peak in rows[c].wavelength_nm],
                "valid": True, "validity": "complete_text_timestamp_match",
            }
            packet = self.packet(frame)
            frame["fbg3r_wire"] = packet.decode("ascii").rstrip("\n")
            # Persist the exact outgoing frame before network side effects. A full
            # disk must never cause an unrecorded frame to reach Qt.
            frame["qt_sent"] = None  # Dispatch result is recorded separately below.
            self.frames.write(frame)
            sent = self.tcp.send(packet) if self.tcp else False
            self.events.write({"event": "qt_dispatch", "bridge_session": self.session,
                               "bridge_sequence": self.sequence, "sent_to_socket": sent,
                               "unix_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns()})
            self.stats["complete_frame"] += 1
            if self.mode == "replay" and self.pace_ms > 0:
                time.sleep(self.pace_ms / 1000)
            if not self.quiet and self.sequence % 25 == 0:
                print(f"FBG3R {self.session}:{self.sequence} {label} "
                      f"11/12/13 nine peaks, Qt={'sent' if sent else 'off'}", flush=True)
        # Bound history while still recognizing recent duplicate rows.
        self._bound_closed_times()

    def packet(self, frame: dict) -> bytes:
        fields = ["FBG3R", self.session, str(frame["bridge_sequence"]),
                  str(frame["osa_text_epoch_ms_unverified"]),
                  str(frame["bridge_publish_unix_ns"] // 1_000_000), "TXT", "11", "12", "13"]
        fields.extend(f"{value:.6f}" for value in frame["wavelength_nm"])
        body = ",".join(fields).encode("ascii")
        return body + f",{fnv1a32(body):08x}\n".encode("ascii")

    def finish(self) -> None:
        self._drain(expire=False, final=True)
        if self.tcp:
            self.tcp.close()
        for sink in (self.frames, self.raw, self.events):
            sink.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("replay", "live"))
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--start", choices=("beginning", "latest"), default="latest")
    parser.add_argument("--poll-ms", type=int, default=40)
    parser.add_argument("--pending-ms", type=int, default=600)
    parser.add_argument("--stale-ms", type=int, default=1000)
    parser.add_argument("--duration-s", type=float, default=0)
    parser.add_argument("--pace-ms", type=float, default=0,
                        help="Replay only: minimum delay after each complete frame")
    parser.add_argument("--qt-host", default="")
    parser.add_argument("--qt-port", type=int, default=0)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if not args.data_dir.is_dir():
        parser.error("--data-dir must exist")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("--output-dir must be new or empty to avoid mixing experiments")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bridge = Bridge(args.data_dir, mode=args.mode, start=args.start,
                    frames=Jsonl(args.output_dir / "frames.jsonl"),
                    raw=Jsonl(args.output_dir / "raw_rows.jsonl"),
                    events=Jsonl(args.output_dir / "events.jsonl"),
                    tcp=(args.qt_host, args.qt_port) if args.qt_host and args.qt_port else None,
                    pending_ms=args.pending_ms, stale_ms=args.stale_ms, quiet=args.quiet,
                    pace_ms=args.pace_ms)
    started = time.monotonic()
    started_ns = time.time_ns()
    try:
        if args.mode == "replay":
            while bridge.scan():
                pass
        else:
            while not args.duration_s or time.monotonic() - started < args.duration_s:
                bridge.scan()
                time.sleep(args.poll_ms / 1000)
    except KeyboardInterrupt:
        pass
    finally:
        bridge.finish()
    summary = {"session": bridge.session, "sequence": bridge.sequence,
               "stats": dict(bridge.stats), "elapsed_s": round(time.monotonic() - started, 3)}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    source_files = {}
    for path in sorted(bridge.tails):
        try:
            stat = path.stat()
            entry = {"size_at_end": stat.st_size, "mtime_ns_at_end": stat.st_mtime_ns}
            if args.mode == "replay":
                entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            source_files[str(path)] = entry
        except OSError as exc:
            source_files[str(path)] = {"error": str(exc)}
    manifest = {
        "bridge_session": bridge.session, "started_unix_ns": started_ns,
        "finished_unix_ns": time.time_ns(), "mode": args.mode,
        "data_dir": str(args.data_dir.resolve()), "output_dir": str(args.output_dir.resolve()),
        "start_mode": args.start, "poll_ms": args.poll_ms, "pending_ms": args.pending_ms,
        "stale_ms": args.stale_ms, "pace_ms": args.pace_ms,
        "source_time_semantics": "OSA text label; hardware origin and synchronization unverified",
        "host_timezone": str(dt.datetime.now().astimezone().tzinfo),
        "bridge_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_files": source_files,
    }
    (args.output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
