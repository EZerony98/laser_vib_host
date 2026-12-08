"""Bounded, local-only waveform retention. The production database stays independent."""
from collections import Counter, deque
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from io import BytesIO
import json
import logging
from pathlib import Path
from queue import Empty, Full, Queue
import shutil
from tempfile import TemporaryDirectory
from threading import Thread

import numpy as np

from src.algo.antispeckle import isolated_spike_runs
from src.algo.fft_asd import SAMPLE_RATE, SAMPLES
from src.algo.v34_engine import Zone
from .sqlite_repo import Repository

LOGGER = logging.getLogger(__name__)
SHORT_SAMPLES = 18_000
SHIFT_LIMITS = {"speckle": 14, "bearing": 3, "ok": 3}
SHORT_SUFFIX = "_180ms.npz"
STAGING_PREFIX = ".staging-"


def short_window(voltage):
    starts, stops, deviation = isolated_spike_runs(voltage)
    if not starts.size:
        return (len(voltage) - SHORT_SAMPLES) // 2, "midpoint"
    points = np.concatenate([starts[stops - starts > offset] + offset for offset in range(5)])
    center = int(points[np.argmax(deviation[points])])
    return min(max(0, center - SHORT_SAMPLES // 2), len(voltage) - SHORT_SAMPLES), "spike"


@dataclass(frozen=True)
class StoredWaveform:
    path: Path
    day: date
    bytes_used: int


class WaveformTier:
    def __init__(self, root, limit, *, bundles=False):
        self.root, self.limit, self.bundles = root, limit, bundles
        self.entries = deque()
        self.bytes_used = 0

    def load(self):
        entries = []
        for day in self.root.glob("????-??-??"):
            if not day.is_dir() or day.is_symlink():
                continue
            try:
                day_date = date.fromisoformat(day.name)
            except ValueError:
                continue
            for path in day.iterdir():
                if path.is_symlink():
                    continue
                if path.is_dir() and path.name.startswith(STAGING_PREFIX):
                    shutil.rmtree(path)
                    continue
                if self.bundles and path.is_dir() and self.bundle_type(path) is not None:
                    size = sum(item.stat().st_size for item in self.bundle_files(path))
                    if not size:
                        continue
                elif not self.bundles and path.name.endswith(SHORT_SUFFIX) and path.is_file():
                    size = path.stat().st_size
                else:
                    continue
                entries.append((day_date, path.stat().st_mtime, path, size))
        for day, _, path, size in sorted(entries):
            self.add(path, day, size)

    @staticmethod
    def bundle_type(path):
        pieces = path.name.rsplit("_", 2)
        if len(pieces) == 3 and pieces[1] in SHIFT_LIMITS and pieces[2] in ("day", "night"):
            return pieces[1], pieces[2]
        return None

    @staticmethod
    def bundle_files(path):
        paths = (path / f"A{attempt}.npz" for attempt in (1, 2))
        return (file for file in paths if file.is_file() and not file.is_symlink())

    def add(self, path, day, size):
        self.entries.append(StoredWaveform(path, day, size))
        self.bytes_used += size

    def discard(self):
        entry = self.entries[0]
        if self.bundles:
            for path in self.bundle_files(entry.path):
                path.unlink(missing_ok=True)
            try:
                entry.path.rmdir()
            except OSError:
                pass
        else:
            entry.path.unlink(missing_ok=True)
        self.entries.popleft()
        self.bytes_used -= entry.bytes_used
        try:
            entry.path.parent.rmdir()
        except OSError:
            pass

    def prune(self, cutoff):
        while self.entries and self.entries[0].day < cutoff:
            self.discard()

    def make_room(self, size, *, keep_from=None):
        if size > self.limit:
            return False
        while self.entries and self.bytes_used + size > self.limit:
            if keep_from is not None and self.entries[0].day >= keep_from:
                return False
            self.discard()
        return True


class DiagnosticWaveforms:
    def __init__(self, repo, settings):
        self.repo = repo
        root = repo.path.parent / "diagnostic_waveforms"
        self.retention_days = settings.get("retention_days", 30)
        if type(self.retention_days) is not int or self.retention_days < 1:
            raise ValueError("诊断波形保留天数须为正整数")
        limits = [float(settings.get(key, default)) for key, default in
                  (("short_max_gb", 12), ("full_max_gb", 2))]
        if not all(np.isfinite(limit) and limit > 0 for limit in limits):
            raise ValueError("诊断波形容量须为正数")
        self.short = WaveformTier(root / "short", round(limits[0] * 10**9))
        self.full = WaveformTier(root / "full", round(limits[1] * 10**9), bundles=True)
        self.limits_day = None
        self.counts = Counter()
        self.jobs = Queue(maxsize=16)
        self.thread = Thread(name="spectrum-waveform-archive", target=self.run, daemon=True)
        self.thread.start()

    def submit(self, run_id, outcome):
        if not any(capture.voltage is not None for _, capture, _ in measurements(outcome)):
            return
        try:
            self.jobs.put_nowait((run_id, outcome))
        except Full:
            LOGGER.warning("诊断波形写入繁忙，跳过记录 %s", run_id)

    def close(self):
        if self.thread.is_alive():
            self.jobs.put(None)
            self.thread.join()

    def run(self):
        for tier in (self.short, self.full):
            try:
                tier.load()
            except OSError:
                LOGGER.exception("无法读取诊断波形目录 %s", tier.root)
                # Prevent writes until existing usage can be accounted for on restart.
                tier.limit = 0
        while True:
            now = date.today()
            try:
                self.housekeeping(now)
            except OSError:
                LOGGER.exception("无法恢复诊断配额")
            try:
                job = self.jobs.get(timeout=60)
            except Empty:
                continue
            try:
                if job is None:
                    return
                run_id, outcome = job
                row = self.repo.run(run_id)
                if row is not None:
                    self.save(row, outcome, today=date.today())
            except Exception:
                LOGGER.exception("诊断波形存档失败 · 记录 %s", job[0])
            finally:
                self.jobs.task_done()

    def housekeeping(self, today):
        cutoff = today - timedelta(days=self.retention_days - 1)
        for tier in (self.short, self.full):
            try:
                tier.prune(cutoff)
                tier.make_room(0, keep_from=today if tier.bundles else None)
            except OSError:
                LOGGER.exception("诊断波形清理失败 · %s", tier.root)
        if self.limits_day != today:
            day_dir = self.full.root / today.isoformat()
            self.counts = Counter()
            for entry in day_dir.glob("*"):
                kind = self.full.bundle_type(entry)
                if entry.is_dir() and not entry.is_symlink() and kind is not None:
                    self.counts[kind] += sum(1 for _ in self.full.bundle_files(entry))
            self.limits_day = today

    def save(self, row, outcome, *, today):
        saved_at = datetime.fromisoformat(row["time"])
        if saved_at.date() < today - timedelta(days=self.retention_days - 1):
            return
        if self.limits_day != today:
            self.housekeeping(today)
        samples = [(number, capture, result) for number, capture, result in measurements(outcome)
                   if capture.voltage is not None and capture.voltage.shape == (SAMPLES,)
                   and capture.calibration is not None]
        if not samples:
            return
        try:
            self.save_short(row, outcome, saved_at.date(), samples[-1])
        except OSError:
            LOGGER.exception("短波形存档失败 · 记录 %s", row["id"])
        if row["mode"] == "production" and saved_at.date() == today:
            self.save_full(row, outcome, saved_at, samples)

    def short_path(self, row):
        return self.short.root / (row["file_prefix"] + SHORT_SUFFIX)

    def full_bundle(self, row):
        prefix = self.full.root / row["file_prefix"]
        for category in SHIFT_LIMITS:
            count = 2 if category == "speckle" else 1
            for shift in ("day", "night"):
                path = prefix.with_name(f"{prefix.name}_{category}_{shift}")
                if not path.is_symlink() and len(tuple(self.full.bundle_files(path))) == count:
                    return path
        return None

    def save_short(self, row, outcome, day, sample):
        path = self.short_path(row)
        if path.is_file() or not self.short.limit:
            return
        start, reason = short_window(sample[1].voltage)
        data = pack_waveform(row, outcome, sample, start, SHORT_SAMPLES, reason)
        if self.short.make_room(len(data)):
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=STAGING_PREFIX, dir=path.parent) as staging:
                temp = Path(staging) / path.name
                Repository.write_atomic(temp, lambda stream: stream.write(data))
                temp.replace(path)
            self.short.add(path, day, len(data))

    def save_full(self, row, outcome, saved_at, samples):
        category = None
        if len(samples) == 2 and any(result.fh >= outcome.params.fh_speckle_threshold
                                     for _, _, result in samples):
            category = "speckle"
        elif outcome.output == "NG" and samples[-1][2].zone == Zone.NG:
            category, samples = "bearing", samples[-1:]
        elif outcome.output == "OK" and outcome.attempts == 1:
            category = "ok"
        if category is None or not self.full.limit:
            return
        shift = "night" if saved_at.hour < 8 or saved_at.hour >= 20 else "day"
        key = category, shift
        path = self.full.root / f"{row['file_prefix']}_{category}_{shift}"
        if path.exists() or self.counts[key] + len(samples) > SHIFT_LIMITS[category]:
            return
        files = [(sample[0], pack_waveform(row, outcome, sample, 0, SAMPLES, category)) for sample in samples]
        size = sum(len(data) for _, data in files)
        if not self.full.make_room(size, keep_from=saved_at.date()):
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=STAGING_PREFIX, dir=path.parent) as staging:
            bundle = Path(staging) / "bundle"
            bundle.mkdir()
            for attempt, data in files:
                Repository.write_atomic(bundle / f"A{attempt}.npz", lambda stream: stream.write(data))
            bundle.rename(path)
        self.full.add(path, saved_at.date(), size)
        self.counts[key] += len(samples)


def measurements(outcome):
    if outcome.first_measurement is not None:
        yield 1, *outcome.first_measurement
    if outcome.capture is not None and outcome.result is not None:
        yield outcome.attempts, outcome.capture, outcome.result


def pack_waveform(row, outcome, sample, start, length, reason):
    attempt, capture, result = sample
    data = BytesIO()
    np.savez_compressed(
        data, volts=capture.voltage[start:start + length].astype(np.float32), sample_rate_hz=SAMPLE_RATE,
        calibration=json.dumps(asdict(capture.calibration)), start_sample=start, selection=reason,
        sn=row["serial"], tray=row["tray"], position=row["position"] or 0, model=row["model"],
        run_id=row["id"], time=row["time"], attempts=attempt, final_output=outcome.output,
        zone=result.zone.value, v34_metrics=json.dumps(result.metrics(), allow_nan=False),
        production_profile=outcome.params.revision(), production_settings=outcome.params.snapshot(),
    )
    return data.getvalue()
