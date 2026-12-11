"""The previous spectrum station's maintained per-position FINS handshake."""
from dataclasses import dataclass, replace
import logging
import sqlite3
from threading import Event

from src.algo.v34_params import FROZEN_V34, V34Params
from src.storage.sqlite_repo import RunIdentity

LOGGER = logging.getLogger(__name__)

PC_START, PC_STOP, PC_DONE, PC_FAULT = (1, 2, 4, 8)
PLC_EMERGENCY, PLC_READY, PLC_COMPLETE, PLC_FAULT = (1, 2, 4, 8)
CYCLE_SECONDS = 8.5


@dataclass(frozen=True)
class PlcState:
    tray: int
    status: int
    position: int
    heartbeat: int
    half_rpm: int | None = None

    @property
    def rpm(self):
        return 2 * self.half_rpm if self.half_rpm is not None else None

    @property
    def ready(self):
        return bool(self.status & PLC_READY)

    @property
    def complete(self):
        return bool(self.status & PLC_COMPLETE)

    @property
    def fault(self):
        if self.status & PLC_EMERGENCY:
            return "PLC 急停"
        if self.status & PLC_FAULT:
            return "PLC 故障"
        return ""

    def at_position(self, tray, position):
        return (self.ready and not (self.complete or self.fault)
                and self.tray == tray and self.position == position)


class LegacyFins:
    def __init__(self, client, config):
        self.client = client
        self.addresses = {key: (value["area"], value["address"])
                          for key, value in config["addresses"].items()}
        self.addresses.setdefault("motor_half_rpm", ("DM", 3509))

    def read(self):
        tray = self.client.read_words(*self.addresses["tray_id"], 1)[0]
        names = ("plc_status_word", "current_position", "plc_heartbeat", "motor_half_rpm")
        fields = [self.addresses[key] for key in names]
        if len({area for area, _ in fields}) == 1:
            first = min(addr for _, addr in fields)
            last = max(addr for _, addr in fields)
            if last - first <= 16:
                values = self.client.read_words(fields[0][0], first, last - first + 1)
                return PlcState(tray, *(values[addr - first] for _, addr in fields))
        return PlcState(tray, *(self.client.read_words(area, addr, 1)[0] for area, addr in fields))

    def write(self, key, value):
        area, address = self.addresses[key]
        self.client.write_words(area, address, [value])
        if key == "pc_command_word":
            LOGGER.info("FINS 写入 %s%d = %d", area, address, value)


@dataclass(frozen=True)
class Outcome:
    output: str
    attempts: int
    capture: object = None
    result: object = None
    message: str = ""
    run_id: int | None = None
    params: V34Params = FROZEN_V34
    first_measurement: tuple | None = None
    plc_rpm: int | None = None


@dataclass(frozen=True)
class AutoSetup:
    model: str
    operator: str
    archive: bool
    confirmed_interruption: tuple[int, int] | None = None  # 批次 ID、未完成点位


@dataclass
class Running:
    position: int
    deadline: float
    cancel: Event
    future: object


@dataclass(frozen=True)
class Retest:
    position: int
    reason: str
    due: float | None = None


class Automation:
    def __init__(self, io, config, submit, report, records):
        self.io = io
        self.limit = config["positions_per_tray"]
        if not 1 <= self.limit <= 15:
            raise ValueError("FINS 点位数须为 1 至 15")
        self.resume_stable_sec = max(0, config.get("auto_resume_stable_sec", 1.0))
        self.extra_retest_rounds = max(0, int(config.get("same_position_retry_rounds", 1)))
        self.retest_interval = max(0, config.get("same_position_retry_delay_ms", 350)) / 1000
        self.submit = submit
        self.report = report
        self.records = records
        self.armed = self.paused = self.faulted = False
        self.resume_since = None
        self.pending_command = None
        self.batch = None
        self.running = None
        self.retest = None
        self.retest_rounds = 0
        self.retiring = None
        self.done_at = None
        self.tray_complete = False
        self.restore_mask = False
        self.saved_path = None
        self.note = ""

    @property
    def worker_busy(self):
        return self.running is not None or (self.retiring is not None and not self.retiring.done())

    @property
    def mask(self):
        return sum(1 << position for position, output in self.batch.results.items() if output == "OK")

    def command(self, value):
        self.io.write("pc_command_word", value)

    def flush_command(self):
        if self.pending_command is not None:
            self.command(self.pending_command)
            self.pending_command = None

    def cancel_capture(self):
        if self.running is not None:
            self.running.cancel.set()
            self.retiring = self.running.future
            self.running = None

    def stop(self, message, *, fault):
        if self.armed:
            self.pending_command = PC_STOP | (PC_FAULT if fault else 0)
        self.armed = self.paused = False
        self.faulted = fault
        self.note = message
        self.resume_since = None
        self.done_at = None
        self.retest = None
        self.cancel_capture()

    def pause(self, message):
        self.resume_since = None
        if not self.armed:
            return
        if not self.paused:
            self.cancel_capture()
            self.done_at = None
            self.restore_mask = True
            self.pending_command = 0
        self.paused = True
        self.note = f"自动化暂停 · {message}"

    def resume_ready(self, plc, device_ready, now):
        if self.batch is not None and not self.tray_complete:
            if plc.tray != self.batch.tray:
                self.note = f"自动化暂停 · 等待原托盘 {self.batch.tray}"
                self.resume_since = None
                return False
            if plc.ready and not plc.complete and self.batch.pending not in (None, plc.position):
                self.note = f"自动化暂停 · 等待原点位 {self.batch.pending}"
                self.resume_since = None
                return False
        if not device_ready or self.worker_busy:
            self.resume_since = None
            return False
        if self.resume_since is None:
            self.resume_since = now
        return now - self.resume_since >= self.resume_stable_sec

    def tick(self, plc, setup, device_ready, now, *, is_requested=None, retry_requested=False):
        self.flush_command()
        if setup is None:
            self.resume_since = None
            if self.armed:
                self.stop("已退出自动化", fault=False)
        elif plc.fault:
            self.resume_since = None
            if self.armed:
                self.pause(plc.fault)
            else:
                self.note = plc.fault
        else:
            try:
                self.advance(plc, setup, device_ready, now, is_requested, retry_requested)
            except (sqlite3.Error, ValueError) as exc:
                self.stop(f"自动化中止 · {exc}", fault=True)
        self.flush_command()

    @staticmethod
    def returned_to_first_position(batch, plc):
        return (batch is not None and plc.tray == batch.tray and plc.ready and not plc.complete
                and plc.position == 1 and max(batch.pending or 0, *batch.results, 0) > 1)

    def replace_batch(self, batch, setup, is_requested):
        cycle = self.records.available_mapping_cycle(batch.tray, after=batch.started)
        if cycle is None or (is_requested is not None and not is_requested()):
            point = batch.pending or max(batch.results)
            self.note = (f"托盘 {batch.tray} 原断点在点位 {point} · PLC 当前点位 1"
                         " · 若已换料，等待新批次跑合绑定")
            return None
        return self.records.repo.begin_batch(batch.tray, setup.model, setup.operator,
                                             mapping_cycle=cycle, replaces=batch.id)

    def confirmed_resume_ready(self, batch, plc, setup, now):
        if (batch is None or batch.model != setup.model or batch.pending is None
                or setup.confirmed_interruption != (batch.id, batch.pending)):
            self.resume_since = None
            self.note = "确认时的托盘断点已改变，请重新进入自动化核对"
            return False
        target = batch.pending + 1
        if target > self.limit or not plc.at_position(batch.tray, target):
            self.resume_since = None
            self.note = f"托盘 {batch.tray} 等待已确认的点位 {target} 到位 · PLC 当前点位 {plc.position}"
            return False
        if self.records.available_mapping_cycle(batch.tray, after=batch.started) is not None:
            self.resume_since = None
            self.note = f"托盘 {batch.tray} 有新跑合批次，重新进入自动化并等点位 1 到位"
            return False
        if self.resume_since is None:
            self.resume_since = now
        self.note = f"托盘 {batch.tray} · 核对点位 {target} 持续到位"
        if now - self.resume_since < self.resume_stable_sec:
            return False
        if not self.io.read().at_position(batch.tray, target):
            self.resume_since = None
            return False
        return True

    def advance(self, plc, setup, device_ready, now, is_requested, retry_requested):
        replacement = None
        interrupted_position = None
        if not self.armed:
            if not device_ready or self.worker_busy:
                self.resume_since = None
                self.note = "等待 LabJack 连接"
                return
            if plc.complete:
                self.resume_since = None
                self.note = "等待 PLC 复位整托完成信号"
                return
            saved = self.records.repo.open_batch(plc.tray) if plc.tray > 0 else None
            if setup.confirmed_interruption is not None:
                if not self.confirmed_resume_ready(saved, plc, setup, now):
                    return
                interrupted_position = saved.pending
            elif self.returned_to_first_position(saved, plc):
                replacement = self.replace_batch(saved, setup, is_requested)
                if replacement is None:
                    return
            elif saved is not None and saved.pending not in (None, plc.position):
                self.note = (f"托盘 {plc.tray} 等待原点位 {saved.pending} 重测"
                             f" · PLC 当前点位 {plc.position}")
                if saved.pending < self.limit and plc.at_position(plc.tray, saved.pending + 1):
                    self.note += " · 可退出后重新进入并确认当前点位"
                return
            self.resume_since = None
            if is_requested is not None and not is_requested():
                return
            if interrupted_position is not None:
                replacement = self.records.repo.advance_interrupted_position(saved)
            self.armed = True
            self.faulted = False
            self.batch = replacement
            self.restore_mask = replacement is not None
            self.tray_complete = False
            self.saved_path = None
            self.command(0)
            if interrupted_position is not None and not self.io.read().at_position(plc.tray, plc.position):
                self.pause("PLC 点位已改变，等待确认后的点位重新到位")
                return
        elif not self.tray_complete and not self.worker_busy and self.returned_to_first_position(self.batch, plc):
            self.resume_since = None
            if not self.restore_mask or self.done_at is not None:
                self.command(0)
                self.done_at = None
                self.restore_mask = True
            if not device_ready:
                self.note = "等待 LabJack 连接"
                return
            replacement = self.replace_batch(self.batch, setup, is_requested)
            if replacement is None:
                return
            self.batch = replacement
            self.retest = None
            self.note = f"托盘 {plc.tray} 已识别新批次 · PLC 点位 1"
        if self.paused:
            if not self.resume_ready(plc, device_ready, now):
                return
            self.paused = False
        if self.running is not None:
            self.check_running(plc, setup, now, is_requested)
            return
        if self.worker_busy:
            return
        if self.retest is not None:
            self.advance_retest(plc, device_ready, now, is_requested, retry_requested)
            return

        if self.done_at is not None:
            if plc.complete or not plc.ready or (plc.tray == self.batch.tray and plc.position > self.done_at):
                self.command(0)
                self.done_at = None
            elif plc.tray != self.batch.tray or plc.position != self.done_at:
                self.stop("PLC 未确认当前点位完成就更换了托盘或位置", fault=True)
                return
            else:
                return

        if self.tray_complete:
            if plc.complete:
                return
            self.batch = None
            self.tray_complete = False
            self.saved_path = None

        if not (plc.ready or plc.complete):
            self.note = "等待 PLC 点位到位"
            return
        tray = self.batch.tray if plc.complete and plc.tray == 0 and self.batch else plc.tray
        if tray <= 0 or (not plc.complete and not 1 <= plc.position <= self.limit):
            self.note = f"等待有效 PLC 托盘号或点位（{plc.tray} / {plc.position}）"
            return
        if self.batch is None:
            cycle = self.records.available_mapping_cycle(tray) if not plc.complete else None
            self.batch = self.records.repo.begin_batch(tray, setup.model, setup.operator, mapping_cycle=cycle)
            self.restore_mask = True
            if self.returned_to_first_position(self.batch, plc):
                replacement = self.replace_batch(self.batch, setup, is_requested)
                if replacement is None:
                    return
                self.batch = replacement
        elif self.batch.tray != tray:
            self.pause(f"托盘已改变，等待原托盘 {self.batch.tray}")
            return

        if self.batch.pending is not None and (plc.complete or self.batch.pending != plc.position):
            self.note = (f"托盘 {self.batch.tray} 等待原点位 {self.batch.pending} 重测"
                         f" · PLC 当前点位 {plc.position}")
            if self.batch.pending < self.limit and plc.at_position(tray, self.batch.pending + 1):
                self.note += " · 可退出后重新进入并确认当前点位"
            return
        if self.restore_mask:
            self.io.write("spectrum_ok_word", self.mask)
            self.restore_mask = False
        if plc.complete:
            self.finish_tray()
        elif plc.position in self.batch.results and self.batch.pending is None:
            if is_requested is not None and not is_requested():
                self.stop("已退出自动化", fault=False)
                return
            self.command(PC_DONE)
            self.done_at = plc.position
            self.note = f"点位 {plc.position} 已完成，等待 PLC 确认"
        elif plc.position in self.batch.interrupted or plc.position in self.batch.skipped(self.limit):
            self.stop(f"PLC 点位 {plc.position} 与托盘断点不符，请确认点位后重新进入自动化", fault=True)
        else:
            self.retest_rounds = 0
            self.start_position(plc.position, now, is_requested)
            if self.running is not None:
                if interrupted_position is not None:
                    self.note += f" · 点位 {interrupted_position} 已登记为中断未测"
                elif replacement is not None:
                    self.note += " · 已切换到新跑合批次"

    def hold_for_retest(self, reason, now, *, automatic=False):
        position = self.running.position
        self.cancel_capture()
        due = None
        if automatic and self.retest_rounds < self.extra_retest_rounds:
            due = now + self.retest_interval
        self.retest = Retest(position, reason, due)
        self.note = f"点位 {position} 待重测 · {reason}"

    def advance_retest(self, plc, device_ready, now, is_requested, retry_requested):
        retest = self.retest
        if not self.at_position(plc, retest.position):
            self.note = (f"托盘 {self.batch.tray} 点位 {retest.position} 待重测"
                         f" · PLC 当前托盘 {plc.tray} / 点位 {plc.position}，等待原点位到位")
            return
        if not device_ready:
            self.note = f"点位 {retest.position} 待重测 · 等待 LabJack 就绪"
            return
        if retry_requested or (retest.due is not None and now >= retest.due):
            if is_requested is not None and not is_requested():
                return
            self.retest = None
            self.retest_rounds += 1
            # DM3500 stays at START between captures; reassert only after a PLC pause.
            restore = self.restore_mask
            if restore:
                self.io.write("spectrum_ok_word", self.mask)
                self.restore_mask = False
            self.start_position(retest.position, now, is_requested, send_start=restore)
        else:
            action = "自动原位重测" if retest.due is not None else "点击重测当前点位"
            self.note = f"点位 {retest.position} · {retest.reason} · {action}"

    def start_position(self, position, now, is_requested, *, send_start=True):
        if is_requested is not None and not is_requested():
            self.stop("已退出自动化", fault=False)
            return
        self.records.repo.begin_position(self.batch.id, position)
        self.batch = replace(self.batch, pending=position)
        deadline = now + CYCLE_SECONDS
        cancel = Event()
        if is_requested is not None and not is_requested():
            self.stop("已退出自动化", fault=False)
            return
        if send_start:
            self.command(PC_START)
        self.running = Running(position, deadline, cancel, self.submit(cancel, deadline))
        self.note = f"托盘 {self.batch.tray} · 点位 {position} · 采集中"

    def finish_tray(self):
        if self.batch.pending is not None:
            self.stop(f"PLC 发出整托完成，点位 {self.batch.pending} 仍需测试", fault=True)
            return
        skipped = self.batch.skipped(self.limit, finished=True)
        try:
            self.saved_path = self.records.finish(self.batch, skipped)
        except (OSError, sqlite3.Error, ValueError) as exc:
            self.stop(f"整托 CSV 保存失败 · {exc}", fault=True)
            return
        self.tray_complete = True
        self.note = f"整托完成 · 实测 {len(self.batch.results)} / 跑合跳过 {len(skipped)}"
        if self.batch.interrupted:
            self.note += f" / 中断未测 {len(self.batch.interrupted)}"
        self.note += " · 记录已保存"

    def check_running(self, plc, setup, now, is_requested):
        running = self.running
        if not self.at_position(plc, running.position):
            self.hold_for_retest("采集中 PLC 到位、托盘或位置已改变", now)
            return
        if now >= running.deadline:
            self.hold_for_retest("V3.4 测试超过 8.5 s", now)
            return
        if not running.future.done():
            return
        if is_requested is not None and not is_requested():
            return

        outcome = replace(running.future.result(), plc_rpm=plc.rpm)
        identity = RunIdentity(self.batch.model, self.batch.operator, str(self.batch.tray),
                               running.position, batch_id=self.batch.id)
        try:
            source, detail, run_id = self.records.save(identity, outcome, archive=setup.archive)
        except (OSError, sqlite3.Error, ValueError) as exc:
            self.hold_for_retest(f"检测记录保存失败 · {exc}", now)
            self.report("", self.note, Outcome("RET", outcome.attempts))
            return
        self.report(source, detail, replace(outcome, run_id=run_id))
        if outcome.output == "RET":
            self.hold_for_retest(detail or "判定仍需重测", now, automatic=True)
            return
        self.running = None

        # Keep the committed result for reassertion if PLC changes state or a write times out.
        results = {**self.batch.results, running.position: outcome.output}
        self.batch = replace(self.batch, pending=None, results=results)
        actual = self.io.read()
        if is_requested is not None and not is_requested():
            self.stop("已退出自动化 · 本次检测已保存", fault=False)
            return
        if actual.fault:
            self.pause(actual.fault)
            return
        if not self.at_position(actual, running.position):
            self.stop("检测结果已保存，PLC 点位状态已改变，请确认后恢复", fault=True)
            return
        self.io.write("spectrum_ok_word", self.mask)
        if is_requested is not None and not is_requested():
            self.stop("已退出自动化 · 本次检测已保存", fault=False)
            return
        self.command(PC_DONE)
        self.done_at = running.position
        self.note = f"点位 {running.position} 已完成，等待 PLC 确认"

    def at_position(self, plc, position):
        return plc.at_position(self.batch.tray, position)
