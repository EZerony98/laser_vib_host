from __future__ import annotations

import socket
import struct
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional


class FinsError(Exception):
    """Base exception for FINS communication errors."""


class FinsResponseError(FinsError):
    def __init__(self, end_code: int):
        super().__init__(f"FINS response end code: 0x{end_code:04X}")
        self.end_code = end_code


MEMORY_AREA_CODES = {
    ("CIO", "word"): 0xB0,
    ("WR", "word"): 0xB1,
    ("HR", "word"): 0xB2,
    ("AR", "word"): 0xB3,
    ("DM", "word"): 0x82,
    ("EM", "word"): 0xA0,
}


@dataclass
class FinsUdpConfig:
    host: str
    port: int = 9600
    timeout_sec: float = 1.0
    source_network: int = 0
    source_node: int = 10
    source_unit: int = 0
    destination_network: int = 0
    destination_node: int = 1
    destination_unit: int = 0
    service_id: int = 1

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FinsUdpConfig":
        return cls(
            host=str(data.get("host", "192.168.250.1")),
            port=int(data.get("port", 9600)),
            timeout_sec=float(data.get("timeout_sec", 1.0)),
            source_network=int(data.get("source_network", 0)),
            source_node=int(data.get("source_node", 10)),
            source_unit=int(data.get("source_unit", 0)),
            destination_network=int(data.get("destination_network", 0)),
            destination_node=int(data.get("destination_node", 1)),
            destination_unit=int(data.get("destination_unit", 0)),
            service_id=int(data.get("service_id", 1)),
        )


class FinsUdpClient:
    def __init__(self, config: FinsUdpConfig):
        self.config = config
        self.sock: Optional[socket.socket] = None
        self.service_id = config.service_id & 0xFF

    @classmethod
    def from_config(cls, plc_config: Dict[str, Any]) -> "FinsUdpClient":
        return cls(FinsUdpConfig.from_dict(plc_config))

    def __enter__(self) -> "FinsUdpClient":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def connect(self) -> None:
        if self.sock is not None:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.settimeout(self.config.timeout_sec)
            sock.connect((self.config.host, self.config.port))
        except OSError:
            sock.close()
            raise
        self.sock = sock

    def close(self) -> None:
        if self.sock is not None:
            self.sock.close()
            self.sock = None

    def request(self, command: bytes) -> bytes:
        self.connect()
        sid = self._next_service_id()
        frame = self._header(sid) + command
        assert self.sock is not None
        self.sock.send(frame)
        response = self.sock.recv(4096)

        if len(response) < 14:
            raise FinsError(f"FINS response too short: {len(response)} bytes")
        if response[9] != sid:
            raise FinsError(f"FINS service id mismatch: sent {sid}, got {response[9]}")

        if response[10:12] != command[:2]:
            raise FinsError("FINS response command mismatch")
        end_code = int.from_bytes(response[12:14], "big")
        if end_code != 0:
            raise FinsResponseError(end_code)
        return response

    def read_words(self, area: str, address: int, count: int, bit: int = 0) -> List[int]:
        area_code = memory_area_code(area, "word")
        command = bytes([0x01, 0x01, area_code]) + encode_address(address, bit) + count.to_bytes(2, "big")
        response = self.request(command)
        data = response[14:]
        expected = count * 2
        if len(data) < expected:
            raise FinsError(f"FINS word read expected {expected} bytes, got {len(data)}")
        return list(struct.unpack(f">{count}H", data[:expected]))

    def write_words(self, area: str, address: int, values: Iterable[int], bit: int = 0) -> None:
        value_list = [int(value) & 0xFFFF for value in values]
        area_code = memory_area_code(area, "word")
        payload = b"".join(value.to_bytes(2, "big") for value in value_list)
        command = (
            bytes([0x01, 0x02, area_code])
            + encode_address(address, bit)
            + len(value_list).to_bytes(2, "big")
            + payload
        )
        self.request(command)

    def _header(self, service_id: int) -> bytes:
        return bytes(
            [
                0x80,
                0x00,
                0x02,
                self.config.destination_network & 0xFF,
                self.config.destination_node & 0xFF,
                self.config.destination_unit & 0xFF,
                self.config.source_network & 0xFF,
                self.config.source_node & 0xFF,
                self.config.source_unit & 0xFF,
                service_id & 0xFF,
            ]
        )

    def _next_service_id(self) -> int:
        sid = self.service_id & 0xFF
        self.service_id = (self.service_id + 1) & 0xFF
        if self.service_id == 0:
            self.service_id = 1
        return sid


def memory_area_code(area: str, data_type: str = "word") -> int:
    key = (area.upper(), data_type.lower())
    if key not in MEMORY_AREA_CODES:
        raise FinsError(f"Unsupported FINS memory area: {area}/{data_type}")
    return MEMORY_AREA_CODES[key]


def encode_address(address: int, bit: int = 0) -> bytes:
    if not 0 <= int(address) <= 0xFFFF:
        raise ValueError("FINS address must be between 0 and 65535")
    if not 0 <= int(bit) <= 15:
        raise ValueError("FINS bit must be between 0 and 15")
    return int(address).to_bytes(2, "big") + bytes([int(bit)])
