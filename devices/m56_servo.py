"""M56 Modbus TCP protocol adapted from the supplied dual-axis demo."""

import time
from dataclasses import dataclass

STO_ALARM = 1 << 17


def words(n):
    if not -2147483647 <= n <= 2147483647:
        raise ValueError("超出32位位置范围")
    return [(n & 0xffffffff) >> 16, n & 65535]


def signed(a, b):
    n = (a << 16) | b
    return n - 4294967296 if n & 0x80000000 else n


@dataclass
class Snapshot:
    ip: int
    ep: int
    ix: int
    sc: int
    al: int
    output: int
    stamp: float

    @property
    def sto(self):
        return bool(self.al & STO_ALARM)

    @property
    def idle(self):
        return not self.sc & ((1 << 4) | (1 << 6))

    @property
    def ready(self):
        return self.al == 0 and not self.sc & 4 and bool(self.sc & 1) and bool(self.sc & 32768)

    def at(self, target):
        return self.ready and self.idle and bool(self.sc & 8) and self.ip == target


def clear_sto_alarm(drive):
    """Called after the operator has confirmed the physical circuit is restored."""
    sample = drive.snapshot()
    if sample.al != STO_ALARM:
        raise ValueError(f'仅支持单一 STO 报警清除，当前 AL={sample.al:08X}，未发送 AX')
    if not sample.idle or sample.sc & 1:
        raise ValueError('需静止且未使能，未发送 AX')
    drive.opcode(0xBA)
    return drive.snapshot()


class StopNotSent(ConnectionError):
    """The pre-write connection check failed, so no stop write was attempted."""


class RealDrive:
    def __init__(self, host):
        from pymodbus.client import ModbusTcpClient
        self.client = ModbusTcpClient(host, port=502, timeout=1, retries=0)

    def read(self, address, count):
        from pymodbus.exceptions import ConnectionException, ModbusIOException

        try:
            if not self.client.connected and not self.client.connect():
                raise ConnectionError("连接失败")
            response = self.client.read_holding_registers(address, count=count, device_id=1)
            self.check_response(response)
            if len(response.registers) != count:
                raise ModbusIOException("响应长度不符")
            return response.registers
        except (OSError, ConnectionException, ModbusIOException):
            # A socket object can still exist after Windows resets the connection.
            self.close()
            raise

    @staticmethod
    def check_response(response):
        from pymodbus.exceptions import ModbusIOException

        if isinstance(response, ModbusIOException):
            raise response
        if response.isError():
            raise ValueError(str(response))

    def write(self, address, values):
        from pymodbus.exceptions import ConnectionException, ModbusIOException

        # Writes are never retried, including when the reply is lost.
        try:
            if not self.client.connected:
                raise ConnectionError("写入前连接无效")
            if len(values) == 1:
                response = self.client.write_register(address, values[0], device_id=1)
            else:
                response = self.client.write_registers(address, values, device_id=1)
            self.check_response(response)
        except (OSError, ConnectionException, ModbusIOException):
            self.close()
            raise

    def close(self):
        self.client.close()

    def verify(self):
        if self.read(288, 2) != [0, 5]:
            raise ValueError("PR不是5，禁止写入")
        if self.read(41, 1)[0] != 761:
            raise ValueError("型号代码不是已核对的761")

    def snapshot(self):
        r = self.read(0, 24)
        return Snapshot(signed(*r[6:8]), signed(*r[10:12]), signed(*r[22:24]),
                        (r[2]<<16)|r[3], (r[0]<<16)|r[1], r[4], time.monotonic())

    def target(self):
        return signed(*self.read(350, 2))

    def prepare(self, target, ac, de, ve):
        payload = words(ac)+words(de)+words(ve)+words(target)
        try:
            self.write(344, payload)
        except Exception:
            self.verify()  # Read-only reconciliation, never replay the write.
        if self.read(344, 8) != payload:
            raise ValueError("运动参数读回不一致")

    def opcode(self, code):
        self.write(124, [code])

    def stop_motion(self):
        if not self.client.connected:
            try:
                self.verify()
                if not self.client.connected:
                    raise ConnectionError('通讯会话不可用')
            except Exception as error:
                self.close()
                raise StopNotSent(str(error)) from error
        self.opcode(0xe2)

    def brake(self, release, closed_releases):
        closed = release == closed_releases
        self.write(124, [0x8b, 0x31, 0x4c if closed else 0x48])


class SimDrive:
    def __init__(self, host='模拟'):
        self.pos = 0
        self.goal = 0
        self.enabled = False
        self.released = False
        self.moving = False
        self.outage_until = 0
        self.fp_count = 0
        self.lose_fp_reply = False

    def verify(self): pass
    def close(self): pass
    def snapshot(self):
        if time.monotonic() < self.outage_until:
            raise ConnectionError("模拟断联")
        if self.moving:
            diff = self.goal-self.pos
            self.pos += max(-100, min(100, diff))
            self.moving = self.pos != self.goal
        sc = 32768 | int(self.enabled) | (16 if self.moving else 8)
        return Snapshot(self.pos, self.pos, 0, sc, 0, int(self.released), time.monotonic())
    def target(self): return self.goal
    def prepare(self, target, ac, de, ve): self.goal = target
    def opcode(self, code):
        if code == 0x9f: self.enabled = True
        elif code == 0x67:
            self.fp_count += 1
            if not self.enabled or not self.released: raise ValueError("模拟轴未准备")
            self.moving = True
            if self.lose_fp_reply:
                self.lose_fp_reply = False
                raise TimeoutError("模拟FP响应丢失")
        elif code == 0xe2: self.moving = False
    def stop_motion(self):
        self.opcode(0xe2)

    def brake(self, release, closed_releases): self.released = release
