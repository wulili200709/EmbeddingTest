"""M56 Modbus TCP protocol adapted from the supplied dual-axis demo."""

import time
from dataclasses import dataclass

STO_ALARM = 1 << 17
OVERLOAD_ALARM = 1 << 13
MOTION_ALARM = 1 << 29
STO_MOTION_ALARM = STO_ALARM | MOTION_ALARM
MOTION_ALARM_DETAILS = {
    1 << 24: "电机堵转保护",
    1 << 25: "电机防撞保护",
    (1 << 24) | (1 << 25): "电机堵转及防撞保护",
}
ALARM_RESET = 0xBA

# M56S Modbus V1.5 pp. 119, 121. Main alarms are a bitmap, not an enum.
# Reserved bits deliberately have no name. Decoding grants no reset permission.
_ALARMS = {
    0: "位置误差超限", 1: "反向限位", 2: "正向限位", 3: "过温",
    4: "内部错误", 5: "电源电压超范围", 7: "驱动器过流",
    9: "电机编码器未连接", 10: "通讯异常", 12: "泄放失败", 13: "电机重载保护",
    15: "非常规启动报警", 16: "主回路电源输入缺相", 17: "STO 安全转矩禁止",
    19: "电机速度超限", 20: "驱动器欠压", 21: "紧急停止", 22: "第二编码器未连接",
    23: "全闭环混合偏差超限", 24: "绝对值编码器电池欠压", 25: "绝对位置丢失",
    26: "绝对位置溢出", 27: "RS485 或 CANopen 总线通讯中断",
    28: "绝对值编码器多圈错误", 29: "电机动作异常保护",
    30: "EtherCAT 通讯错误", 31: "回原点参数配置错误",
}
_AUXILIARY = {
    3: {5: "处理器过温", 6: "功率模块过温", 7: "电机过温"},
    4: {8: "参数读取失败", 9: "内部电压错误", 12: "FPGA 错误", 13: "参数保存失败",
        14: "电机编码器通讯错误"},
    5: {15: "驱动器过压", 16: "驱动器低压"},
    7: {2: "低端过流", 3: "高端过流", 4: "读数过流"},
    15: {17: "调用的 Q 程序段为空", 18: "未使能时收到运转命令", 19: "I/O 信号功能复用"},
    29: {24: MOTION_ALARM_DETAILS[1 << 24], 25: MOTION_ALARM_DETAILS[1 << 25]},
}
ALARM_WITH_DETAIL = sum(1 << bit for bit in _AUXILIARY)
KNOWN_ALARMS = sum(1 << bit for bit in _ALARMS)


def validate_alarm_codes(al, detail):
    """Require a known main code and an unambiguous motion protection cause."""
    if not al or al & ~KNOWN_ALARMS:
        raise ValueError(f"主报警码未识别，AL={al:08X}，请在 Luna 核对")
    if al & MOTION_ALARM:
        allowed = sum(1 << n for bit, fields in _AUXILIARY.items() if al & (1 << bit) for n in fields)
        if detail is None:
            raise ValueError("未取得电机动作异常辅码，请在 Luna 核对")
        if not detail & (3 << 24) or detail & ~allowed:
            raise ValueError(f"无法确认堵转或防撞保护，辅码={detail:08X}，请在 Luna 核对")


def alarm_text(al, detail=None):
    reasons = []
    for bit in range(32):
        if not al & (1 << bit):
            continue
        specific = [name for n, name in _AUXILIARY.get(bit, {}).items()
                    if detail is not None and detail & (1 << n)]
        reasons.extend(specific or [_ALARMS.get(bit, f"未定义报警位 {bit}")])
    return " + ".join(reasons)


def alarm_hint(al, detail=None):
    if al & MOTION_ALARM:
        if detail is not None and detail & (1 << 25) and not detail & (1 << 24):
            return "请停机核查行程干涉、碰撞和负载突变"
        if detail is not None and detail & (1 << 24) and not detail & (1 << 25):
            return "请停机核查机构卡阻、抱闸释放和实际负载"
        return "请停机核查卡阻、碰撞、抱闸和负载，在 Luna 核对报警历史"
    if al & OVERLOAD_ALARM:
        return "请停机核查负载、加减速和抱闸释放情况"
    if al == STO_ALARM:
        return "请先确认安全回路和机构保持状态"
    return "请在 Luna 核对报警历史并排除原因"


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
    # Diagnostic UI only. Never used for deciding whether to send a command.
    alarm_aux: int | None = None

    @property
    def alarm_reason(self):
        if self.al:
            return alarm_text(self.al, self.alarm_aux)
        if self.sc & 4:
            return "驱动器故障，未返回主报警码"
        if self.sc & (1 << 9):
            return "驱动器警告，未返回主报警码"
        return ""

    @property
    def state_text(self):
        states = ["已使能" if self.sc & 1 else "未使能",
                  "伺服就绪" if self.sc & 32768 else "伺服未就绪",
                  "静止" if self.idle else "运动中"]
        if self.sc & 4:
            states.append("故障")
        if self.sc & (1 << 9):
            states.append("警告")
        return " · ".join(states)

    @property
    def codes(self):
        aux = "" if self.alarm_aux is None else f" 辅码={self.alarm_aux:08X}"
        return f"AL={self.al:08X} SC={self.sc:08X}{aux}"

    @property
    def sto(self):
        return bool(self.al & STO_ALARM)

    @property
    def idle(self):
        return not self.sc & ((1 << 4) | (1 << 6))

    @property
    def stopped_for_reset(self):
        # Exclude jogging, homing and Q program execution even before motion starts.
        return self.idle and not self.sc & ((1 << 5) | (1 << 10) | (1 << 14))

    @property
    def ready(self):
        return self.al == 0 and not self.sc & 4 and bool(self.sc & 1) and bool(self.sc & 32768)

    def at(self, target):
        return self.ready and self.idle and bool(self.sc & 8) and self.ip == target


class NoAlarmToClear(ValueError):
    """The fresh drive reading has no alarm, so no reset was sent."""


def clear_sto_alarm(drive, *, guard=None):
    """Called after the operator has confirmed the physical circuit is restored."""
    sample = drive.snapshot()
    if sample.al == 0:
        raise NoAlarmToClear("当前无报警，无需清除。")
    if sample.al != STO_ALARM:
        raise ValueError(f'{sample.alarm_reason}，仅支持单一 STO 报警清除，{sample.codes}，未发送 AX')
    if not sample.idle or sample.sc & 1:
        raise ValueError('需静止且未使能，未发送 AX')
    if guard:
        guard()
    drive.opcode(ALARM_RESET)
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

    def alarm_detail(self):
        # M56S Modbus 40067..40068. Read only on a manual diagnostic request.
        high, low = self.read(66, 2)
        return (high << 16) | low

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
