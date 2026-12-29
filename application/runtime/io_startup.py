"""Report board startup attempts without touching the device or retrying commands."""
from __future__ import annotations

import os
import time
from datetime import datetime
from itertools import count

from common.app_paths import packaged_embedding_test_root
from common.runtime_camera_logging import record_runtime_camera_message, runtime_camera_log_path
from devices.nkio_errors import (
    NKIO_EBUSY, NKIO_EINUSED, NKIO_EIO, NKIO_ETIMEOUT, NKIO_EDEVERR, NKIO_EINVAL, NKIO_EFILE,
    NkioError, nkio_error_name,
)

_attempts = count(1)
_HINTS = {
    NKIO_EBUSY: "板卡忙。查看是否有另一份程序或厂商调试工具正在访问板卡。",
    NKIO_EINUSED: "板卡被占用。检查任务管理器里的 LC System 和厂商调试工具。",
    NKIO_EIO: "板卡读写异常。核对工控机型号与所选 INI，查看同一时刻的 Windows 系统日志和驱动加载记录。",
    NKIO_ETIMEOUT: "通信超时。记录是否刚开机，比较首次启动与稍后重试的结果。",
    NKIO_EDEVERR: "设备返回异常。核对板卡型号、设备识别状态和驱动记录。",
    NKIO_EINVAL: "参数无效。核对板卡型号、SDK 和配置文件是否配套。",
    NKIO_EFILE: "配置文件访问异常。检查 INI 文件路径和读取权限。",
}
_STAGE_HINTS = {
    "运行组件": "查看组件导入错误，核对安装包是否完整。",
    "点位映射": "核对设备接线类型和本机 I/O 映射文件。",
    "板卡配置": "检查 NKDIOLC_SDK 下的 select.ini 和所选机型的 nkio_config.ini。",
    "加载 DLL": "核对 NKIOLIBx64.dll 和配套依赖是否齐全，查看 Windows 加载错误。",
    "双轴输出初始化": "核对双轴输出映射和板卡写入错误。输出状态待确认。",
    "双轴面板": "检查面板启动异常，确认双轴输入监听是否建立。",
}


class IoStartup:
    def __init__(self, profile, source):
        self.profile = profile
        self.source = source
        self.started = time.monotonic()
        self.when = datetime.now().isoformat(sep=" ", timespec="milliseconds")
        self.attempt = f"{os.getpid()}-{next(_attempts)}"
        self.stage = "运行组件"
        self.mapping = None
        self.ini = None
        self.dll = None
        try:
            self.version = (packaged_embedding_test_root(__file__) / "VERSION").read_text(
                encoding="utf-8-sig").strip()
        except (OSError, UnicodeError):
            self.version = "unknown"

    def record(self, status, error=None):
        elapsed = round((time.monotonic() - self.started) * 1000)
        context = (f"[IO-init] id={self.attempt} status={status} version={self.version} "
                   f"source={self.source} profile={self.profile} stage={self.stage} elapsed_ms={elapsed} "
                   f"mapping={self.mapping or '-'} ini={self.ini or '-'} dll={self.dll or '-'}")
        if error is not None:
            context += f" error={type(error).__name__} {error}"
            for note in getattr(error, "__notes__", ()):
                context += f" {note}"
        record_runtime_camera_message(context, force=True)

    def failure(self, exc):
        hint = _STAGE_HINTS.get(self.stage, "检查板卡驱动和对应型号的配置文件。")
        summary = "I/O 初始化失败"
        if isinstance(exc, NkioError):
            if exc.operation == "NKDIO_PollingReadDoWord" and self.stage == "板卡初始化":
                self.stage = "首次读取输出"
            summary += f"  {nkio_error_name(exc.code)}（{exc.code}）"
            hint = _HINTS.get(exc.code, hint)
        self.record("failed", exc)
        return (f"{summary} · {self.stage}\n{hint}\n\n"
                f"时间  {self.when}    版本  {self.version}    编号  {self.attempt}\n"
                f"来源  {self.source}    接线  {self.profile}\n"
                f"点位  {self.mapping or '未读取'}\n配置  {self.ini or '未找到'}\n"
                f"DLL  {self.dll or '未加载'}\n原始错误  {exc}\n"
                f"日志  {runtime_camera_log_path()}   搜索 [IO-init]")
