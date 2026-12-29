"""Presentation strings for the modal YAML editors.

Only UI labels go through this catalog. Never pass an editor buffer, file path,
a user-entered name or a saved product value through a translator.
"""
from __future__ import annotations

import re

from ui.i18n import LANG_EN, language_code


def english():
    return language_code() == LANG_EN


def choose(zh, en):
    return en if english() else zh


_LABELS = {
    "检测流程（YAML）": "Inspection workflow (YAML)",
    " · 离线演示": " · Offline demo",
    "检测流程": "Inspection workflow",
    "离线预演": "Offline preview",
    "手工线检测": "Manual Inspection",
    "双轴定位检测": "Dual-Axis Inspection",
    "皮带线检测（离线）": "Conveyor (Offline)",
    "视觉与设备联动": "Vision & I/O",
    "设备动作控制": "Device Control",
    "I/O 点位定义": "I/O Mapping",
    "按当前产品生成": "Generate from product",
    "读取已启用": "Load active",
    "导入 YAML": "Import YAML",
    "另存为": "Save as",
    "执行顺序": "Sequence",
    "模拟 OK": "Simulate OK",
    "模拟 NG": "Simulate NG",
    "模拟输入": "Simulated input",
    "有效": "Active",
    "无效": "Inactive",
    "重置": "Reset",
    "单步": "Step",
    "自动预演": "Play",
    "暂停": "Pause",
    "预演完成": "Preview complete",
    "恢复原流程": "Restore original",
    "仅读取示例和本地文件。预演不会访问相机、I/O、轴或生产记录。":
        "Preview only. No camera, I/O, motion or production records.",
    "校验流程": "Validate",
    "启用到当前产品": "Apply to product",
    "关闭": "Close",
    "独立演示   /   不写入产品配置": "Demo   /   Product unchanged",
    "已启用纯 I/O": "I/O only",
    "已启用 YAML": "YAML active",
    "使用原流程": "Original workflow",
    "正在校验…": "Validating…",
    "未保存的草稿": "Unsaved draft",
    "放弃刚才编辑的内容？": "Discard your changes?",
    "已启用的流程": "Active workflow",
    "未启用的草稿": "Inactive draft",
    "当前产品草稿": "Product draft",
    "双轴定位检测 · 示例": "Dual-axis example",
    "手工线检测 · 示例": "Manual inspection example",
    "皮带线检测（离线） · 气吹剔除": "Conveyor · Air reject",
    "视觉与设备联动 · 等待到位与结果反馈": "Vision & I/O · Part and result signals",
    "设备动作控制 · 脚踏试灯": "Device control · Pedal light test",
    "皮带线草稿尚未通过校验。请修正后再查看点位表。": "Fix conveyor errors before opening I/O Mapping.",
    "导入流程草稿": "Import workflow",
    " · 已添加脚踏触发": " · Pedal trigger added",
    "皮带线测试草稿.yaml": "conveyor-draft.yaml",
    "检测流程草稿.yaml": "workflow-draft.yaml",
    "另存草稿": "Save draft",
    "请将 .yaml 草稿保存到产品和默认配置目录之外，例如桌面。":
        "Save the YAML file outside product and default configuration folders.",
    "皮带线仅离线测试，不修改当前产品。": "Offline only. Product unchanged.",
    "预演不操作设备。纯 I/O 在运行界面等待触发。": "Preview only. I/O triggers on the Run screen.",
    "纯 I/O · 执行顺序": "I/O sequence",
    "格式校验通过。修改通道顺序或信号时长后，右侧会自动更新。":
        "Valid format. The preview updates when channels or timing change.",
    "纯 I/O 预演。每次触发只执行一轮，不拍照、不移动轴。":
        "One I/O cycle per trigger. No capture or axis motion.",
    "示例映射校验通过。切换模拟输入可查看条件分支和超时处理。":
        "Example mapping valid. Toggle inputs to test branches and timeouts.",
    "仅显示步骤，示例映射校验未通过。": "Preview only. Example mapping failed. ",
    "轴为模拟模式，正式检测仍会使用相机和 I/O。":
        "Axes are simulated. Production uses real cameras and I/O.",
    "正式运行时还会检查设备就绪状态。": "Device readiness is checked again at runtime.",
    "产品配置校验通过。": "Product configuration valid. ",
    "仅可预演示例，无法启用。": "Preview only. Cannot apply. ",
    " 请核对「I/O 点位定义」，或载入「设备动作控制」。": " Check I/O Mapping or load Device Control.",
    "示例顺序": "Example sequence",
    "启用 YAML 检测流程": "Enable YAML workflow",
    "启用纯 I/O 流程": "Enable I/O-only workflow",
    "无法读取产品流程": "Cannot load product workflow",
    "流程已保存，监听未启动": "Workflow saved. Trigger listener did not start.",
    "皮带线模拟点位表": "Conveyor I/O (simulated)",
    "本机 I/O 映射": "Station I/O mapping",
    "示例 I/O 映射": "Example I/O mapping",
    "仅用于皮带线离线测试。DI11 至 DI15 为虚拟点位，不代表现场接线。":
        "Offline only. DI11–DI15 are virtual inputs, not physical terminals.",
    "输出可填映射名称或点位编号（如 DO0）。有效电平沿用映射。":
        "Specify an output by name or number (e.g. DO0). Polarity follows the mapping.",
    "点位": "Port", "映射名称": "Mapping key", "面板标注": "Panel label",
    "有效电平": "Active level", "流程用途": "Use", "高": "High", "低": "Low",
    "输入": "Input", "输出": "Output", "仅独立试灯": "Light test only",
    "系统管理": "System", "试灯": "Light test", "拍照打光": "Capture lighting",
    "I/O 测试流程（YAML）": "I/O test sequence (YAML)",
    "I/O 测试流程": "I/O test sequence",
    "待运行": "Ready", "离线模拟": "Offline simulation",
    "独立运行一次   /   不拍照、不移动轴、不写入产品": "Single cycle   /   No capture, motion or product changes",
    "试灯示例": "Light test", "输入联动示例": "Input & light test",
    "点位表": "I/O Mapping", "本次测试点位": "Test ports",
    "模拟输入 / 输出": "Simulation / state", "执行日志": "Execution log",
    "模拟运行按设定时长执行，可随时切换模拟输入。": "Uses configured timing. Toggle inputs during simulation.",
    "模拟运行": "Simulate", "实机运行一次": "Run once on hardware", "停止": "Stop",
    "未保存的测试": "Unsaved test", "导入测试": "Import test", "保存测试": "Save test",
    "试灯.yaml": "light-test.yaml", "模拟有效": "Set active",
    "校验通过。模拟运行不会写入设备。": "Valid. Simulation does not write to hardware.",
    " 本次包含三色灯，仅限独立试灯，已开启的输出不能直接接管。":
        " Tower lights are test-only. Active outputs cannot be taken over.",
    "  实机测试请先在数字输入 / 输出调试中打开 I/O。":
        " Open I/O in digital I/O debug before testing hardware.",
    "I/O 实机测试": "Hardware I/O test", "确认实机测试": "Confirm hardware test",
    "实机运行中": "Running on hardware", "模拟运行中": "Simulating",
    "使用真实输入和输出，停止后等待输出关闭。": "Live I/O. When stopping, wait for outputs to turn off.",
    "模拟运行中，可切换模拟输入。": "Simulation running. You can toggle inputs.",
    "读取实机": "Live input", "●  已开启": "●  On", "○  已关闭": "○  Off",
    "正在停止并关闭本次开启的输出…": "Stopping and turning off outputs used by this test…",
    "实机完成": "Hardware test complete", "实机中止": "Hardware test stopped",
    "模拟完成": "Simulation complete", "模拟中止": "Simulation stopped",
    "添加到位确认点 · 仅模拟": "Add checkpoint · Simulation only",
    "拍照后 → 剔除位前（所有产品）": "Camera → reject station (all parts)",
    "分流后 → 良品出口前（仅良品）": "Diverter → OK outlet (OK parts)",
    "确认产品是否经过该处，再对照光电指示灯和板卡输入。":
        "Check part travel, sensor LED and board input.",
    "输入点位": "Input port", "名称": "Name", "安装位置": "Location",
    "触发方式": "Trigger", "从上一点运行超时": "Travel timeout", "排查提示": "Checks",
    "添加到草稿": "Add to draft", "取消": "Cancel",
    "添加点位": "Add point", "定位 YAML": "Find in YAML", "模拟场景": "Scenario",
    "皮带线校验通过。仅模拟信号和检测结果，可另存草稿，不启用到生产产品。":
        "Conveyor valid. Simulated signals and results only. Save as a draft, not for production.",
}

# Workflow syntax stays in its original language. These labels also provide
# field hints in the editor without changing any byte in the document.
FIELDS = {
    "格式版本": "Format version", "设备": "Device", "名称": "Name", "类型": "Type",
    "普通工位": "Manual station", "双轴工位": "Dual-axis station", "皮带工位": "Conveyor station",
    "IO映射": "I/O mapping", "轴参数": "Axis settings", "皮带参数": "Conveyor settings",
    "运行": "Run", "触发模式": "Trigger mode", "通道顺序": "Channel order",
    "触发": "Trigger", "信号": "Signal", "方式": "Edge", "信号别名": "Signal aliases",
    "上升沿": "Rising edge", "下降沿": "Falling edge", "检测流程": "Inspection sequence",
    "拍照检测": "Capture and inspect", "汇总结果": "Overall result", "保存记录": "Save record",
    "双轴准备": "Prepare both axes", "遍历通道": "For each channel",
    "当前产品启用通道": "Enabled product channels", "当前通道": "Current channel",
    "移动到示教点": "Move to taught position", "等待定位完成": "Wait for position",
    "按通道方案拍照检测": "Capture and inspect by channel",
    "按产品配置返回避让点": "Return to product park position",
    "结果处理": "Result handling", "绿灯闪烁": "Flash green light", "红灯闪烁": "Flash red light",
    "蜂鸣器鸣响": "Sound buzzer", "跟随设备": "Device setting",
    "等待NG入盒确认": "Wait for NG bin confirmation", "按配置执行NG锁定": "Apply configured NG lock",
    "流程": "Sequence", "测试流程": "Test sequence", "延时": "Delay", "信号定义": "Signal definitions",
    "开启": "Turn on", "关闭": "Turn off", "输出开启": "Turn on", "输出关闭": "Turn off",
    "输出脉冲": "Pulse", "时长": "Duration (ms)", "等待输入": "Wait for input",
    "输入判断": "Check input", "状态": "State", "有效": "Active", "无效": "Inactive",
    "超时": "Timeout (ms)", "成立": "True", "否则": "Else", "执行": "Action",
    "变为有效": "Becomes active", "变为无效": "Becomes inactive", "持续有效": "Stays active",
    "拍照入队": "Capture and queue", "按结果分流": "Route by result", "良品出口确认": "Confirm OK exit",
    "废料出口检测": "Check reject exit", "堵料报警": "Jam alarm", "到位确认": "Confirm arrival",
    "超时毫秒": "Timeout (ms)", "放行": "Pass", "气吹剔除": "Air reject", "验证": "Verification",
    "逐件确认": "Confirm each part", "异常处理": "Fault handling", "提示": "Message", "排查": "Checks",
    "顶层": "Root", "双轴循环": "Axis loop", "纯 I/O 流程": "I/O-only workflow", "设备名称": "Device name",
}

_NAMES = {
    "脚踏开关": "Foot pedal", "脚踏触发": "Foot trigger", "测试灯": "Test light", "一号灯": "Light 1",
    "二号灯": "Light 2", "工件到位": "Part present", "需要反馈": "Feedback requested",
    "结果反馈": "Result feedback", "开始信号": "Start signal", "废品信号": "Reject signal",
    "预留输入1": "Spare input 1", "预留输入2": "Spare input 2",
    "预留输出1": "Spare output 1", "预留输出2": "Spare output 2",
    "试灯两次": "Two light pulses", "等待输入后试灯": "Input-triggered light test",
    "进料光电": "Infeed sensor", "剔除位光电": "Reject sensor", "良品口光电": "OK outlet sensor",
    "废料口光电": "Reject outlet sensor", "堵料光电": "Jam sensor", "剔除气阀": "Air valve",
    **{f"相机{i}光源": f"Camera {i} light" for i in range(1, 5)},
}


def text(value):
    if not english():
        return value
    return _LABELS.get(value, FIELDS.get(value, value))


def signal(value):
    """Only built-in example names have English equivalents."""
    return _NAMES.get(value, value) if english() else value


def ports(plan):
    if not english():
        return "\n".join(plan.ports())
    return "\n".join(f"{direction}{cfg.channel}   {cfg.name}   active {'high' if cfg.active_high else 'low'}"
                     for direction, signals in (("DI", plan.inputs), ("DO", plan.outputs)) for cfg in signals)


_STEPS = {
    "脚踏信号上升沿": "Foot pedal rising edge",
    "面板启动后等待检测触发": "Start at panel, then wait for trigger",
    "绿钮或脚踏触发单件": "Green button or pedal triggers one part",
    "按产品配置返回避让点（启用时）": "Return to park position if enabled",
    "蜂鸣器  本机关闭": "Buzzer disabled on this station",
    "等待超时，停止本轮并关闭流程输出": "Timed out. Stop the cycle and turn off its outputs.",
    "按通道方案打光": "Channel lighting", "光源已开启": "Light already on",
    "开启": "On", "关闭": "Off", "收尾关闭": "Turn off at end",
}


def step_text(line):
    """Render a preview or I/O log entry. Signal identifiers never drive logic here."""
    if not english():
        return line
    if line in _STEPS:
        return _STEPS[line]
    if line in FIELDS:
        return FIELDS[line]
    if line.startswith("汇总结果  ·  "):
        return "Overall result  ·  " + line.split("·", 1)[1].strip()
    if line.startswith("返回避让点  "):
        return "Return to park  " + line.split("  ", 1)[1]
    if line.startswith("等待触发  "):
        return "Wait for trigger  " + step_text(line.removeprefix("等待触发  "))
    if line.startswith("收尾关闭 "):
        return "Turn off at end  " + line.removeprefix("收尾关闭 ").strip()
    match = re.fullmatch(r"(cam[1-4])  (.+)", line)
    if match:
        role, action = match.groups()
        if action.endswith("、拍照检测"):
            route = action.removesuffix("、拍照检测")
            physical = re.fullmatch(r"物理 (.+) · 光源 (.+)", route)
            desc = (f"Physical {physical[1]} · light {physical[2]}" if physical else _STEPS.get(route, route))
            return f"{role}  {desc}, capture and inspect"
        for key in ("移动到示教点", "等待定位完成"):
            if action.startswith(key):
                return f"{role}  {FIELDS[key]}{action[len(key):]}"
    match = re.fullmatch(r"(.+)  (上升沿|下降沿)", line)
    if match:
        return f"{signal(match[1])}  {text(match[2])}"
    match = re.fullmatch(r"(.+?)\s+→\s+(开启|关闭|有效|无效|成立|否则)", line)
    if match:
        return f"{step_text(match[1])} → {_STEPS.get(match[2], text(match[2]))}"
    match = re.fullmatch(r"(等待输入|输入判断)  (.+) (有效|无效)(?:  超时 (\d+) ms)?", line)
    if match:
        timeout = f"  Timeout {match[4]} ms" if match[4] else ""
        return f"{text(match[1])}  {signal(match[2])} = {text(match[3])}{timeout}"
    match = re.fullmatch(r"(输出开启|输出关闭|输出脉冲|延时|绿灯闪烁|红灯闪烁|蜂鸣器鸣响)  (.+?)(  \d+ ms)?", line)
    if match:
        value = text(match[2]) if match[2] == "跟随设备" else signal(match[2])
        return f"{text(match[1])}  {value}{match[3] or ''}"
    return line
