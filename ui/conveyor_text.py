"""Display conveyor simulations in English without changing controller events or YAML."""
import re

from ui.workflow_text import english, signal, text


_LABELS = {
    "NG 气吹": "Air reject", "启动按钮": "Start", "停止按钮": "Stop",
    "安全许可": "Safety ready", "下门关闭": "Lower door closed", "上门关闭": "Upper door closed",
    "皮带运行": "Conveyor running", "皮带停止": "Conveyor stopped",
    "红灯": "Red light", "绿灯": "Green light", "蓝灯": "Blue light",
    "蓝色按钮灯": "Blue button light", "红色按钮灯": "Red button light", "绿色按钮灯": "Green button light",
    "蜂鸣器": "Buzzer", "控制器管理": "Controller", "虚拟输入": "Virtual input", "仅模拟": "Simulation only",
    "备用": "Spare", "可添加确认点": "Checkpoint available", "未使用": "Unused",
    "正常 · 良品放行": "OK · Pass", "正常 · NG 气吹": "NG · Air reject",
    "连续两件 · 结果逆序": "Two parts · Results reversed", "停带等待后恢复": "Pause and resume",
    "进料漏记 · 剔除位触发": "Missed infeed", "剔除位无信号": "No reject signal",
    "检测结果超时": "Result timeout", "良品口无信号": "No OK exit signal",
    "NG 后良品口触发": "NG at OK outlet", "废料口无信号": "No reject exit signal",
    "前件 NG · 后件 OK 窗口重叠": "NG / OK overlap", "堵料光电持续有效": "Jam sensor held",
    "模拟启动按钮，安全和门信号就绪": "Simulate start. Safety and door signals ready",
    "等待良品口防错窗口结束": "Wait for the OK outlet guard window to close",
    "模拟出口信号缺失": "Simulate missing outlet signal",
    "防错窗口内未收到良品口信号，未要求废料口逐件确认":
        "No OK exit during the guard window. Individual reject confirmation disabled",
    "第 1 件 NG，良品口防错窗口尚未结束": "Part 1 NG. OK outlet guard window still open",
    "第 2 件 OK，等待良品口确认": "Part 2 OK. Wait for OK exit",
    "模拟剔除位未触发": "Simulate missing reject signal",
    "第 1 件已到剔除位，停带等待结果": "Part 1 at reject station. Stop belt and wait for result",
    "第 1 件放行，等待良品口确认": "Part 1 released. Wait for OK exit",
    "第 1 件 NG，安排气吹": "Part 1 NG. Schedule air pulse",
    "第 2 件 NG，安排气吹": "Part 2 NG. Schedule air pulse",
    "控制器报警": "Controller alarm", "到位信号触发时没有对应的待确认物料": "Unexpected checkpoint signal",
    "控制器要求清线，消音不会解除故障。": "Clear the line. Muting the buzzer does not clear the fault.",
    "剔除位有信号，队列里没有对应产品": "Reject signal with no queued part",
    "对照进料和剔除位的触发次数，查进料漏记、剔除位重复触发或线内残留件。":
        "Compare infeed and reject counts. Check for missed entries, duplicate triggers or leftover parts.",
    "已拍照，未等到剔除位信号": "No reject signal after capture",
    "确认产品是否到达剔除位。未到达时核对输送和卡料情况。":
        "Did the part reach the reject station? If not, check belt travel and jams.",
    "若已到达，对照光电指示灯、板卡输入和程序有效电平，检查信号是否漏记。":
        "If it arrived, compare the sensor LED, board input and configured polarity for a missed signal.",
    "产品已到剔除位，停带等待视觉结果超时": "Result timed out with belt stopped",
    "剔除位信号已收到。按件号核对相机取图、算法耗时和结果回传记录。":
        "Reject signal received. Check capture, processing time and result logs for this part.",
    "良品放行后未收到出口确认": "No exit confirmation after release",
    "核对物料去向，检查良品口光电是否被遮挡，核对出口触发时间窗。":
        "Check the part path, OK sensor obstruction and exit timing window.",
    "吹气后未收到废料口确认": "No reject exit after air pulse",
    "确认是否启用了逐件确认，核对废料去向、废料口光电及输入记录。":
        "Check per-part confirmation, reject path, outlet sensor and input log.",
    "不良品防错时间内触发了良品口": "OK exit during NG guard window",
    "核实前后两件的实际去向，检查相邻产品的出口时间窗是否重叠。":
        "Trace both parts and check whether their exit windows overlap.",
    "对照气吹输出记录与实际剔除情况，单凭出口信号不能判定气阀失效。":
        "Compare air output logs with actual rejection. The exit signal alone cannot prove a valve failure.",
    "光电持续有效，疑似堵料": "Sensor held active. Possible jam",
    "查看对应位置是否有积料。没有积料时核对光电指示、遮挡及输入极性。":
        "Check for accumulated parts. If clear, check the sensor LED, obstructions and input polarity.",
}


def label(value):
    if not english():
        return value
    if match := re.fullmatch(r"中间光电(\d+)", value):
        return "Sensor " + match[1]
    return _LABELS.get(value, signal(value))


def scenario(flow, key, title):
    if english() and key.startswith("miss/"):
        station = flow.stations[key[5:]]
        return f"{station.port} · {label(station.label)} missing"
    return label(title)


def trace(line):
    if not english():
        return line
    clock, sep, entry = line.partition(" ms   ")
    if not sep:
        return line
    display = label(entry)
    if match := re.fullmatch(r"(DI\d+)  (.+)  ([01]→[01])  (.+)", entry):
        display = f"{match[1]}  {label(match[2])}  {match[3]}  {text(match[4])}"
    elif match := re.fullmatch(r"(DO\d+)  (.+)", entry):
        name = match[2]
        if name.endswith(("开启", "关闭")):
            display = f"{match[1]}  {label(name[:-2])} {'on' if name.endswith('开启') else 'off'}"
        else:
            display = f"{match[1]}  {label(name)}"
    elif match := re.fullmatch(r"第 (\d+) 件入队，提交模拟拍照检测", entry):
        display = f"Part {match[1]} queued. Simulate capture and inspection"
    elif match := re.fullmatch(r"第 (\d+) 件检测返回 (.+)", entry):
        display = f"Part {match[1]} result  {match[2]}"
    elif match := re.fullmatch(r"模拟 (DI\d+) 未触发，等待 (\d+) ms", entry):
        display = f"Simulate missing {match[1]}. Wait {match[2]} ms"
    elif match := re.fullmatch(r"完成 (\d+) 件，待确认 0 件", entry):
        display = f"Completed {match[1]} · Pending 0"
    elif entry.startswith("报警  "):
        display = "Alarm  " + entry[4:]
    return clock + sep + display


def alarm_title(title):
    if not english():
        return title
    prefix, sep, message = title.partition(" · ")
    if not sep:
        return label(title)
    port, _, name = prefix.partition(" ")
    desc = label(message)
    if match := re.fullmatch(r"第 (\d+) 件从上一点运行超过 (\d+) ms，未收到确认", message):
        desc = f"Part {match[1]} not confirmed within {match[2]} ms of the previous point"
    elif match := re.fullmatch(r"第 (\d+) 件已到下一工位，前一个确认信号缺失", message):
        desc = f"Part {match[1]} reached the next station without the previous confirmation"
    return f"{port} {label(name)} · {desc}"


def _diagnostic_line(line):
    if match := re.fullmatch(r"(\d+\. )(.+)", line):
        # Match a built-in guide verbatim. Never replace site-specific instructions.
        return match[1] + _LABELS.get(match[2], text(match[2]))
    if match := re.fullmatch(r"(.+)（([高低])有效）  当前模拟输入 ([01])（(有效|无效)）", line):
        expected = {"已收到触发": "Trigger received", "预期变为有效": "Expected active edge",
                    "预期变为无效": "Expected inactive edge", "预期持续有效": "Expected sustained signal"}.get(
                        match[1], match[1])
        return (f"{expected} (active {text(match[2]).lower()})  "
                f"Simulated input {match[3]} ({text(match[4]).lower()})")
    for prefix, display in (
        ("进料至剔除位累计开带 ", "Belt run time from infeed to reject"),
        ("剔除位停带等待 ", "Belt stopped at reject station"),
        ("放行后累计开带 ", "Belt run time after release"),
        ("分流后累计开带 ", "Belt run time after diversion"),
        ("持续有效 ", "Active for"),
    ):
        if line.startswith(prefix):
            return display + "  " + line[len(prefix):].replace(" 秒", " s")
    return label(line)


def alarm_details(details):
    return "\n".join(_diagnostic_line(line) for line in details.split("\n")) if english() else details
