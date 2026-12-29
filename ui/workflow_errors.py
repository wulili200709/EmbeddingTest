"""English rendering of diagnostics at the UI boundary.

The validators, audit trail and production controller retain their original
messages. Preserve unrecognized device errors, paths and user values verbatim.
"""
import re

from ui.workflow_text import FIELDS, english, signal


_MESSAGES = {
    "流程文件不能超过 64 KB": "Workflow exceeds 64 KB.",
    "缺少 PyYAML，请按 requirements.txt 安装依赖": "Install PyYAML from requirements.txt.",
    "流程层级或条目过多": "Too many workflow entries or nesting levels.",
    "仅支持格式版本 1": "Only format version 1 is supported.",
    "产品或流程已在外部更改，请重新打开流程窗口": "Product or workflow changed externally. Reopen the editor.",
    "当前产品已变化，请重新打开窗口": "Product changed. Reopen the editor.",
    "点位已变化，请重新确认": "I/O assignments changed. Confirm again.",
    "当前产品没有有效且不重复的检测通道": "Select unique, valid inspection channels for this product.",
    "采集方案与流程通道不一致": "Capture plan and workflow channels do not match.",
    "信号别名应为名称到映射键的字典": "Signal aliases must map names to I/O keys.",
    "双轴工位的纯 I/O 流程仅支持脚踏开关上升沿": "Dual-axis I/O-only mode requires a rising pedal edge.",
    "设备接线类型无效": "Invalid wiring profile.",
    "独立测试文件须包含格式版本 1、名称、测试流程，可选信号别名":
        "Test files require version 1, a name and a test sequence. Signal aliases are optional.",
    "流程名称应为 1 到 60 个可显示字符": "Use 1–60 printable characters for the workflow name.",
    "触发方式应为上升沿或下降沿": "Choose a rising or falling edge.",
    "纯 I/O 流程至少需要一个动作": "An I/O-only workflow needs at least one action.",
    "皮带工位仅支持离线测试，不能作为手工线或双轴产品流程启用":
        "Conveyor workflows are offline only. They cannot be applied to manual or dual-axis products.",
    "请填写设备和检测流程，或选择「设备动作控制」配置触发与流程":
        "Specify a device and an inspection sequence, or select Device Control for a trigger and I/O actions.",
    "设备名称应为 1 到 60 个字符": "Use 1–60 characters for the device name.",
    "检测流程须依次汇总结果、保存记录": "The sequence must summarize results, then save the record.",
    "汇总结果之后须保存记录": "Save the record immediately after summarizing results.",
    "未知双轴触发模式": "Unknown dual-axis trigger mode.",
    "请保留双轴准备、遍历通道和按产品配置返回避让点的顺序":
        "Keep this order: prepare axes, loop through channels, return to park.",
    "请保留移动到示教点、等待定位完成和按通道方案拍照检测的顺序":
        "Move to the taught position, wait for positioning, then capture and inspect by channel.",
    "普通工位须引用 io_mapping.json，设备类型仅支持普通工位和双轴工位":
        "Manual stations require io_mapping.json. Use a manual or dual-axis device type.",
    "普通输入支持上升沿或下降沿，脚踏仅支持上升沿": "Inputs support either edge. The pedal requires a rising edge.",
    "请选择 cam1 到 cam4 中的通道，至少一个且不能重复": "Select at least one unique channel from cam1 to cam4.",
    "OK 分支须配置绿灯闪烁": "Configure a green light flash in the OK branch.",
    "NG 分支须包含蜂鸣器及「等待NG入盒确认」或「按配置执行NG锁定」":
        "The NG branch requires the buzzer and either NG bin confirmation or the configured NG lock.",
    "NG 分支先配置蜂鸣器，仅等待入盒确认后可继续执行 I/O 动作":
        "Configure the NG buzzer first. Additional I/O requires NG bin confirmation.",
    "当前产品是纯 I/O 流程，请进入运行界面等待外部触发": "I/O only. Wait for an external trigger on the Run screen.",
    "流程触发模式与双轴面板的 I/O 映射不一致": "Trigger mode does not match the dual-axis panel mapping.",
    "等待入盒需要启用 NG 锁定并映射 ng_box": "Enable NG lock and map ng_box for bin confirmation.",
    "流程使用 I/O 信号，请先连接 I/O 板": "Connect the I/O board before running this workflow.",
    "双轴操作进行中，请先关闭当前操作窗口。": "Close the current axis operation window first.",
    "双轴自动运行中，请先停止自动运行并等待本轮检测结束。无需断开相机或 I/O。":
        "Stop automatic motion and wait for this cycle to finish. Cameras and I/O can stay connected.",
    "检测正在进行，请等待本轮检测结束后再操作。": "Wait for the current inspection to finish.",
    "设备接线配置无效，请核对 config/machine_io.json 并重启": "Check config/machine_io.json and restart.",
    "请先保存两根轴的设备参数": "Save the settings for both axes first.",
    "自动轴定位需要有效且不重复的检测通道": "Automatic positioning requires unique, valid channels.",
    "产品轴定位模式无效，请重新配置": "Reconfigure axis positioning for this product.",
    "产品轴定位模式无效": "Invalid product positioning mode.",
    "上下料避让点配置无效，请重新示教": "Invalid park configuration. Teach the park position again.",
    "上下料避让点位置无效，请重新示教": "Invalid park position. Teach it again.",
    "请设置有效的正负软限位，并预留机械余量": "Set valid lower and upper limits with mechanical clearance.",
    "点动步长必须大于零": "Jog step must be positive.",
    "速度原始值需在 1～24000 内": "Speed must be 1–24000 in drive units.",
    "加减速原始值需在 1～30000 内": "Acceleration and deceleration must be 1–30000 in drive units.",
    "到位超时或抱闸等待参数无效": "Check position timeout and brake delay.",
    "请填写有效的信号名称": "Enter a valid signal name.",
    "仅输出支持 DO0 至 DO15，输入和别名左侧请使用名称":
        "DO0–DO15 are outputs only. Use names for inputs and alias keys.",
    "动作应为列表，输入判断最多嵌套两层": "Use an action list with at most two nested input checks.",
    "输出脉冲须包含信号和时长": "A pulse requires a signal and duration.",
    "输入判断需要非空的成立分支": "Add at least one action to the true branch.",
    "流程中所有延时、脉冲和输入超时合计不能超过 120000 ms": "Total delays, pulses and input timeouts must not exceed 120000 ms.",
    "脚踏仅支持上升沿触发": "The pedal requires a rising edge.",
    "光源须按开启、延时、拍照检测、关闭连续编写，双轴沿用通道打光":
        "Keep light on, delay, capture and light off together. Dual-axis mode uses channel lighting.",
    "I/O 流程已停止": "I/O sequence stopped.",
    "请选择独立 I/O 测试文件，或载入试灯示例": "Open a standalone I/O test or load the light test example.",
    "测试名称应为 1 到 60 个可显示字符": "Use 1–60 printable characters for the test name.",
    "测试流程至少需要一个动作": "Add at least one test action.",
    "请保存为独立 YAML 文件，不能写入产品或默认配置目录": "Save a separate YAML file outside product and default folders.",
    "I/O 板未连接或连接已变化，请重新打开 I/O 测试": "Board disconnected or changed. Reopen the I/O test.",
    "检测或轴操作占用设备，不能执行测试": "Inspection or axis operation in progress. Cannot run the test.",
    "请先处理 NG 锁定": "Resolve the NG lock first.",
    "双轴面板未就绪或正在运行": "Dual-axis panel is busy or not ready.",
    "双轴停止信号有效或安全输入未就绪": "Axis stop is active or safety inputs are not ready.",
    "测试已停止": "Test stopped.",
    "点位映射已变化，请重新核对": "I/O mapping changed. Check it again.",
    "缺少确认点的下游工位": "Missing downstream station for the checkpoint.",
    "异常处理请保留示例中的报警代码。新增到位点的排查方法填在对应点位下":
        "Keep the example alarm codes. Add checkpoint checks under the corresponding step.",
    "信号定义应为名称到 DI 或 DO 点位的字典": "Map signal names to DI or DO ports.",
    "检测流程应为点位列表": "Specify the inspection sequence as a list of stations.",
    "到位确认须放在拍照与分流之间，或分流与良品出口之间":
        "Add checkpoints between capture and diversion or between diversion and the OK exit.",
    "OK 须放行，NG 须使用点位表中的剔除气阀": "Pass OK parts and use the mapped reject valve for NG parts.",
    "NG 验证请选择跟随设备或逐件确认": "Use the device setting or confirm each reject.",
    "请先选择皮带线示例和插入位置": "Select the conveyor example and a checkpoint location.",
    "点位名称可用中文、字母、数字、下划线或短横线，最多 24 字":
        "Use up to 24 letters, digits, Chinese characters, underscores or hyphens.",
    "请选择未使用的备用或虚拟输入": "Choose an unused spare or virtual input.",
    "自动添加点位需要示例中的分行列表格式，当前草稿可手动编辑":
        "Use the example block list to add a checkpoint automatically, or edit this draft manually.",
    "请选择有效的皮带线测试场景": "Select a valid conveyor scenario.",
    "模拟结束仍有未完成的动作，请核对皮带线时序参数": "Unfinished actions at simulation end. Check conveyor timing.",
    "确认点信号重复": "Duplicate checkpoint signal.",
}


_MODES = {
    "普通接线和模拟轴": "standard wiring with simulated axes",
    "普通接线和关闭轴定位": "standard wiring with positioning disabled",
    "双轴接线和实体双轴定位": "dual-axis wiring with physical positioning",
}

# Match complete validator messages, not arbitrary fragments of operator text.
_PATTERNS = (
    (r"第 (\d+) 行不支持锚点、别名或类型标签", "Line {0}: anchors, aliases and type tags are unsupported."),
    (r"第 (\d+) 行只支持文本、整数、字典或列表", "Line {0}: use text, integers, mappings or lists."),
    (r"第 (\d+) 行请使用不带前导零的十进制正整数", "Line {0}: use positive decimal integers without leading zeros."),
    (r"第 (\d+) 行的字段名无效或重复，(.*)", "Line {0}: invalid or duplicate field “{1}”."),
    (r"YAML 第 (\d+) 行第 (\d+) 列 格式错误，请检查冒号和缩进",
     "YAML line {0}, column {1}: check colons and indentation."),
    (r"YAML\s+格式错误，请检查冒号和缩进", "Invalid YAML. Check colons and indentation."),
    (r"流程通道与产品不匹配，产品启用 (.*)", "Channel mismatch. Enabled channels: {0}."),
    (r"(.+) 请填 10 到 10000 之间的整数（毫秒）或「跟随设备」", "{0}: use 10–10000 ms or the device setting."),
    (r"(.+) 应为 1 到 (\d+) 个可显示字符", "{0}: use 1–{1} printable characters."),
    (r"(.+) 应为 1 到 (\d+) 之间的整数，单位为毫秒", "{0}: use an integer from 1 to {1} ms."),
    (r"该模式须引用 (.+) 和 motion_axes.json", "This mode requires {0} and motion_axes.json."),
    (r"(.+) 缺少有效的双轴绝对位置示教点", "{0}: teach a valid absolute position for both axes."),
    (r"位置 (.+) 超出软限位 (.+)", "Position {0} is outside the software limits {1}."),
    (r"轴配置格式错误：(.+)", "Invalid axis configuration in {0}."),
    (r"(.+) 超出输出范围 DO0 至 DO15", "{0} is outside DO0–DO15."),
    (r"每步限一个 I/O 动作，请检查 (.*)", "Only one I/O action per step. Check {0}."),
    (r"(.+) 参数错误，请参考 I/O 示例", "Invalid parameters for {0}. See the I/O example."),
    (r"(.+) 的状态应为有效或无效", "{0}: choose active or inactive."),
    (r"此位置不支持「(.+)」，请检查流程步骤", "Unsupported step here: {0}. Check the sequence."),
    (r"信号别名 (.+) 所指的 (.+) 未映射，请填写映射名称或 DO 编号",
     "Alias {0} points to unmapped {1}. Use a mapping key or DO number."),
    (r"(DO\d+) 未映射，请在点位表核对输出及有效电平", "{0} is unmapped. Check output and polarity in I/O Mapping."),
    (r"(DO\d+) 重复映射，无法确定输出", "Duplicate mapping for {0}. Cannot select an output."),
    (r"(.+) 与映射名称有歧义，请核对点位表", "Ambiguous mapping key {0}. Check I/O Mapping."),
    (r"(.+) 指向 DO 输出，不能作为输入或触发信号", "{0} is an output. It cannot be used as an input or trigger."),
    (r"(D[IO]) 名称 (.+) 有歧义，请使用唯一的映射名称", "Ambiguous {0} name {1}. Use a unique mapping key."),
    (r"(D[IO]) 信号 (.+) 未映射", "{0} signal {1} is not mapped."),
    (r"(D[IO]-?\d+) 点位越界或重复映射，无法使用 (.+)", "Invalid or duplicate port {0}. Cannot use {1}."),
    (r"(.+) 由系统管理，试灯请使用「I/O 测试流程」", "{0} is system controlled. Use I/O test sequence for lights."),
    (r"(.+) 由系统管理，不能作为通用 I/O 信号", "{0} is reserved by the system and unavailable for general I/O."),
    (r"(.+) 的光源与当前采集方案不一致", "Lighting for {0} does not match the capture plan."),
    (r"等待 (.+) 超时（(\d+) ms）", "Timed out waiting for {0} ({1} ms)."),
    (r"(.+) 已开启，请先确认并关闭占用的输出", "{0} is on. Verify and turn off the active output first."),
    (r"流程输出关闭失败，(.+)", "Could not turn off workflow outputs: {0}"),
    (r"未知流程动作 (.+)", "Unknown action: {0}"),
    (r"(.+) 排查请填写 1 到 5 条说明", "{0}: provide 1–5 troubleshooting steps."),
    (r"皮带线点位表 (.+) 重复或超出范围", "Conveyor port {0} is duplicated or out of range."),
    (r"信号「(.+)」的点位不存在，请查看皮带线点位表", "No port for {0}. Check conveyor mapping."),
    (r"(.+) 重复使用，请为「(.+)」选择独立点位", "{0} is already in use. Choose a separate port for {1}."),
    (r"检测流程第 (\d+) 项 未找到信号「(.+)」，请先在信号定义中填写", "Step {0}: define signal {1} first."),
    (r"「(.+)」仅可使用备用或虚拟输入，不能占用固定点位", "{0} requires a spare or virtual input."),
    (r"「(.+)」触发应为变为有效或变为无效", "{0}: select an active or inactive transition."),
    (r"「(.+)」超时毫秒应大于去抖时间 (\d+) 且小于整段上限 (\d+)",
     "{0}: timeout must exceed debounce ({1} ms) and be below the segment limit ({2} ms)."),
    (r"检测流程第 (\d+) 项 仅支持到位确认、.+", "Step {0}: use a checkpoint or a standard conveyor action."),
    (r"「(.+)」与「(.+)」点位不符，请核对皮带线点位表", "The port for {0} does not match {1}. Check conveyor mapping."),
    (r"「(.+)」触发须为「(.+)」", "{0}: required trigger is {1}."),
    (r"保留以下标准动作及顺序，.+", "Keep the sequence: capture, divert, OK exit, reject exit, jam alarm."),
    (r"皮带工位须使用格式版本 1、(.+) 和 (.+)", "Conveyor requires format version 1, {0} and {1}."),
    (r"无法读取皮带线示例配置，(.+)", "Cannot load the conveyor example: {0}"),
    (r"皮带线点位表缺少必要信号，(.+)", "Required conveyor signals missing: {0}"),
    (r"信号定义有未使用的点位，(.+)", "Unused signal definitions: {0}"),
)


def _field(value):
    if match := re.fullmatch(r"检测流程第 (\d+) [项步]", value):
        return f"Step {match[1]}"
    if value.endswith(" 排查"):
        return signal(value[:-3]) + " checks"
    return FIELDS.get(value, signal(value))


def error_text(error):
    value = str(error)
    if not english() or not re.search(r"[\u4e00-\u9fff]", value):
        return value
    if value in _MESSAGES:
        return _MESSAGES[value]
    if match := re.fullmatch(r"此流程需要(.+)，请按当前产品生成配置", value):
        return f"Requires {_MODES.get(match[1], match[1])}. Select Generate from product."
    if match := re.fullmatch(r"(.+) 应包含且只包含 (.+)", value):
        fields = ", ".join(_field(k) for k in match[2].split("、"))
        return f"{_field(match[1])}: expected exactly these fields: {fields}."
    for pattern, template in _PATTERNS:
        if match := re.fullmatch(pattern, value):
            return template.format(*(_field(v) for v in match.groups()))
    return value
