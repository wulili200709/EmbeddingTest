from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from common.camera_roles import CAMERA_ROLES
from infrastructure.camera_settings_store import default_capture_channels
from ui.i18n import tr
from ui.runtime import RuntimeImageView


def _capture_plan_icon(
    name: str,
    *,
    size: int = 18,
    color: str = "#73b7ff",
) -> QtGui.QIcon:
    """Return a small theme-friendly line icon without external assets."""
    pixmap = QtGui.QPixmap(size, size)
    pixmap.fill(QtCore.Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

    scale = float(size) / 18.0
    pen = QtGui.QPen(QtGui.QColor(color))
    pen.setWidthF(max(1.4, 1.55 * scale))
    pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(QtCore.Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)

    def point(x: float, y: float) -> QtCore.QPointF:
        return QtCore.QPointF(x * scale, y * scale)

    def rect(x: float, y: float, width: float, height: float) -> QtCore.QRectF:
        return QtCore.QRectF(x * scale, y * scale, width * scale, height * scale)

    if name == "camera":
        painter.drawRoundedRect(rect(2.0, 5.2, 14.0, 10.2), 2.0 * scale, 2.0 * scale)
        painter.drawEllipse(rect(6.3, 7.5, 5.4, 5.4))
        painter.drawLine(point(5.0, 5.2), point(6.6, 3.4))
        painter.drawLine(point(6.6, 3.4), point(10.3, 3.4))
        painter.drawLine(point(10.3, 3.4), point(11.8, 5.2))
    elif name == "route":
        painter.drawLine(point(4.3, 4.0), point(10.0, 4.0))
        painter.drawLine(point(10.0, 4.0), point(10.0, 14.0))
        painter.drawLine(point(10.0, 7.0), point(14.0, 7.0))
        painter.drawLine(point(10.0, 14.0), point(14.0, 14.0))
        for x, y in ((3.0, 4.0), (15.0, 7.0), (15.0, 14.0)):
            painter.setBrush(QtGui.QColor(color))
            painter.drawEllipse(point(x, y), 1.5 * scale, 1.5 * scale)
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
    elif name == "sliders":
        for y, knob_x in ((4.0, 6.0), (9.0, 12.0), (14.0, 8.0)):
            painter.drawLine(point(2.5, y), point(15.5, y))
            painter.setBrush(QtGui.QColor("#202833"))
            painter.drawEllipse(point(knob_x, y), 2.0 * scale, 2.0 * scale)
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
    elif name == "light":
        painter.drawEllipse(rect(5.2, 2.0, 7.6, 8.0))
        painter.drawLine(point(6.8, 11.0), point(11.2, 11.0))
        painter.drawLine(point(7.4, 13.5), point(10.6, 13.5))
        painter.drawLine(point(9.0, 0.5), point(9.0, 0.0))
        painter.drawLine(point(3.4, 4.0), point(2.3, 3.2))
        painter.drawLine(point(14.6, 4.0), point(15.7, 3.2))
    elif name == "clock":
        painter.drawEllipse(rect(2.3, 2.3, 13.4, 13.4))
        painter.drawLine(point(9.0, 5.0), point(9.0, 9.0))
        painter.drawLine(point(9.0, 9.0), point(12.2, 10.7))
    elif name == "gain":
        painter.drawRoundedRect(rect(2.5, 11.5, 2.6, 4.0), 0.7 * scale, 0.7 * scale)
        painter.drawRoundedRect(rect(7.7, 7.5, 2.6, 8.0), 0.7 * scale, 0.7 * scale)
        painter.drawRoundedRect(rect(12.9, 3.0, 2.6, 12.5), 0.7 * scale, 0.7 * scale)
    elif name == "check":
        painter.drawEllipse(rect(1.8, 1.8, 14.4, 14.4))
        painter.drawLine(point(5.0, 9.0), point(7.7, 11.6))
        painter.drawLine(point(7.7, 11.6), point(13.1, 6.2))
    else:
        painter.drawRoundedRect(rect(2.3, 2.3, 13.4, 13.4), 2.0 * scale, 2.0 * scale)

    painter.end()
    return QtGui.QIcon(pixmap)


def build_camera_debug_page(
    owner,
    *,
    styles: dict[str, str],
    standard_icon,
    standard_pixmap,
) -> None:
    dark_bg = styles["dark_bg"]
    panel_bg = styles["panel_bg"]
    header_bg = styles["header_bg"]
    text_light = styles["text_light"]
    text_dim = styles["text_dim"]
    input_style = styles["input_style"]
    compact_btn = styles["compact_btn"]

    owner.camera_debug_page = QtWidgets.QWidget()
    owner.camera_debug_page.setStyleSheet(f"background:{dark_bg};color:{text_light};")
    cam_main = QtWidgets.QHBoxLayout(owner.camera_debug_page)
    cam_main.setContentsMargins(0, 0, 0, 0)
    cam_main.setSpacing(0)

    cam_left = QtWidgets.QFrame()
    cam_left.setFixedWidth(220)
    cam_left.setStyleSheet(f"QFrame{{background:{panel_bg};border-right:1px solid #505050;}}")
    cam_left_vbox = QtWidgets.QVBoxLayout(cam_left)
    cam_left_vbox.setContentsMargins(0, 0, 0, 0)
    cam_left_vbox.setSpacing(0)

    owner.lbl_cam_left_title = QtWidgets.QLabel(tr("debug.device_list"))
    owner.lbl_cam_left_title.setFixedHeight(28)
    owner.lbl_cam_left_title.setStyleSheet(
        f"background:#404040;color:{text_light};font-size:12px;font-weight:bold;"
        "border-bottom:1px solid #505050;padding-left:8px;"
    )
    cam_left_vbox.addWidget(owner.lbl_cam_left_title)

    role_row = QtWidgets.QWidget()
    role_layout = QtWidgets.QHBoxLayout(role_row)
    role_layout.setContentsMargins(8, 6, 8, 2)
    role_layout.setSpacing(6)
    owner.lbl_debug_role = QtWidgets.QLabel(tr("debug.debug_role"))
    owner.lbl_debug_role.setStyleSheet(f"color:{text_dim};font-size:12px;")
    role_layout.addWidget(owner.lbl_debug_role)
    owner.cmb_debug_camera_role = QtWidgets.QComboBox()
    owner.cmb_debug_camera_role.setStyleSheet(input_style)
    for role in CAMERA_ROLES:
        owner.cmb_debug_camera_role.addItem(role, role)
    owner.cmb_debug_camera_role.currentIndexChanged.connect(owner._on_debug_camera_role_changed)
    role_layout.addWidget(owner.cmb_debug_camera_role, 1)
    cam_left_vbox.addWidget(role_row)

    owner.cmb_debug_camera = QtWidgets.QComboBox()
    owner.cmb_debug_camera.setStyleSheet(input_style)
    owner.cmb_debug_camera.currentIndexChanged.connect(owner._on_debug_camera_selected)
    cam_left_vbox.addWidget(owner.cmb_debug_camera)

    owner.btn_debug_refresh_camera = QtWidgets.QPushButton(
        standard_icon(standard_pixmap.SP_BrowserReload),
        tr("debug.scan_camera"),
    )
    owner.btn_debug_refresh_camera.setStyleSheet(compact_btn)
    owner.btn_debug_refresh_camera.clicked.connect(owner._refresh_debug_camera_list)
    cam_left_vbox.addWidget(owner.btn_debug_refresh_camera)

    cam_left_vbox.addSpacing(8)
    owner.lbl_cam_info_title = QtWidgets.QLabel(tr("debug.device_info"))
    owner.lbl_cam_info_title.setFixedHeight(28)
    owner.lbl_cam_info_title.setStyleSheet(
        f"background:#404040;color:{text_light};font-size:12px;font-weight:bold;"
        "border-bottom:1px solid #505050;border-top:1px solid #505050;padding-left:8px;"
    )
    cam_left_vbox.addWidget(owner.lbl_cam_info_title)

    owner.lbl_debug_camera_info = QtWidgets.QLabel(tr("debug.camera_info"))
    owner.lbl_debug_camera_info.setWordWrap(True)
    owner.lbl_debug_camera_info.setStyleSheet(f"color:{text_dim};font-size:11px;padding:8px;")
    cam_left_vbox.addWidget(owner.lbl_debug_camera_info)
    owner.lbl_debug_current_role = QtWidgets.QLabel(tr("debug.current_debug_role", role="cam1"))
    owner.lbl_debug_current_role.setStyleSheet(f"color:{text_dim};font-size:11px;padding:0 8px 8px 8px;")
    cam_left_vbox.addWidget(owner.lbl_debug_current_role)
    cam_left_vbox.addStretch(1)
    cam_main.addWidget(cam_left)

    cam_center = QtWidgets.QWidget()
    cam_center_vbox = QtWidgets.QVBoxLayout(cam_center)
    cam_center_vbox.setContentsMargins(0, 0, 0, 0)
    cam_center_vbox.setSpacing(0)

    cam_toolbar = QtWidgets.QFrame()
    cam_toolbar.setFixedHeight(36)
    cam_toolbar.setStyleSheet(f"QFrame{{background:{header_bg};border-bottom:1px solid #505050;}}")
    cam_tb_layout = QtWidgets.QHBoxLayout(cam_toolbar)
    cam_tb_layout.setContentsMargins(8, 2, 8, 2)
    cam_tb_layout.setSpacing(6)

    owner.btn_debug_connect_camera = QtWidgets.QPushButton(
        standard_icon(standard_pixmap.SP_DriveNetIcon),
        tr("debug.connect"),
    )
    owner.btn_debug_connect_camera.setStyleSheet(compact_btn)
    owner.btn_debug_connect_camera.clicked.connect(owner._connect_debug_camera)
    cam_tb_layout.addWidget(owner.btn_debug_connect_camera)

    owner.btn_debug_disconnect_camera = QtWidgets.QPushButton(
        standard_icon(standard_pixmap.SP_DialogDiscardButton),
        tr("debug.disconnect"),
    )
    owner.btn_debug_disconnect_camera.setStyleSheet(compact_btn)
    owner.btn_debug_disconnect_camera.clicked.connect(owner._disconnect_debug_camera_requested)
    cam_tb_layout.addWidget(owner.btn_debug_disconnect_camera)

    cam_tb_layout.addSpacing(12)
    owner.btn_debug_live_preview = QtWidgets.QPushButton(
        standard_icon(standard_pixmap.SP_MediaPlay),
        tr("debug.live_preview"),
    )
    owner.btn_debug_live_preview.setCheckable(True)
    owner.btn_debug_live_preview.setStyleSheet(compact_btn)
    owner.btn_debug_live_preview.toggled.connect(owner._toggle_debug_camera_preview)
    cam_tb_layout.addWidget(owner.btn_debug_live_preview)

    owner.btn_debug_grab_once = QtWidgets.QPushButton(
        standard_icon(standard_pixmap.SP_DesktopIcon),
        tr("debug.grab_to_test"),
    )
    owner.btn_debug_grab_once.setStyleSheet(compact_btn)
    owner.btn_debug_grab_once.clicked.connect(lambda: owner._grab_debug_camera_once(training=False))
    cam_tb_layout.addWidget(owner.btn_debug_grab_once)
    owner.btn_debug_grab_train = QtWidgets.QPushButton(tr("debug.grab_to_train"))
    owner.btn_debug_grab_train.setStyleSheet(compact_btn)
    owner.btn_debug_grab_train.clicked.connect(lambda: owner._grab_debug_camera_once(training=True))
    cam_tb_layout.addWidget(owner.btn_debug_grab_train)

    cam_tb_layout.addSpacing(12)
    owner.btn_debug_save_image = QtWidgets.QPushButton(
        standard_icon(standard_pixmap.SP_DialogSaveButton),
        tr("debug.save_image"),
    )
    owner.btn_debug_save_image.setStyleSheet(compact_btn)
    owner.btn_debug_save_image.clicked.connect(owner._save_debug_camera_image)
    cam_tb_layout.addWidget(owner.btn_debug_save_image)

    cam_tb_layout.addStretch(1)
    cam_center_vbox.addWidget(cam_toolbar)

    owner.view_debug_camera = RuntimeImageView(tr("debug.preview_title"))
    owner.view_debug_camera.setMinimumSize(640, 400)
    owner.view_debug_camera.set_runtime_pixmap(None, placeholder=tr("debug.preview_closed"))
    cam_center_vbox.addWidget(owner.view_debug_camera, 1)

    cam_statusbar = QtWidgets.QFrame()
    cam_statusbar.setFixedHeight(26)
    cam_statusbar.setStyleSheet(f"QFrame{{background:{header_bg};border-top:1px solid #505050;}}")
    cam_sb_layout = QtWidgets.QHBoxLayout(cam_statusbar)
    cam_sb_layout.setContentsMargins(10, 0, 10, 0)
    owner.lbl_debug_camera_status = QtWidgets.QLabel(tr("debug.camera_status_unscanned"))
    owner.lbl_debug_camera_status.setWordWrap(False)
    owner.lbl_debug_camera_status.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
    owner.lbl_debug_camera_status.setStyleSheet(f"color:{text_dim};font-size:11px;")
    cam_sb_layout.addWidget(owner.lbl_debug_camera_status)
    cam_center_vbox.addWidget(cam_statusbar)
    cam_main.addWidget(cam_center, 1)

    cam_right = QtWidgets.QFrame()
    cam_right.setFixedWidth(430)
    cam_right.setStyleSheet(f"QFrame{{background:{panel_bg};border-left:1px solid #505050;}}")
    cam_right_vbox = QtWidgets.QVBoxLayout(cam_right)
    cam_right_vbox.setContentsMargins(0, 0, 0, 0)
    cam_right_vbox.setSpacing(0)

    owner.lbl_cam_right_title = QtWidgets.QLabel(tr("debug.param_settings"))
    owner.lbl_cam_right_title.setFixedHeight(28)
    owner.lbl_cam_right_title.setStyleSheet(
        f"background:#404040;color:{text_light};font-size:12px;font-weight:bold;"
        "border-bottom:1px solid #505050;padding-left:8px;"
    )
    cam_right_vbox.addWidget(owner.lbl_cam_right_title)

    cam_params = QtWidgets.QWidget()
    cam_params_form = QtWidgets.QFormLayout(cam_params)
    owner.cam_params_form = cam_params_form
    cam_params_form.setContentsMargins(12, 12, 12, 12)
    cam_params_form.setSpacing(10)
    owner.view_debug_camera.set_runtime_pixmap(None, placeholder=tr("debug.preview_closed"))

    owner.spin_debug_exposure = QtWidgets.QDoubleSpinBox()
    owner.spin_debug_exposure.setDecimals(1)
    owner.spin_debug_exposure.setRange(1.0, 1000000.0)
    owner.spin_debug_exposure.setValue(20000.0)
    owner.spin_debug_exposure.setStyleSheet(input_style)
    owner._debug_exposure_row_label = tr("debug.exposure")
    cam_params_form.addRow(owner._debug_exposure_row_label, owner.spin_debug_exposure)
    owner.lbl_debug_camera_status = QtWidgets.QLabel(tr("debug.camera_status_unscanned"))

    owner.spin_debug_gain = QtWidgets.QDoubleSpinBox()
    owner.spin_debug_gain.setDecimals(2)
    owner.spin_debug_gain.setRange(0.0, 48.0)
    owner.spin_debug_gain.setValue(0.0)
    owner.spin_debug_gain.setStyleSheet(input_style)
    owner._debug_gain_row_label = tr("debug.gain")
    cam_params_form.addRow(owner._debug_gain_row_label, owner.spin_debug_gain)

    owner.chk_debug_digital_shift_enable = QtWidgets.QCheckBox(tr("debug.enable"))
    owner.chk_debug_digital_shift_enable.setStyleSheet(f"color:{text_light};")
    owner._debug_shift_enable_row_label = tr("debug.digital_shift_enable")
    cam_params_form.addRow(owner._debug_shift_enable_row_label, owner.chk_debug_digital_shift_enable)

    owner.spin_debug_digital_shift = QtWidgets.QDoubleSpinBox()
    owner.spin_debug_digital_shift.setDecimals(4)
    owner.spin_debug_digital_shift.setRange(0.0, 16.0)
    owner.spin_debug_digital_shift.setValue(0.0)
    owner.spin_debug_digital_shift.setStyleSheet(input_style)
    owner.spin_debug_digital_shift.setEnabled(False)
    owner.spin_debug_digital_shift.setToolTip("Digital Shift")
    owner._debug_shift_row_label = tr("debug.digital_shift")
    cam_params_form.addRow(owner._debug_shift_row_label, owner.spin_debug_digital_shift)

    owner.spin_debug_exposure.setKeyboardTracking(False)
    owner.spin_debug_gain.setKeyboardTracking(False)
    owner.spin_debug_digital_shift.setKeyboardTracking(False)
    owner.spin_debug_exposure.editingFinished.connect(owner._on_debug_camera_param_editing_finished)
    owner.spin_debug_gain.editingFinished.connect(owner._on_debug_camera_param_editing_finished)
    owner.spin_debug_digital_shift.editingFinished.connect(owner._on_debug_camera_param_editing_finished)
    owner.chk_debug_digital_shift_enable.toggled.connect(owner.spin_debug_digital_shift.setEnabled)
    owner.chk_debug_digital_shift_enable.toggled.connect(
        lambda _checked: owner._on_debug_camera_param_editing_finished()
    )

    owner.cmb_debug_trigger_mode = QtWidgets.QComboBox()
    owner.cmb_debug_trigger_mode.addItems(["software", "continuous"])
    owner.cmb_debug_trigger_mode.setCurrentText("continuous")
    owner.cmb_debug_trigger_mode.setStyleSheet(input_style)
    owner._debug_trigger_row_label = tr("debug.trigger_mode")
    cam_params_form.addRow(owner._debug_trigger_row_label, owner.cmb_debug_trigger_mode)
    owner.cmb_debug_trigger_mode.activated.connect(owner._on_debug_camera_trigger_activated)

    owner.cmb_debug_light_source_mode = QtWidgets.QComboBox()
    owner.cmb_debug_light_source_mode.addItem(tr("debug.board_do_light"), "board_io")
    owner.cmb_debug_light_source_mode.addItem(tr("debug.camera_line1_strobe"), "camera_line1_strobe")
    owner.cmb_debug_light_source_mode.setCurrentIndex(0)
    owner.cmb_debug_light_source_mode.setStyleSheet(input_style)
    owner.cmb_debug_light_source_mode.setToolTip(tr("debug.camera_line1_tip"))
    owner._debug_light_row_label = tr("debug.light_source")
    cam_params_form.addRow(owner._debug_light_row_label, owner.cmb_debug_light_source_mode)
    owner.cmb_debug_light_source_mode.activated.connect(owner._on_debug_camera_trigger_activated)

    cam_right_vbox.addWidget(cam_params)
    cam_right_vbox.addSpacing(8)

    owner._capture_plan_icons = {
        "mode": _capture_plan_icon("sliders", size=20),
        "independent": _capture_plan_icon("camera", size=18),
        "flexible": _capture_plan_icon("route", size=18),
        "enabled": _capture_plan_icon("check", size=15, color="#8bd3a8"),
        "channel": _capture_plan_icon("route", size=15),
        "camera": _capture_plan_icon("camera", size=15),
        "light": _capture_plan_icon("light", size=15, color="#f2c96d"),
        "exposure": _capture_plan_icon("clock", size=15, color="#c5a7ff"),
        "gain": _capture_plan_icon("gain", size=15, color="#78d3c5"),
    }

    owner.capture_plan_page = QtWidgets.QWidget()
    owner.capture_plan_page.setObjectName("capturePlanPage")
    owner.capture_plan_page.setStyleSheet(
        f"QWidget#capturePlanPage{{background:{dark_bg};color:{text_light};}}"
        "QFrame#captureModeCard,QFrame#captureChannelCard{"
        f"background:{panel_bg};border:1px solid #505050;border-radius:8px;}}"
        "QLabel#captureIconChip{background:#3b3b3b;border:1px solid #565656;border-radius:8px;}"
        "QLabel#captureSectionTitle{color:#ededed;font-size:13px;font-weight:600;}"
        "QLabel#captureSectionHelp{color:#9c9c9c;font-size:11px;}"
        "QLabel#captureCountBadge{background:#404040;color:#c0c0c0;border:1px solid #5a5a5a;"
        "border-radius:9px;padding:2px 9px;font-size:10px;}"
        "QFrame#captureSaveBar{background:#303030;border-top:1px solid #484848;"
        "border-bottom-left-radius:8px;border-bottom-right-radius:8px;}"
        "QLabel#captureSaveText{color:#ffffff;font-size:10px;}"
    )
    capture_plan_page_layout = QtWidgets.QVBoxLayout(owner.capture_plan_page)
    capture_plan_page_layout.setContentsMargins(16, 16, 16, 16)
    capture_plan_page_layout.setSpacing(12)

    owner.capture_mode_frame = QtWidgets.QFrame()
    owner.capture_mode_frame.setObjectName("capturePlanContent")
    owner.capture_mode_frame.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
    owner.capture_mode_frame.setStyleSheet(
        "QFrame#capturePlanContent{background:transparent;border:0;}"
    )
    capture_plan_layout = QtWidgets.QVBoxLayout(owner.capture_mode_frame)
    capture_plan_layout.setContentsMargins(0, 0, 0, 0)
    capture_plan_layout.setSpacing(12)

    owner.capture_mode_card = QtWidgets.QFrame()
    owner.capture_mode_card.setObjectName("captureModeCard")
    capture_mode_layout = QtWidgets.QHBoxLayout(owner.capture_mode_card)
    capture_mode_layout.setContentsMargins(14, 12, 14, 12)
    capture_mode_layout.setSpacing(12)

    capture_mode_icon = QtWidgets.QLabel()
    capture_mode_icon.setObjectName("captureIconChip")
    capture_mode_icon.setFixedSize(40, 40)
    capture_mode_icon.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    capture_mode_icon.setPixmap(owner._capture_plan_icons["mode"].pixmap(20, 20))
    capture_mode_layout.addWidget(capture_mode_icon)

    capture_mode_text = QtWidgets.QVBoxLayout()
    capture_mode_text.setSpacing(3)
    owner.lbl_capture_mode_title = QtWidgets.QLabel(tr("debug.capture_mode"))
    owner.lbl_capture_mode_title.setObjectName("captureSectionTitle")
    capture_mode_text.addWidget(owner.lbl_capture_mode_title)
    owner.lbl_capture_mode_help = QtWidgets.QLabel(tr("debug.capture_mode_help_independent"))
    owner.lbl_capture_mode_help.setObjectName("captureSectionHelp")
    capture_mode_text.addWidget(owner.lbl_capture_mode_help)
    capture_mode_layout.addLayout(capture_mode_text, 1)

    owner.cmb_capture_mode = QtWidgets.QComboBox()
    owner.cmb_capture_mode.addItem(
        owner._capture_plan_icons["independent"],
        tr("debug.capture_mode_independent"),
        "independent",
    )
    owner.cmb_capture_mode.addItem(
        owner._capture_plan_icons["flexible"],
        tr("debug.capture_mode_flexible"),
        "flexible",
    )
    owner.cmb_capture_mode.setCurrentIndex(0)
    owner.cmb_capture_mode.setMinimumWidth(245)
    owner.cmb_capture_mode.setFixedHeight(36)
    owner.cmb_capture_mode.setIconSize(QtCore.QSize(18, 18))
    owner.cmb_capture_mode.setStyleSheet(
        "QComboBox{background:#383838;color:#e8e8e8;border:1px solid #5a5a5a;"
        "padding:5px 10px;border-radius:6px;font-size:12px;}"
        "QComboBox:hover{border-color:#707070;background:#404040;}"
        "QComboBox:focus{border-color:#6f9fca;}"
        "QComboBox QAbstractItemView{background:#383838;color:#e8e8e8;border:1px solid #5a5a5a;"
        "selection-background-color:#505050;selection-color:white;outline:0;}"
    )
    capture_mode_layout.addWidget(owner.cmb_capture_mode)
    capture_plan_layout.addWidget(owner.capture_mode_card)

    owner.capture_channel_frame = QtWidgets.QFrame()
    owner.capture_channel_frame.setObjectName("captureChannelCard")
    capture_channel_layout = QtWidgets.QVBoxLayout(owner.capture_channel_frame)
    capture_channel_layout.setContentsMargins(0, 0, 0, 0)
    capture_channel_layout.setSpacing(0)

    capture_channel_header = QtWidgets.QWidget()
    capture_channel_header_layout = QtWidgets.QHBoxLayout(capture_channel_header)
    capture_channel_header_layout.setContentsMargins(14, 10, 14, 10)
    capture_channel_header_layout.setSpacing(10)
    capture_channel_icon = QtWidgets.QLabel()
    capture_channel_icon.setObjectName("captureIconChip")
    capture_channel_icon.setFixedSize(34, 34)
    capture_channel_icon.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    capture_channel_icon.setPixmap(owner._capture_plan_icons["flexible"].pixmap(18, 18))
    capture_channel_header_layout.addWidget(capture_channel_icon)

    capture_channel_text = QtWidgets.QVBoxLayout()
    capture_channel_text.setSpacing(2)
    owner.lbl_capture_channel_title = QtWidgets.QLabel(tr("debug.capture_channels"))
    owner.lbl_capture_channel_title.setObjectName("captureSectionTitle")
    capture_channel_text.addWidget(owner.lbl_capture_channel_title)
    owner.lbl_capture_channel_help = QtWidgets.QLabel(tr("debug.capture_channels_help"))
    owner.lbl_capture_channel_help.setObjectName("captureSectionHelp")
    capture_channel_text.addWidget(owner.lbl_capture_channel_help)
    capture_channel_header_layout.addLayout(capture_channel_text, 1)
    owner.lbl_capture_channel_count = QtWidgets.QLabel(
        tr("debug.capture_channel_count", count=len(CAMERA_ROLES))
    )
    owner.lbl_capture_channel_count.setObjectName("captureCountBadge")
    capture_channel_header_layout.addWidget(owner.lbl_capture_channel_count)
    capture_channel_layout.addWidget(capture_channel_header)

    owner.capture_channel_table = QtWidgets.QTableWidget(len(CAMERA_ROLES), 6)
    capture_headers = [
        ("enabled", tr("debug.capture_table.enabled")),
        ("channel", tr("debug.capture_table.channel")),
        ("camera", tr("debug.capture_table.camera")),
        ("light", tr("debug.capture_table.light")),
        ("exposure", tr("debug.capture_table.exposure")),
        ("gain", tr("debug.capture_table.gain")),
    ]
    for column, (icon_name, label) in enumerate(capture_headers):
        header_item = QtWidgets.QTableWidgetItem(owner._capture_plan_icons[icon_name], label)
        header_item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        owner.capture_channel_table.setHorizontalHeaderItem(column, header_item)
    owner.capture_channel_table.verticalHeader().setVisible(False)
    owner.capture_channel_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
    owner.capture_channel_table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
    owner.capture_channel_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
    owner.capture_channel_table.setAlternatingRowColors(True)
    owner.capture_channel_table.setShowGrid(False)
    owner.capture_channel_table.setIconSize(QtCore.QSize(15, 15))
    owner.capture_channel_table.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
    owner.capture_channel_table.setStyleSheet(
        "QTableWidget{background:#303030;alternate-background-color:#333333;color:#dddddd;"
        "gridline-color:#454545;border:0;border-top:1px solid #484848;font-size:12px;outline:0;}"
        "QTableWidget::item{border-bottom:1px solid #454545;padding:4px;}"
        "QTableWidget::item:selected{background:#484848;color:#ffffff;}"
        "QHeaderView::section{background:#343434;color:#c4c4c4;border:0;"
        "border-right:1px solid #484848;border-bottom:1px solid #505050;padding:5px;font-size:11px;}"
    )
    capture_header = owner.capture_channel_table.horizontalHeader()
    capture_header.setStretchLastSection(False)
    capture_header.setFixedHeight(38)
    capture_header.setDefaultAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    for column, width in ((0, 66), (1, 82), (4, 112), (5, 92)):
        capture_header.setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeMode.Fixed)
        owner.capture_channel_table.setColumnWidth(column, width)
    capture_header.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.Stretch)
    capture_header.setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeMode.Stretch)
    capture_rows = owner.capture_channel_table.verticalHeader()
    capture_rows.setDefaultSectionSize(44)
    owner.capture_channel_table.setFixedHeight(capture_header.height() + 44 * len(CAMERA_ROLES) + 2)

    capture_editor_style = (
        "QComboBox,QDoubleSpinBox{background:transparent;color:#e3e3e3;border:1px solid transparent;"
        "padding:4px 6px;border-radius:5px;font-size:12px;}"
        "QComboBox:hover,QDoubleSpinBox:hover{background:#414141;border-color:#5a5a5a;}"
        "QComboBox:focus,QDoubleSpinBox:focus{background:#3d3d3d;border-color:#6f9fca;}"
        "QComboBox QAbstractItemView{background:#383838;color:#e8e8e8;border:1px solid #5a5a5a;"
        "selection-background-color:#505050;selection-color:white;outline:0;}"
    )

    for row, settings in enumerate(default_capture_channels()):
        channel = settings["role"]
        enabled_item = QtWidgets.QTableWidgetItem("")
        enabled_item.setFlags(
            QtCore.Qt.ItemFlag.ItemIsEnabled
            | QtCore.Qt.ItemFlag.ItemIsSelectable
            | QtCore.Qt.ItemFlag.ItemIsUserCheckable
        )
        enabled_item.setCheckState(QtCore.Qt.CheckState.Checked if settings["enabled"] else QtCore.Qt.CheckState.Unchecked)
        enabled_item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        owner.capture_channel_table.setItem(row, 0, enabled_item)
        channel_item = QtWidgets.QTableWidgetItem(channel)
        channel_item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        channel_item.setForeground(QtGui.QColor("#d7e8f8"))
        channel_font = QtGui.QFont(channel_item.font())
        channel_font.setBold(True)
        channel_item.setFont(channel_font)
        owner.capture_channel_table.setItem(row, 1, channel_item)

        physical_combo = QtWidgets.QComboBox()
        for role in CAMERA_ROLES:
            physical_combo.addItem(role, role)
        physical_combo.setCurrentIndex(row)
        physical_combo.setStyleSheet(capture_editor_style)
        physical_combo.currentIndexChanged.connect(owner._on_capture_channel_editor_changed)
        owner.capture_channel_table.setCellWidget(row, 2, physical_combo)

        light_combo = QtWidgets.QComboBox()
        light_combo.addItem(tr("debug.io_name.light_cam1"), "DO_LIGHT_CAM1")
        light_combo.addItem(tr("debug.io_name.light_cam2"), "DO_LIGHT_CAM2")
        light_combo.addItem(tr("debug.io_name.light_cam3"), "DO_LIGHT_CAM3")
        light_combo.setCurrentIndex(light_combo.findData(settings["light_output"]))
        light_combo.setMinimumWidth(88)
        light_combo.view().setMinimumWidth(110)
        light_combo.setStyleSheet(capture_editor_style)
        light_combo.currentIndexChanged.connect(owner._on_capture_channel_editor_changed)
        owner.capture_channel_table.setCellWidget(row, 3, light_combo)

        exposure_spin = QtWidgets.QDoubleSpinBox()
        exposure_spin.setDecimals(0)
        exposure_spin.setRange(1.0, 1000000.0)
        exposure_spin.setValue(settings["exposure_time_us"])
        exposure_spin.setKeyboardTracking(False)
        exposure_spin.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)
        exposure_spin.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        exposure_spin.setMinimumWidth(86)
        exposure_spin.setStyleSheet(capture_editor_style)
        exposure_spin.valueChanged.connect(owner._on_capture_channel_editor_changed)
        owner.capture_channel_table.setCellWidget(row, 4, exposure_spin)

        gain_spin = QtWidgets.QDoubleSpinBox()
        gain_spin.setDecimals(2)
        gain_spin.setRange(0.0, 48.0)
        gain_spin.setValue(settings["gain"])
        gain_spin.setKeyboardTracking(False)
        gain_spin.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)
        gain_spin.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        gain_spin.setMinimumWidth(68)
        gain_spin.setStyleSheet(capture_editor_style)
        gain_spin.valueChanged.connect(owner._on_capture_channel_editor_changed)
        owner.capture_channel_table.setCellWidget(row, 5, gain_spin)
    owner.capture_channel_table.itemChanged.connect(owner._on_capture_channel_item_changed)
    owner.cmb_capture_mode.currentIndexChanged.connect(owner._on_capture_mode_changed)
    capture_channel_layout.addWidget(owner.capture_channel_table)

    capture_save_bar = QtWidgets.QFrame()
    capture_save_bar.setObjectName("captureSaveBar")
    capture_save_layout = QtWidgets.QHBoxLayout(capture_save_bar)
    capture_save_layout.setContentsMargins(14, 7, 14, 7)
    capture_save_layout.setSpacing(6)
    capture_save_layout.addStretch(1)
    owner.lbl_capture_auto_save = QtWidgets.QLabel(tr("debug.capture_auto_save"))
    owner.lbl_capture_auto_save.setObjectName("captureSaveText")
    capture_save_layout.addWidget(owner.lbl_capture_auto_save)
    capture_channel_layout.addWidget(capture_save_bar)

    capture_plan_layout.addWidget(owner.capture_channel_frame)
    owner._update_capture_channel_visibility()
    capture_plan_page_layout.addWidget(owner.capture_mode_frame)
    capture_plan_page_layout.addStretch(1)

    cam_btns_w = QtWidgets.QWidget()
    cam_btns_layout = QtWidgets.QVBoxLayout(cam_btns_w)
    cam_btns_layout.setContentsMargins(12, 0, 12, 12)
    cam_btns_layout.setSpacing(6)

    owner.btn_debug_read_camera_settings = QtWidgets.QPushButton(
        standard_icon(standard_pixmap.SP_FileDialogInfoView),
        tr("debug.read_camera_params"),
    )
    owner.btn_debug_read_camera_settings.setStyleSheet(compact_btn)
    owner.btn_debug_read_camera_settings.clicked.connect(owner._refresh_debug_camera_settings)
    cam_btns_layout.addWidget(owner.btn_debug_read_camera_settings)

    owner.btn_debug_apply_camera_settings = QtWidgets.QPushButton(
        standard_icon(standard_pixmap.SP_DialogApplyButton),
        tr("debug.apply_camera_params"),
    )
    owner.btn_debug_apply_camera_settings.setStyleSheet(compact_btn)
    owner.btn_debug_apply_camera_settings.clicked.connect(owner._apply_debug_camera_settings)
    cam_btns_layout.addWidget(owner.btn_debug_apply_camera_settings)

    cam_right_vbox.addWidget(cam_btns_w)
    cam_right_vbox.addStretch(1)
    cam_main.addWidget(cam_right)
