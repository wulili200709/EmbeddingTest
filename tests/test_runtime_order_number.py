import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtWidgets

from ui.i18n import tr
from ui.runtime.runtime_mode_pyside6 import RuntimeModePage


class RuntimeOrderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_order_follows_current_product_and_stays_next_to_status(self):
        page = RuntimeModePage()
        self.addCleanup(page.deleteLater)
        page.resize(940, 600)
        page.show()
        self.addCleanup(page.close)
        label = page.lbl_current_product
        for axis, state, name in ((False, "Ready", "TEST"), (True, "LockedByNg", "A-20261217")):
            page.axis_panel_mode = axis
            page.set_runtime_state(state)
            page.set_current_product(name)
            self.app.processEvents()
            self.assertTrue(label.isVisible())
            self.assertEqual(label.text(), f"{tr('runtime.order_number')}  {name}")
            self.assertLess(label.x() - page.lbl_run_indicator.geometry().right(), 20)
            self.assertLess(label.geometry().right(), page.lbl_header_info.x())

        long_name = "A-12345678" * 12
        page.set_current_product(long_name)
        self.app.processEvents()
        self.assertLessEqual(label.width(), 280)
        self.assertIn(long_name, label.toolTip())
        page.set_current_product("")
        self.assertNotIn(long_name, label.toolTip())
        self.assertIn("—", label.text())
