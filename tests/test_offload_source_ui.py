"""UI wiring smoke checks only; no claim of a Qt/iOS compilation."""
from pathlib import Path
import re
import unittest


class SourceSetupUiTests(unittest.TestCase):
    def test_source_controls_have_cpp_handlers_and_no_qml_script(self):
        root = Path(__file__).resolve().parents[1]
        qml = (root / 'tablet/app/qml/MainView.qml').read_text()
        cpp = (root / 'tablet/app/backend.cpp').read_text()
        for control in ('sourceUsb', 'sourceRtsp', 'saveRealSense'):
            self.assertIn('objectName: "' + control + '"', qml)
            self.assertIn('on("' + control + '", SIGNAL(clicked())', cpp)
        for field in ('sourceSerial', 'sourceUrl', 'sourceWidth', 'sourceHeight', 'sourceFps'):
            self.assertIn('objectName: "' + field + '"', qml)
            self.assertIn('text("' + field + '")', cpp)
        self.assertIn('QStringLiteral("configure_source")', cpp)
        self.assertIn('QStringLiteral("feed_id"), QStringLiteral("realsense")', cpp)
        self.assertNotRegex(qml, r'\bon[A-Z]\w*\s*:|\bfunction\s+|=>')
        self.assertIn('echoMode: TextInput.Password', qml)
