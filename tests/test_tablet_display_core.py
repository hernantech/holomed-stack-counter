"""Compiled, Qt-free display behavior and protocol-facing palette checks."""
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / 'tablet/app'
WORDS = ('trayvision', 'tray total', 'needle', 'island', 'validated range', 'count again', 'new box')
def palette():
    declaration = re.search(r'const QColor kPalette\[8\] = \{(.*?)\};', (APP / 'overlay.cpp').read_text(), re.S).group(1)
    return [tuple(int(c, 16) for c in rgb) for rgb in re.findall(r'QColor\((0x[0-9A-Fa-f]+), (0x[0-9A-Fa-f]+), (0x[0-9A-Fa-f]+)\)', declaration)]

@unittest.skipUnless(shutil.which('g++') or shutil.which('clang++'), 'needs a C++17 compiler')
class DisplayCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); exe = os.path.join(cls.tmp.name, 'check')
        subprocess.run([shutil.which('g++') or shutil.which('clang++'), '-std=c++17', '-Wall', '-Wextra', '-Werror', '-I', str(APP),
                        str(APP / 'displaycore.cpp'), str(ROOT / 'tests/tablet/displaycore_check.cpp'), '-o', exe], check=True)
        cls.out = dict(line.split('=', 1) for line in subprocess.run([exe], check=True, capture_output=True, text=True).stdout.splitlines())
    def test_states_map_to_the_existing_colours(self):
        self.assertEqual([self.out['state.' + s] for s in ('ok', 'settling', 'check', 'held', 'unknown', 'alert', 'bogus')],
                         ['#3fb6a8', '#e0a84a', '#e0a84a', '#e5736a', '#9a9da3', '#e5736a', '#9a9da3'])
    def test_palette_names_match_the_overlay(self):      # kPalette parsed from overlay.cpp as tests/test_tablet_overlay.py does
        self.assertEqual([self.out[f'color.c{i}'] for i in range(8)], ['#%02x%02x%02x' % rgb for rgb in palette()])
        self.assertEqual((self.out['color.#A1b2C3'], self.out['color.held'], self.out['color.red'], self.out['color.c8']),
                         ('#a1b2c3', '#e5736a', 'invalid', 'invalid'))
    def test_number_input(self):
        # typed: "12"; " 7,5 "; ""; "abc"; integer "7.5"; 0..60 "61"; 0..60 "-1"; min 0 "-1"; max 60 "61" (values printed with %g)
        self.assertEqual([self.out['number.' + k] for k in ('plain', 'comma', 'empty', 'abc', 'fraction', 'high', 'low', 'min_only', 'max_only')],
                         ['ok:12', 'ok:7.5', 'error:Enter a number', 'error:Enter a number', 'error:Enter a whole number',
                          'error:Enter a number from 0 to 60', 'error:Enter a number from 0 to 60',
                          'error:Enter a number of at least 0', 'error:Enter a number of at most 60'])
    def test_one_notification_per_banner_id(self):
        # the same pair asked once, again, 100 more times (any true prints 1); another scope; another id; the first pair
        # again after 256 newer pairs
        self.assertEqual([self.out['notify.' + k] for k in ('first', 'repeat', 'hundred_repeats', 'other_scope', 'other_id', 'after_256_newer')],
                         ['1', '0', '0', '1', '1', '1'])
    def test_core_has_no_qt_and_names_no_model(self):
        text = (APP / 'displaycore.cpp').read_text() + (APP / 'displaycore.h').read_text()
        self.assertNotIn('#include <Q', text)
        for word in WORDS: self.assertNotIn(word, text.lower())
