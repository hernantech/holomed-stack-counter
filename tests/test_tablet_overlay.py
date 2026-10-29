"""QUICK structural/raster witness for tablet layering; this does not render Qt."""
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'mac/gui'))
import overlay_draw
import recorder


class TabletOverlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cpp = (ROOT / 'tablet/app/overlay.cpp').read_text()
        cls.qml = (ROOT / 'tablet/app/qml/Overlay.qml').read_text()
        declaration = re.search(r'const QColor kPalette\[8\] = \{(.*?)\};', cls.cpp, re.S).group(1)
        cls.palette = [tuple(int(c, 16) for c in rgb) for rgb in
                       re.findall(r'QColor\((0x[0-9A-Fa-f]+), (0x[0-9A-Fa-f]+), (0x[0-9A-Fa-f]+)\)', declaration)]

    def test_wire_class_ids_and_names_keep_seven_class_and_agnostic_semantics(self):
        # Both legacy seven-class and new single-class models use this serializer.
        for names in (('forcep', 'forcep_stack', 'fork', 'retractor', 'scalpel', 'suction', 'tweezer'), ('instrument',)):
            contours = [np.array([[4, 4], [24, 4], [24, 24], [4, 24]], np.int32).reshape(-1, 1, 2)]
            result = SimpleNamespace(line=dict(ts=0, source='fixture', counter=False, mask_model='fixture',
                counter_heads=None, n_inst=len(names), classes={n:1 for n in names}, t_ms={}, rate_hz=0),
                uid='fixture', frame_seq=1, src_ref=None, applied_ref=None, viz=[], recs=[], stack_cs=[],
                inst_c=[(name, .9, cid, [4,4,24,24], contours) for cid, name in enumerate(names)])
            labels = recorder.label_record(result)
            self.assertEqual([(d['class_id'], d['name']) for d in labels['instances']], list(enumerate(names)))
            self.assertEqual(len({self.palette[d['class_id']] for d in labels['instances']}), len(names))
        self.assertEqual(self.palette, [tuple(reversed(bgr)) for bgr in overlay_draw.PALETTE])
        self.assertIn('strokeColor: model.color', self.qml)
        main = (ROOT / 'tablet/app/qml/MainView.qml').read_text()
        legend = next(line for line in main.splitlines() if 'toggleName: "tgInstances"' in line)
        for hexcolor in re.findall(r'key[AB]: "#([0-9a-f]{6})"', legend):
            self.assertIn(tuple(int(hexcolor[i:i+2], 16) for i in (0, 2, 4)), self.palette)

    def test_identical_stack_polygon_cannot_cover_class_colors(self):
        # Read the production emission order; rasterize a minimal witness using
        # those passes, colors and widths. Qt-specific rendering stays untested.
        rebuild = self.cpp.split('void Overlay::rebuild()', 1)[1]
        order = sorted(((rebuild.index('shapes.at(instanceColor'), 'instances'),
                        (rebuild.index('shapes.at(c,'), 'stacks')))
        for state, color, width in [('settled', (63,182,168), 3), ('occluded', (229,115,106), 3),
                                    ('lost', (154,157,163), 3), ('counter-off', (106,112,118), 1)]:
            with self.subTest(state=state):
                image = np.zeros((64, 120, 3), np.uint8)
                polygons = [np.array([[10,20],[45,20],[45,50],[10,50]], np.int32),
                            np.array([[70,20],[105,20],[105,50],[70,50]], np.int32)]
                for _, layer in order:
                    for polygon, cid in zip(polygons, (0, 2)):
                        cv2.polylines(image, [polygon], True, self.palette[cid] if layer == 'instances' else color,
                                      2 if layer == 'instances' else width)
                self.assertEqual(tuple(image[20, 25]), self.palette[0])
                self.assertEqual(tuple(image[20, 85]), self.palette[2])
        # Status is still emitted with its original color/width/dash style.
        self.assertIn('shapes.at(c, (skipped ?', rebuild)
        self.assertIn('const int style = (!skipped && (occ || lost)) ? 2 : 1;', rebuild)
        self.assertIn('color: model.textColor', self.qml)

    def test_campaign_sentinels_use_neutral_distinct_colors_without_legacy_remap(self):
        generic = re.search(r'kCampaignGeneric\((0x[0-9A-Fa-f]+), (0x[0-9A-Fa-f]+), (0x[0-9A-Fa-f]+)\)', self.cpp)
        unknown = re.search(r'kCampaignUnknown\((0x[0-9A-Fa-f]+), (0x[0-9A-Fa-f]+), (0x[0-9A-Fa-f]+)\)', self.cpp)
        neutral = [tuple(int(c, 16) for c in match.groups()) for match in (generic, unknown)]
        self.assertEqual(len(set(self.palette[:7] + neutral)), 9)
        self.assertTrue(all(len(set(color)) == 1 for color in neutral))
        helper = self.cpp.split('QColor instanceColor(', 1)[1].split('const QColor kQuinn', 1)[0]
        self.assertIn('if (campaign && cid == 7)\n        return kCampaignGeneric;', helper)
        self.assertIn('if (campaign && cid == 8)\n        return kCampaignUnknown;', helper)
        self.assertIn('return kPalette[((cid % 8) + 8) % 8];', helper)
        rebuild = self.cpp.split('void Overlay::rebuild()', 1)[1]
        self.assertIn('m_rec.value(QStringLiteral("taxonomy")).toString() == QLatin1String("instrument_families_v1")', rebuild)
        self.assertIn('stacks = campaign ? QJsonArray()', rebuild)
        self.assertIn('counter = !campaign &&', rebuild)
        # Raster witness for all seven original IDs plus the two sentinels.
        image = np.zeros((30, 9 * 30, 3), np.uint8)
        for cid, color in enumerate(self.palette[:7] + neutral):
            points = np.array([[cid*30+3,3],[cid*30+25,3],[cid*30+25,25],[cid*30+3,25]], np.int32)
            cv2.polylines(image, [points], True, color, 2)
            self.assertEqual(tuple(image[3,cid*30+10]), color)
        # Legacy IDs7 and8 still follow the original palette/wrap fallback.
        self.assertNotIn(self.palette[7], neutral)
        self.assertNotEqual(self.palette[0], neutral[1])


    def test_count_pulse_keeps_tag_cue_without_recoloring_class_contours(self):
        pulse = self.qml.split('model: backend.pulseModel', 1)[1].split('model: backend.glanceModel', 1)[0]
        self.assertNotIn('PathMultiline', pulse)
        self.assertIn('border.color: model.color', pulse)
        self.assertIn('NumberAnimation on opacity', pulse)
        self.assertIn('NumberAnimation on scale', pulse)


if __name__ == '__main__': unittest.main()
