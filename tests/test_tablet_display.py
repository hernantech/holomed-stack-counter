"""Source integration checks; these do not compile or render Qt/QML."""
import hashlib
import json
import unittest
from test_tablet_display_core import ROOT, APP, WORDS
FIX = ROOT / 'tests/fixtures/display'
def collect_keys(value, out):
    if isinstance(value, dict):
        out.update(value)
        for child in value.values(): collect_keys(child, out)
    elif isinstance(value, list):
        for child in value: collect_keys(child, out)

GUARD = '    if (m_display.present) {\n        rebuildDisplay();\n        return;\n    }\n'
FEED_KEYS = ['headlineVisible', 'headlineLabel', 'headlineValue', 'headlineTint', 'headlineNote', 'headlineStruck', 'legacyLayersVisible']
def body(src, signature): return src.split(signature, 1)[1].split('\n}\n', 1)[0]      # one function, to its closing brace
def sha(text): return hashlib.sha256(text.encode()).hexdigest()

class Sources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name in ('display.cpp', 'overlay.cpp', 'overlay_display.cpp', 'backend.cpp'):
            setattr(cls, name.replace('.', '_'), (APP / name).read_text())
        cls.qml = (APP / 'qml/MainView.qml').read_text()
        cls.cmake = (ROOT / 'tablet/CMakeLists.txt').read_text()

class PanelTests(Sources):
    def test_parser_reads_every_contract_key(self):          # collect_keys adds the keys of every dict nested in a display
        used = set()
        for name in ('tv_final.labels.json', 'tv_provisional.labels.json', 'needle.labels.json', 'global.state.json'):
            collect_keys(json.loads((FIX / name).read_text())['display'], used)
        for key in sorted(used): self.assertIn(f'QStringLiteral("{key}")', self.display_cpp, key)
    def test_display_code_names_no_model(self):
        for name in ('display.cpp', 'display.h', 'overlay_display.cpp'):
            for word in WORDS: self.assertNotIn(word, (APP / name).read_text().lower(), f'{name}: {word}')
    def test_legacy_estimates_file_is_untouched(self):
        self.assertEqual(hashlib.sha256((APP / 'estimates.cpp').read_bytes()).hexdigest(),
                         '2b8bf02d6a9753f710ad3a56fe6286fa36333f74d3458a807a49e9d959f64992')
    def test_legacy_overlay_body_is_untouched_behind_one_guard(self):
        tail = self.overlay_cpp.split('void Overlay::rebuild()', 1)[1]          # to the end of the file
        self.assertEqual(tail.count(GUARD), 1)
        self.assertEqual(sha(tail.replace(GUARD, '')), 'd737b349de0294a59cb31751257e4a8aae6302ac6db7dc6347e4960773a9176b')
    def test_display_is_used_only_when_present_with_version_one(self):
        self.assertIn('m_display = disp::parse(m.value(QStringLiteral("display")), false);', body(self.backend_cpp, 'void Backend::onLabels'))
        parse = body(self.display_cpp, 'Display parse(')
        self.assertIn('QStringLiteral("v")', parse); self.assertIn('!= 1', parse)
    def test_a_record_without_display_clears_every_display_surface(self):
        apply = body(self.backend_cpp, 'void Backend::applyDisplay()')
        for key in FEED_KEYS: self.assertIn(f'setUi(QStringLiteral("{key}"), ', apply, key)
        self.assertIn('m_banners->setRows(disp::bannerRows(m_globalDisplay, m_display));', apply)
        self.assertNotIn('return;', apply)
        self.assertRegex(apply, r'setUi\(QStringLiteral\("emptyVisible"\), .*!m_display\.present\);')
        self.assertIn('applyDisplay();', body(self.backend_cpp, 'void Backend::refreshCounts'))
        self.assertIn('setUi(QStringLiteral("emptyVisible"), !empty.isEmpty() && !m_display.present);',
                      body(self.backend_cpp, 'void Backend::applyState'))
    def test_panel_rows_never_carry_a_range_note_and_follow_the_tier(self):
        rows = body(self.display_cpp, 'QList<QVariantMap> panelRows(')
        self.assertIn('{QStringLiteral("rangeVisible"), false}', rows)
        self.assertIn('{QStringLiteral("struck"), tier != QLatin1String("fresh")}', rows)
    def test_qml_is_declarative_and_bound(self):
        for key in FEED_KEYS + ['bannerTop']: self.assertIn('backend.ui.' + key, self.qml, key)
        self.assertIn('model: backend.bannersModel', self.qml)
        self.assertNotRegex(self.qml, r'on[A-Z]\w*\s*:|\bfunction\s+|=>')
    def test_cmake_builds_the_new_sources(self):
        for name in ('app/display.cpp', 'app/displaycore.cpp', 'app/overlay_display.cpp'): self.assertIn(name, self.cmake)

LAYER_KEYS = ['dispLayersVisible'] + [f'dispLayer{i}{part}' for i in range(8) for part in ('Visible', 'Title', 'Note')]

class OverlayTests(Sources):
    def test_every_shape_field_is_drawn(self):
        draw = body(self.overlay_display_cpp, 'void Overlay::rebuildDisplay()')
        for text in ('QLatin1String("polygon")', 'QLatin1String("box")', 'QLatin1String("point")', '.dash', '.labelState', '.label',
                     'm_hiddenLayers.contains(', 'm_shapes->setRows(', 'm_dots->setRows(', 'm_tags->setRows(', 'm_glance->setRows(',
                     'm_heat->setRows({})', 'm_glanceOn', 'm_tier', 'm_display.headline'):
            self.assertIn(text, draw, text)
    def test_layer_switches_exist_are_bound_and_reset(self):
        for i in range(8): self.assertIn(f'toggleName: "dispLayer{i}"', self.qml)
        self.assertIn('QStringLiteral("dispLayer%1")', self.backend_cpp)
        apply = body(self.backend_cpp, 'void Backend::applyDisplay()')
        self.assertIn('setUi(QStringLiteral("dispLayersVisible"), ', apply)
        for part in ('Visible', 'Title', 'Note'): self.assertIn(f'QStringLiteral("dispLayer%1{part}")', apply)
        for key in LAYER_KEYS: self.assertIn('backend.ui.' + key, self.qml, key)

ACTION_KEYS = [f'act{i}{part}' for i in range(6) for part in ('Visible', 'Label', 'Enabled')] + \
              ['actionSheetVisible', 'actionSheetTitle', 'actionSheetText', 'actionFieldVisible', 'actionFieldHint', 'actionFieldMax', 'actionChoiceVisible']

class ActionTests(Sources):
    def test_buttons_and_sheet_are_declared_and_bound(self):
        for i in range(6): self.assertIn(f'objectName: "actBtn{i}"', self.qml)
        self.assertIn('QStringLiteral("actBtn%1")', self.backend_cpp)
        for name in ('actionField', 'actionChoice', 'actionSend', 'actionCancel'):
            self.assertIn(f'objectName: "{name}"', self.qml); self.assertIn(f'"{name}"', self.backend_cpp)
        self.assertIn('model: backend.actionChoices', self.qml)
        for key in ACTION_KEYS: self.assertIn('backend.ui.' + key, self.qml, key)
        self.assertNotRegex(self.qml, r'on[A-Z]\w*\s*:|\bfunction\s+|=>')
    def test_command_shape(self):
        args = body(self.display_cpp, 'QVariantMap actionArgs(')
        for key in ('id', 'feed', 'value'): self.assertIn(f'QStringLiteral("{key}")', args)
        send = body(self.backend_cpp, 'void Backend::sendAction(')
        self.assertIn('command(QStringLiteral("action"), disp::actionArgs(', send)
        self.assertIn('dispcore::checkNumber(', self.backend_cpp)
    def test_reply_message_is_toasted(self):
        self.assertIn('m.value(QStringLiteral("message")).toString()', body(self.backend_cpp, 'void Backend::onMessage'))
    def test_buttons_and_sheet_reset_with_the_display(self):
        apply = body(self.backend_cpp, 'void Backend::applyDisplay()')
        for part in ('Visible', 'Label', 'Enabled'): self.assertIn(f'QStringLiteral("act%1{part}")', apply)
        self.assertIn('closeActionSheet();', apply)

GLOBAL_KEYS = [f'gAct{i}{part}' for i in range(4) for part in ('Visible', 'Label', 'Enabled')] + \
              ['gHeadlineVisible', 'gHeadlineLabel', 'gHeadlineValue', 'gHeadlineTint', 'gHeadlineNote']

class GlobalTests(Sources):
    def test_state_display_is_parsed_in_state_scope_and_cleared_offline(self):
        self.assertIn('m_globalDisplay = disp::parse(st.value(QStringLiteral("display")), true);', body(self.backend_cpp, 'void Backend::applyState'))
        self.assertIn('m_globalDisplay = {};', body(self.backend_cpp, 'void Backend::onLinkStatus'))
    def test_global_surfaces_exist_and_reset(self):
        for i in range(4): self.assertIn(f'objectName: "gActBtn{i}"', self.qml)
        for key in GLOBAL_KEYS: self.assertIn('backend.ui.' + key, self.qml, key)
        apply = body(self.backend_cpp, 'void Backend::applyDisplay()')
        for part in ('Visible', 'Label', 'Enabled'): self.assertIn(f'QStringLiteral("gAct%1{part}")', apply)
        self.assertIn('setUi(QStringLiteral("gHeadlineVisible"), ', apply)
    def test_one_notification_per_scope_and_id(self):
        notify = body(self.backend_cpp, 'void Backend::notifyBanners()')
        self.assertIn('m_notified.first(', notify); self.assertIn('platform::alert(', notify); self.assertIn('"global"', notify)
        self.assertEqual(self.backend_cpp.count('platform::alert('), 1)
    def test_every_platform_implements_alert(self):
        for name in ('platform_android.cpp', 'platform_ios.mm', 'platform_desktop.cpp'):
            self.assertIn('void alert(const QString &title, const QString &text)', (APP / name).read_text(), name)
        java = (ROOT / 'tablet/platform/android/src/ai/galoislabs/holomed/tablet/KeepAliveService.java').read_text()
        self.assertIn('public static void alert(Context ctx, int id, String title, String text)', java)
        self.assertIn('IMPORTANCE_HIGH', java)
        self.assertIn('UserNotifications', self.cmake)

class WorkerTests(Sources):
    def test_picker_reads_the_contract_and_sends_the_portal_argument(self):
        fixture = json.loads((FIX / 'workers.state.json').read_text())['portal']['workers']
        workers = body(self.display_cpp, 'QList<Worker> workers(')
        for key in {'workers'} | {k for w in fixture for k in w}: self.assertIn(f'QStringLiteral("{key}")', workers, key)
        self.assertIn('command(QStringLiteral("portal"), {{QStringLiteral("worker"), ', body(self.backend_cpp, 'void Backend::pickWorker(int i)'))
    def test_picker_is_declared_bound_and_hidden_without_a_list(self):
        self.assertIn('objectName: "selWorker"', self.qml); self.assertIn('model: backend.workerOptions', self.qml)
        self.assertIn('visible: backend.ui.workersVisible', self.qml)
        self.assertIn('"selWorker"', self.backend_cpp); self.assertIn('pickWorker(i)', self.backend_cpp)
        self.assertIn('setUi(QStringLiteral("workersVisible"), !workers.isEmpty());', body(self.backend_cpp, 'void Backend::applyPortal'))
        self.assertNotRegex(self.qml, r'on[A-Z]\w*\s*:|\bfunction\s+|=>')

class ReplayTests(Sources):
    def test_replay_option_feeds_the_normal_message_path(self):
        main = (APP / 'main.cpp').read_text()
        self.assertIn('QStringLiteral("replay")', main)
        self.assertIn('onMessage(', body(self.backend_cpp, 'void Backend::replay(const QJsonArray &messages)'))
        self.assertIn('replayFiles', (APP / 'snapshot.cpp').read_text())
    def test_docs_cover_every_fixture_the_action_op_and_the_device_checks(self):
        readme, design = (ROOT / 'tablet/README.md').read_text(), (ROOT / 'tablet/DESIGN.md').read_text()
        for name in sorted(p.name for p in FIX.glob('*.json')): self.assertIn(name, readme, name)
        self.assertIn('--replay', readme); self.assertIn('docs/display.md', readme); self.assertIn('`action`', design)
        for check in ('notification', 'Glance', 'worker', 'keyboard', 'old server'): self.assertIn(check, readme, check)

class ActionRevisionTests(Sources):
    def test_sheet_retains_and_checks_the_presented_definition(self):
        press = body(self.backend_cpp, 'void Backend::pressAction(')
        self.assertIn('m_presentedAction = a;', press)
        for signature in ('void Backend::applyDisplay()', 'void Backend::submitAction()'):
            method = body(self.backend_cpp, signature)
            self.assertIn('disp::sameAction(', method)
            self.assertIn('m_presentedAction', method)
            self.assertIn('closeActionSheet();', method)
        compare = body(self.display_cpp, 'bool sameAction(')
        for field in ('id', 'label', 'confirm', 'enabled', 'kind', 'number', 'hasMin', 'hasMax', 'integer',
                      'min', 'max', 'hasValue', 'value', 'maxLen', 'choiceValues', 'choiceLabels'):
            self.assertIn('.' + field, compare)

class PlainTextTests(Sources):
    def test_server_text_is_literal_without_changing_legacy_text_format(self):
        for filename, owner, roles in (
            ('Btn.qml', 'b', ('b.text',)),
            ('Select.qml', 'cb', ('cb.displayText', 'optLabel', 'optNote')),
            ('LayerRow.qml', 'row', ('row.title', 'row.subtitle')),
        ):
            source = (APP / 'qml' / filename).read_text()
            self.assertIn('property bool plainText: false', source)
            self.assertEqual(source.count('textFormat: ' + owner + '.plainText ? Text.PlainText : Text.AutoText'), len(roles))
        self.assertIn('Heading { text: backend.ui.actionSheetTitle; textFormat: Text.PlainText }', self.qml)
        for control in ('actBtn0', 'actBtn5', 'gActBtn0', 'gActBtn3', 'actionChoice', 'selWorker'):
            line = next(line for line in self.qml.splitlines() if 'objectName: "' + control + '"' in line)
            self.assertIn('plainText: true', line)
        for i in range(8):
            line = next(line for line in self.qml.splitlines() if f'toggleName: "dispLayer{i}"' in line)
            self.assertIn('plainText: true', line)
        conditional = 'textFormat: backend.ui.legacyLayersVisible ? Text.AutoText : Text.PlainText'
        self.assertEqual(self.qml.count(conditional), 4) # panel number, title, detail, note
        overlay = (APP / 'qml/Overlay.qml').read_text()
        self.assertEqual(overlay.count(conditional), 3) # tag, headline digit and line

class KeepAliveResetTests(Sources):
    def test_invalidated_display_removes_the_notification_count_without_new_labels(self):
        apply = body(self.backend_cpp, 'void Backend::applyState(')
        clearing = apply.split('m_display = {};', 1)[1].split('m_state = st;', 1)[0]
        self.assertIn('resetDisplayKeepAlive();', clearing)
        offline = body(self.backend_cpp, 'void Backend::onLinkStatus(')
        self.assertIn('resetDisplayKeepAlive();', offline.split('m_display = {};', 1)[1])
        reset = body(self.backend_cpp, 'void Backend::resetDisplayKeepAlive()')
        self.assertIn('m_keepText = m_ui->value(QStringLiteral("serverName")).toString();', reset)
        self.assertIn('platform::keepAliveText(m_keepText);', reset)

class LegacyCompatibilityTests(Sources):
    def test_absent_to_absent_display_does_not_interrupt_legacy_pulses(self):
        setter = body(self.overlay_cpp, 'void Overlay::setDisplay(')
        guard = 'if (!d.present && !m_display.present) return;'
        self.assertIn(guard, setter)
        self.assertLess(setter.index(guard), setter.index('m_pulses->setRows({})'))

    def test_empty_action_containers_do_not_take_layout_space(self):
        for first in ('actBtn0', 'gActBtn0'):
            prefix = self.qml.split('objectName: "' + first + '"', 1)[0].rsplit('Flow {', 1)[1]
            key = 'act0Visible' if first == 'actBtn0' else 'gAct0Visible'
            self.assertIn('visible: backend.ui.' + key, prefix)

class DrawOrderTests(Sources):
    def test_points_and_outlines_share_server_order_below_tags(self):
        draw = body(self.overlay_display_cpp, 'void Overlay::rebuildDisplay()')
        self.assertIn('const int order = drawOrder++;', draw)
        self.assertIn('groups.last().lastOrder != order - 1', draw)
        self.assertIn('{QStringLiteral("drawOrder"), order}', draw)
        self.assertIn('{QStringLiteral("drawOrder"), g.drawOrder}', draw)
        overlay = (APP / 'qml/Overlay.qml').read_text()
        geometry = overlay.split('id: displayGeometry', 1)[1].split('model: backend.tagsModel', 1)[0]
        self.assertIn('model: backend.shapesModel', geometry)
        self.assertIn('model: backend.dotsModel', geometry)
        self.assertEqual(geometry.count('z: backend.ui.legacyLayersVisible ? 0 : model.drawOrder'), 2)
        constructors = self.overlay_cpp.split('Overlay::Overlay(', 1)[1].split('void Overlay::setLabels', 1)[0]
        self.assertEqual(constructors.count('"drawOrder"'), 2)
