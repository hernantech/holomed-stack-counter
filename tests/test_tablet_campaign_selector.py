"""Quick source-contract checks. No Qt build/device rendering is claimed."""
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]


class TabletCampaignSelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vm=(ROOT/'tablet/app/viewmodel.cpp').read_text()
        cls.backend=(ROOT/'tablet/app/backend.cpp').read_text()
        cls.qml=(ROOT/'tablet/app/qml/Select.qml').read_text()

    def test_dynamic_campaign_rows_show_native_resolution_qualification_and_reason(self):
        campaign=self.vm.split('QString campaignOptionNote(',1)[1].split('QString maskOptionNote(',1)[0]
        for text in ('"input"','"output"','"width"','"height"','"qualification"','"status"','"state"','"reason"','"task"'):
            self.assertIn(text,campaign)
        for text in ('Native 4K input (%1×%2)','%1×%2 output','Qualification: %1','counting unavailable'):
            self.assertIn(text,campaign)
        # No missing legacy res/tau defaults may manufacture "0px, threshold0".
        self.assertNotIn('"res"',campaign)
        self.assertNotIn('"tau"',campaign)
        note=self.vm.split('QString maskOptionNote(',1)[1]
        self.assertLess(note.index('return campaignOptionNote(o);'),note.index('if (!o.value(QStringLiteral("enabled"))'))
        options=self.vm.split('QList<QVariantMap> modelOptions(',1)[1].split('QStringList modelIds(',1)[0]
        self.assertIn('opt(label, o.value(QStringLiteral("enabled")).toBool(), maskOptionNote(o, act), act)',options)
        self.assertIn('enabled: optOk',self.qml)
        # New catalog rows flow through; no local list of the ten recipe IDs.
        self.assertNotIn('campaign_k1',self.vm)

    def test_counter_capability_disables_toggle_and_rows_but_keeps_reasons_visible(self):
        supported=self.vm.split('bool counterSupported(',1)[1].split('QString counterUnavailableNote(',1)[0]
        for field in ('"counter_supported"','"supported"','"enabled"'):
            self.assertIn(field,supported)
        self.assertIn('QJsonValue(false)',supported)  # Absent legacy capability fields remain compatible.
        self.assertIn('counterSupported(st) && tg.value(QStringLiteral("counter")).toBool()',self.vm)
        counter=self.vm.split('else if (kind == QLatin1String("counter"))',1)[1].split('} else {',1)[0]
        self.assertIn('counterSupported(st) && o.value(QStringLiteral("enabled")) != QJsonValue(false)',counter)
        self.assertIn('o.value(QStringLiteral("reason")).toString(counterUnavailableNote(st))',counter)
        self.assertIn('opt(label, ok, note, ok &&',counter)
        self.assertIn('for (const char *name : {"tgCounter", "selDevice"})',self.backend)
        self.assertIn('control->setProperty("enabled", mn.value(QStringLiteral("counterSupported")).toBool());',self.backend)
        # Keep the picker itself enabled: users can inspect disabled row reasons.
        self.assertNotIn('"tgCounter", "selCounter"',self.backend)
        self.assertIn('Text { visible: optNoteVisible; text: optNote;',self.qml)

    def test_unsupported_counting_does_not_claim_legacy_head_averaging_or_wait_for_counts(self):
        self.assertIn('if (!counterSupported(st))\n        return out;',self.vm)
        self.assertIn('if (!counterSupported(st))\n        return counterUnavailableNote(st);',self.vm)
        self.assertIn('Waiting for instance masks · counting unavailable',self.vm)
        self.assertIn('!canCount ? counterUnavailableNote(st) : heads.isEmpty()',self.vm)
        self.assertIn('if (!canCount)\n        dnote = counterUnavailableNote(st)',self.vm)

    def test_long_drop_down_is_capped_to_the_window_and_scrolls(self):
        # A ListView as tall as its rows has nothing to flick and runs off the window: 22 mask models were unreachable on the iPad.
        popup=self.qml.split('popup: Popup {',1)[1]
        self.assertIn('implicitHeight: contentHeight',popup)  # short lists still take their rows' height
        self.assertIn('height: Math.min(contentItem.implicitHeight + topPadding + bottomPadding, openUp ? roomAbove : roomBelow)',popup)
        self.assertIn('cb.mapToItem(null, 0, 0)',popup)       # the room is measured from where the control is in the window
        self.assertIn('cb.Window.height',popup)
        self.assertIn('onAboutToShow: fit()',popup)
        self.assertIn('y: openUp ? -height - gapY : cb.height + gapY',popup)
        self.assertIn('bottomMargin:',popup)
        self.assertIn('interactive: true',popup)
        self.assertIn('boundsBehavior: Flickable.StopAtBounds',popup)
        self.assertIn('ScrollIndicator.vertical: ScrollIndicator',popup)
        self.assertIn('currentIndex: cb.highlightedIndex',popup)  # on opening the list scrolls the picked row into view itself
        self.assertIn('openUp = cb.count * rowMin + topPadding + bottomPadding > roomBelow && roomAbove > roomBelow',popup)


if __name__=='__main__':unittest.main()
