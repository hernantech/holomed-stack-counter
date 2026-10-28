"""Quick duck-typed router fixtures; no cameras, models or encoders."""
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'mac/gui'))
import tablet_link as TL
from offload.viewer_portal import MultiViewerLink


class Feed:
    def __init__(self, name):
        self.name = name
        self.gop = [(1, 100, True, name.encode())]
    def state(self):
        return {'feed_id': self.name, 'counts': {'n': 3}}
    def video_info(self):
        return dict(codec='h264', w=640, h=480, fps=8, passthrough=True)
    def latest_labels(self):
        return {'seq': 1, 'stacks': [{'count': 3}], 'instances': []}
    def since_key(self):
        return list(self.gop)


class Controller:
    def __init__(self):
        self.calls = []
    def portal_state(self):
        return {'policy': {'priority_feed': 'ptz5x', 'mode': 'priority'}, 'pending': False}
    def command(self, feed_id, op, args):
        self.calls.append((feed_id, op, args))
        if op == 'bogus':
            raise ValueError('unavailable command')
        return {'pending': True}


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.feeds = {k: Feed(k) for k in ('ptz5x', 'ptz20x', 'realsense')}
        self.controller = Controller()
        self.link = MultiViewerLink(self.feeds, self.controller, folder=self.tmp.name, log=lambda *a: None)
        self.addCleanup(self.link.stop)
        self.clients = []
        for _ in range(2):
            a, b = socket.socketpair()
            self.addCleanup(b.close)
            c = TL.Client(self.link, a, ('local', 0))
            c.device = {'name': 'test'}
            self.addCleanup(c.close)
            self.link.clients.append(c)
            self.link.on_auth(c)
            self.clients.append(c)

    def messages(self, c):
        with c.lock:
            return [json.loads(x) for x in c.ctl]

    def test_focus_is_per_viewer_and_does_not_change_global_policy(self):
        a, b = self.clients
        reply = self.link.command(a, {'id': 9, 'op': 'source', 'args': {'kind': 'cam129'}})
        self.assertTrue(reply['ok'])
        self.assertEqual(self.controller.calls, [])
        self.assertEqual(self.link._state(a)['feed_id'], 'ptz20x')
        self.assertEqual(self.link._state(b)['feed_id'], 'ptz5x')
        self.assertEqual(self.messages(a)[-1]['feed_id'], 'ptz20x')
        self.assertEqual(TL.VHDR.unpack_from(a.vid[0])[0], 1)
        self.assertTrue(a.vid[0].endswith(b'ptz20x'))
        self.assertTrue(b.vid[0].endswith(b'ptz5x'))

    def test_reset_clears_only_selected_viewers_and_empty_labels(self):
        a, b = self.clients
        self.link.command(a, {'op': 'source', 'args': {'kind': 'ptz20x'}})
        self.link.publish_labels('ptz20x', {'seq': 8, 'stacks': [{'count': 99}]})
        self.link.reset_feed('ptz20x')
        self.assertEqual(len(a.vid), 0)
        self.assertEqual(len(b.vid), 1)
        labels = [m for m in self.messages(a) if m['t'] == 'labels']
        self.assertEqual(labels[-1]['stacks'], [])
        self.assertEqual([m for m in self.messages(b) if m['t'] == 'labels'][-1]['stacks'], [{'count': 3}])

    def test_commands_target_focus_and_return_real_pending_or_error(self):
        a = self.clients[0]
        self.link.command(a, {'op': 'source', 'args': {'kind': 'realsense'}})
        result = self.link.command(a, {'id': 3, 'op': 'portal', 'args': {'mode': 'all'}})
        self.assertEqual(result, {'t': 'reply', 'id': 3, 'ok': True, 'pending': True})
        self.assertEqual(self.controller.calls[-1], ('realsense', 'portal', {'mode': 'all'}))
        self.assertFalse(self.link.command(a, {'op': 'bogus'})['ok'])
        self.assertFalse(self.link.command(a, {'op': 'source', 'args': {'kind': 'unknown'}})['ok'])
        self.assertNotIn('code', self.link.status(public=True))

    def test_prompt_command_follows_viewer_focus(self):
        a, b = self.clients
        self.link.command(a, {'op': 'source', 'args': {'kind': 'ptz20x'}})
        reply = self.link.command(a, {'id': 8, 'op': 'sam3_prompt', 'args': {'text': 'forceps'}})
        self.assertTrue(reply['ok'])
        self.assertEqual(self.controller.calls[-1], ('ptz20x', 'sam3_prompt', {'text': 'forceps'}))
        self.assertEqual(self.link._state(b)['feed_id'], 'ptz5x')

    def test_replay_snapshot_cannot_cross_focus_change(self):
        a = self.clients[0]
        entered, release = threading.Event(), threading.Event()
        original = self.feeds['ptz5x'].since_key
        def blocked():
            entered.set()
            release.wait(2)
            return original()
        self.feeds['ptz5x'].since_key = blocked
        thread = threading.Thread(target=self.link.start_video, args=(a,))
        thread.start()
        self.assertTrue(entered.wait(1))
        self.link.command(a, {'op': 'source', 'args': {'kind': 'ptz20x'}})
        release.set()
        thread.join(2)
        self.assertEqual(len(a.vid), 1)
        self.assertTrue(a.vid[0].endswith(b'ptz20x'))

    def test_replay_intervening_live_au_preserves_gop_or_waits_for_key(self):
        a = self.clients[0]
        feed = self.feeds['ptz20x']
        original = feed.since_key
        for live_key in (False, True):
            with self.subTest(live_key=live_key):
                self.link.command(a, {'op': 'source', 'args': {'kind': 'ptz5x'}})
                def snapshot_then_publish():
                    snapshot = original()
                    self.link.publish_video('ptz20x', 2, 200, live_key, b'live2')
                    return snapshot
                feed.since_key = snapshot_then_publish
                self.assertTrue(self.link.command(a, {'op': 'source', 'args': {'kind': 'ptz20x'}})['ok'])
                self.link.publish_video('ptz20x', 3, 300, False, b'live3')
                queued = [TL.VHDR.unpack_from(packet)[0] for packet in a.vid]
                # A live keyframe can establish the replacement GOP; a delta
                # without its cached key must wait rather than emit [1, 3].
                self.assertEqual(queued, [2, 3] if live_key else [])
                self.link.publish_video('ptz20x', 4, 400, True, b'key4')
                self.link.publish_video('ptz20x', 5, 500, False, b'live5')
                self.assertEqual([TL.VHDR.unpack_from(packet)[0] for packet in a.vid],
                                 [2, 3, 4, 5] if live_key else [4, 5])

    def test_provider_callbacks_do_not_hold_router_lock(self):
        feed = self.feeds['ptz20x']
        for method in ('state', 'video_info', 'latest_labels', 'since_key'):
            original = getattr(feed, method)
            def checked(original=original):
                entered = threading.Event()
                def publish():
                    self.link.publish_video('ptz5x', 9, 900, True, b'concurrent')
                    entered.set()
                thread = threading.Thread(target=publish)
                thread.start()
                self.assertTrue(entered.wait(.2), 'provider called while router lock held')
                thread.join(1)
                return original()
            setattr(feed, method, checked)
        self.assertTrue(self.link.command(self.clients[0], {'op': 'source', 'args': {'kind': 'ptz20x'}})['ok'])

    def test_two_real_tls_viewers_keep_independent_focus(self):
        self.link._link.port = 0
        self.link.start()
        token = self.link.trust.pair(self.link.trust.code, 'fixture', 'fixture')
        probes = [TL.Probe('127.0.0.1', self.link.port, self.link.trust.fingerprint) for _ in range(2)]
        for p in probes:
            self.addCleanup(p.close)
            p.send({'t': 'hello', 'token': token})
            messages = [p.recv() for _ in range(4)]
            self.assertEqual(messages[0][1]['t'], 'welcome')
            self.assertEqual(messages[-1][1]['au'], b'ptz5x')
        probes[0].send({'t': 'cmd', 'id': 19, 'op': 'source', 'args': {'kind': 'realsense'}})
        switched = [probes[0].recv() for _ in range(5)]
        self.assertEqual(switched[0][1]['feed_id'], 'realsense')
        self.assertEqual(switched[-1][1]['au'], b'realsense')
        self.link.publish_video('ptz5x', 2, 200, False, b'ptz-live')
        self.assertEqual(probes[1].recv()[1]['au'], b'ptz-live')
        self.assertEqual(self.controller.calls, [])

    def test_live_video_and_labels_only_reach_selected_feed(self):
        a, b = self.clients
        self.link.command(a, {'op': 'source', 'args': {'kind': 'ptz20x'}})
        self.link.publish_video('ptz20x', 2, 200, False, b'new')
        self.link.publish_labels('ptz20x', {'seq': 2, 'stacks': []})
        self.assertEqual(len(a.vid), 2)
        self.assertEqual(len(b.vid), 1)
        self.assertEqual([m for m in self.messages(b) if m['t'] == 'labels'][-1]['seq'], 1)


ANDROID = {'hevc': [2560, 1440], 'h264': [2560, 1440]}     # the Lenovo Idea Tab Plus's stated decode limits


class ReducedFeed(Feed):
    """A 4K HEVC feed that also offers a 1080p H.264 stream (the AGX portal's PortalFeed via FeedView)."""
    def __init__(self, name):
        super().__init__(name)
        self.reduced_gop = [(1, 100, True, (name + '-1080p').encode())]
        self.offered, self.demand = True, []
    def video_info(self):
        return dict(codec='hevc', w=3840, h=2160, fps=20, passthrough=True)
    def reduced_video_info(self):
        return dict(codec='h264', w=1920, h=1080, fps=20, matrix='bt601', range='limited',
                    passthrough=False) if self.offered else None
    def reduced_since_key(self):
        return list(self.reduced_gop)
    def set_reduced_viewers(self, n):
        self.demand.append(n)


class ReducedRouterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.feeds = {'ptz5x': ReducedFeed('ptz5x'), 'ptz20x': ReducedFeed('ptz20x'), 'realsense': Feed('realsense')}
        self.link = MultiViewerLink(self.feeds, Controller(), folder=self.tmp.name, log=lambda *a: None)
        self.addCleanup(self.link.stop)

    def viewer(self, decode=None):
        a, b = socket.socketpair()
        self.addCleanup(b.close)
        c = TL.Client(self.link, a, ('local', 0))
        c.device, c.decode = {'name': 'test'}, decode
        self.addCleanup(c.close)
        self.link.clients.append(c)
        self.link.on_auth(c)
        return c

    def welcome(self, c):
        with c.lock:
            return [json.loads(x) for x in c.ctl if json.loads(x).get('t') == 'welcome'][-1]

    def aus(self, c):
        with c.lock:
            return [bytes(x[TL.VHDR.size:]) for x in c.vid]

    def test_capped_viewer_gets_reduced_stream_others_native(self):
        ipad, tab = self.viewer(), self.viewer(ANDROID)
        self.assertEqual(self.welcome(ipad)['video']['codec'], 'hevc')
        self.assertEqual({k: self.welcome(tab)['video'][k] for k in ('codec', 'w', 'h', 'passthrough')},
                         dict(codec='h264', w=1920, h=1080, passthrough=False))
        self.assertEqual(self.aus(ipad), [b'ptz5x'])
        self.assertEqual(self.aus(tab), [b'ptz5x-1080p'])
        self.assertEqual(self.feeds['ptz5x'].demand[-1], 1)
        self.link.publish_video('ptz5x', 2, 200, False, b'native2')
        self.link.publish_reduced_video('ptz5x', 2, 200, False, b'reduced2')
        self.assertEqual(self.aus(ipad), [b'ptz5x', b'native2'])
        self.assertEqual(self.aus(tab), [b'ptz5x-1080p', b'reduced2'])
        self.assertEqual(self.link.status()['feeds']['ptz5x'], dict(viewers=2, reduced=1))

    def test_demand_follows_focus_video_and_disconnect(self):
        tab = self.viewer(ANDROID)
        self.link.command(tab, {'op': 'source', 'args': {'kind': 'ptz20x'}})
        self.assertEqual(self.feeds['ptz5x'].demand[-1], 0)
        self.assertEqual(self.feeds['ptz20x'].demand[-1], 1)
        self.link.command(tab, {'op': 'video', 'args': {'on': False}})
        self.assertEqual(self.feeds['ptz20x'].demand[-1], 0)
        self.link.command(tab, {'op': 'video', 'args': {'on': True}})
        self.assertEqual(self.feeds['ptz20x'].demand[-1], 1)
        tab.close('gone')
        self.assertEqual(self.feeds['ptz20x'].demand[-1], 0)

    def test_feed_without_reduced_stream_keeps_native(self):
        tab = self.viewer(ANDROID)
        self.link.command(tab, {'op': 'source', 'args': {'kind': 'realsense'}})
        self.assertEqual(self.welcome(tab)['video']['codec'], 'h264')       # the plain fixture's own (640x480) video
        self.assertTrue(self.welcome(tab)['video']['passthrough'])
        self.assertEqual(self.aus(tab), [b'realsense'])

    def test_variant_follows_availability(self):
        self.feeds['ptz5x'].offered = False                                  # e.g. its encoder failed on this source
        tab = self.viewer(ANDROID)
        self.assertTrue(self.welcome(tab)['video']['passthrough'])
        self.feeds['ptz5x'].offered = True
        self.link.refresh_variants()
        self.assertFalse(self.welcome(tab)['video']['passthrough'])
        self.assertEqual(self.aus(tab), [b'ptz5x-1080p'])

    def test_reset_keeps_each_viewer_on_its_stream(self):
        ipad, tab = self.viewer(), self.viewer(ANDROID)
        self.link.reset_feed('ptz5x')
        self.assertTrue(self.welcome(ipad)['video']['passthrough'])
        self.assertFalse(self.welcome(tab)['video']['passthrough'])
        self.link.publish_reduced_video('ptz5x', 3, 300, True, b'key3')
        self.assertEqual(self.aus(tab), [b'key3'])
        self.assertEqual(self.aus(ipad), [])


class TabletStructureTests(unittest.TestCase):
    def test_video_only_state_has_explicit_inference_disabled_copy(self):
        root = Path(__file__).resolve().parents[1]
        cpp = (root / 'tablet/app/viewmodel.cpp').read_text()
        self.assertIn('Inference disabled for this feed', cpp)
        self.assertIn('Cloud inference is disabled for this feed', cpp)

    def test_portal_controls_are_declarative_and_cpp_bound(self):
        root = Path(__file__).resolve().parents[1]
        qml = (root / 'tablet/app/qml/MainView.qml').read_text()
        cpp = (root / 'tablet/app/backend.cpp').read_text()
        for name in ('viewRealSense', 'viewPtz5x', 'viewPtz20x', 'modeSingle', 'modePriority', 'modeAll',
                     'priorityRealSense', 'priorityPtz5x', 'priorityPtz20x', 'primaryNative', 'primary1080p',
                     'primary720p', 'preview720p', 'preview480p', 'inferRealSense', 'inferPtz5x', 'inferPtz20x'):
            self.assertIn('objectName: "' + name + '"', qml)
            self.assertIn('"' + name + '"', cpp)
        self.assertIn('visible: backend.ui.portalVisible', qml)
        self.assertNotRegex(qml, r'on[A-Z]\w*\s*:|function\s*\(')
        self.assertIn('portalStatus', qml)
        self.assertIn('portalFeeds', qml)


if __name__ == '__main__':
    unittest.main()
