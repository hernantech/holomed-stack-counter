import errno
import json
import os
import socket
import struct
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from offload import protocol as P
from offload.transport import WorkerServer


def stream(epoch=0):
    return dict(v=1, stream_id='cam102', session_id='d07c3ea4-6cdc-47d7-9448-604118964128', config_epoch=epoch,
                codec='h264', width=64, height=48, fps=20, frame=dict(width=1920, height=1080),
                settings=dict(power='running', mask_model='seg7_432', counter_heads='pool_v1', counter=True,
                              masks=True, min_rings=4, n=9, count_period=0., mask_period=2., device='cuda'))


def meta(seq=0):
    return dict(stream_id=stream()['stream_id'], session_id=stream()['session_id'], config_epoch=0,
                seq=seq, capture_monotonic_us=1000+seq, keyframe=seq == 0)


class ProtocolTests(unittest.TestCase):
    def test_partial_read_and_video_roundtrip(self):
        a, b = socket.socketpair()
        try:
            data = json.dumps({'v': 1}).encode()
            wire = struct.pack('!I', len(data)+1)+b'\x01'+data
            t = threading.Thread(target=lambda: [a.sendall(bytes([x])) for x in wire]); t.start()
            self.assertEqual(P.recv_message(b), ('json', {'v': 1})); t.join()
            P.send_video(a, meta(), b'\0\0\0\1abc')
            self.assertEqual(P.recv_message(b), ('video', (meta(), b'\0\0\0\1abc')))
        finally:
            a.close(); b.close()

    def test_transient_would_block_mid_frame_preserves_framing(self):
        payload = b'{"v":1}'
        wire = struct.pack('!I', len(payload)+1) + b'\x01' + payload
        sock = Mock()
        sock.gettimeout.return_value = 8.
        sock.recv.side_effect = [wire[:2], BlockingIOError(errno.EAGAIN, 'try again'),
                                 wire[2:4], wire[4:5], wire[5:8],
                                 BlockingIOError(errno.EWOULDBLOCK, 'try again'), wire[8:]]
        with patch.object(time, 'sleep') as sleep:
            self.assertEqual(P.recv_message(sock), ('json', {'v': 1}))
        self.assertEqual(sleep.call_count, 2)
        self.assertTrue(all(0 < call.args[0] <= .01 for call in sleep.call_args_list))
        sock.settimeout.assert_not_called()  # The concurrent writer shares this socket.

    def test_transient_read_retries_expire_without_extending_deadline(self):
        sock = Mock()
        sock.gettimeout.return_value = .025
        sock.recv.side_effect = BlockingIOError(errno.EAGAIN, 'try again')
        now = [10.]
        def sleep(seconds): now[0] += seconds
        with patch.object(time, 'monotonic', side_effect=lambda: now[0]), \
             patch.object(time, 'sleep', side_effect=sleep) as pause:
            with self.assertRaises(socket.timeout): P._read(sock, 4)
        self.assertAlmostEqual(now[0], 10.025)
        self.assertGreaterEqual(pause.call_count, 2)
        self.assertLessEqual(sock.recv.call_count, 4)
        sock.settimeout.assert_not_called()

    def test_transient_read_keeps_nonblocking_and_fatal_errors_visible(self):
        for timeout, error in [(0., BlockingIOError(errno.EAGAIN, 'would block')),
                               (8., BlockingIOError(errno.EBADF, 'bad descriptor')),
                               (8., OSError(errno.ECONNRESET, 'reset')),
                               (8., socket.timeout('timed out'))]:
            with self.subTest(timeout=timeout, error=error):
                sock = Mock()
                sock.gettimeout.return_value = timeout
                sock.recv.side_effect = error
                with patch.object(time, 'sleep') as sleep:
                    with self.assertRaises(type(error)) as raised: P._read(sock, 4)
                self.assertIs(raised.exception, error)
                sleep.assert_not_called()
        sock = Mock()
        sock.gettimeout.return_value = 8.
        sock.recv.side_effect = [b'a', BlockingIOError(errno.EAGAIN, 'try again'), b'']
        with patch.object(time, 'sleep'):
            with self.assertRaisesRegex(ConnectionError, 'truncated worker frame'): P._read(sock, 4)

    def test_rejects_limits_truncation_and_nonfinite(self):
        for wire in (struct.pack('!I', P.MAX_AU + P.MAX_METADATA + 99),
                     struct.pack('!I', 4)+b'\x01{}',
                     struct.pack('!I', 10)+b'\x01{"x":NaN}'):
            a, b = socket.socketpair()
            try:
                a.sendall(wire); a.shutdown(socket.SHUT_WR)
                with self.assertRaises((ValueError, ConnectionError)):
                    P.recv_message(b)
            finally:
                a.close(); b.close()
        with self.assertRaises(ValueError): P.validate_stream(dict(stream(), fps=True))
        with self.assertRaises(ValueError): P.validate_stream(dict(stream(), settings={}))

    def test_sam3_prompt_validation_and_legacy_stream(self):
        self.assertNotIn('sam3_prompt', P.validate_stream(stream())['settings'])
        descriptor = stream()
        descriptor['settings']['sam3_prompt'] = '  surgical forceps  '
        self.assertEqual(P.validate_stream(descriptor)['settings']['sam3_prompt'], 'surgical forceps')
        self.assertEqual(descriptor['settings']['sam3_prompt'], '  surgical forceps  ')
        cmd = dict(id=7, feed_id='ptz5x', op='sam3_prompt', args={'text': '  forceps  '})
        self.assertEqual(P.validate_command(cmd)['args']['text'], 'forceps')
        self.assertEqual(cmd['args']['text'], '  forceps  ')
        self.assertEqual(P.validate_sam3_prompt('x' * 256), 'x' * 256)
        for invalid in (None, 12, [], '', '   ', 'x' * 257):
            descriptor['settings']['sam3_prompt'] = invalid
            with self.assertRaises(ValueError): P.validate_stream(descriptor)
            with self.assertRaises(ValueError): P.validate_command(dict(cmd, args={'text': invalid}))

    def test_token_permissions_and_length(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'token')
            with open(path, 'w') as f: f.write('a'*64+'\n')
            os.chmod(path, 0o600)
            self.assertEqual(P.load_token(path), 'a'*64)
            os.chmod(path, 0o644)
            with self.assertRaises(ValueError): P.load_token(path)

    def test_server_auth_single_worker_and_stream_replay(self):
        # TLS socket behavior is exercised separately with a real local certificate.
        class Context:
            def wrap_socket(self, sock, **kw): return sock
        events=[]
        server = WorkerServer('127.0.0.1', 0, Context(), 'a'*64, lambda r: None, events.append).start()
        server.set_stream(stream()); server.publish(meta(), b'\0\0\0\1abc')
        a = socket.create_connection(('127.0.0.1', server.port)); a.settimeout(2)
        b = None
        try:
            P.send_message(a, dict(type='hello', v=1, token='a'*64, worker_id='first'))
            self.assertEqual(P.recv_message(a)[1]['type'], 'welcome')
            self.assertEqual(P.recv_message(a)[1]['stream'], stream())
            self.assertEqual(P.recv_message(a)[0], 'video')
            b = socket.create_connection(('127.0.0.1', server.port)); b.settimeout(2)
            P.send_message(b, dict(type='hello', v=1, token='a'*64, worker_id='second'))
            self.assertEqual(P.recv_message(b)[1]['type'], 'error')
            self.assertEqual(server.status()['worker_id'], 'first')
        finally:
            a.close()
            if b: b.close()
            server.stop()

class BackpressureTests(unittest.TestCase):
    def test_queue_limits_and_stream_flush(self):
        from offload.transport import _Connection
        a, b = socket.socketpair()
        try:
            c = _Connection(a, 'test')
            with patch.object(P, 'MAX_AUS', 2), patch.object(P, 'MAX_QUEUE_BYTES', 5):
                self.assertTrue(c.publish(meta(0), b'xx'))
                self.assertTrue(c.publish(meta(1), b'xx'))
                self.assertFalse(c.publish(meta(2), b'x'))
                c.stream(stream(1))
                self.assertEqual(c.nbytes, 0)
                self.assertTrue(c.publish(meta(0), b'xxxxx'))
                self.assertFalse(c.publish(meta(1), b'x'))
        finally: a.close(); b.close()

    def test_viewer_or_wrong_token_cannot_authenticate(self):
        class Context:
            def wrap_socket(self, sock, **kw): return sock
        server = WorkerServer('127.0.0.1', 0, Context(), 'a'*64, lambda r: None).start()
        try:
            for hello in (dict(type='hello', v=1, token='viewer', worker_id='viewer'),
                          dict(type='result', result={})):
                sock = socket.create_connection(('127.0.0.1', server.port)); sock.settimeout(2)
                try:
                    P.send_message(sock, hello)
                    self.assertEqual(P.recv_message(sock)[1]['type'], 'error')
                finally: sock.close()
                self.assertFalse(server.status()['connected'])
        finally: server.stop()

class LabelValidationTests(unittest.TestCase):
    def test_rejects_renderer_crashing_label_types_and_bad_polygons(self):
        result=dict(meta(),v=1,frame=dict(width=1920,height=1080),stacks=[],instances=[],classes={},t_ms={},
                    n_inst=0,counter=False,mask_model='synthetic',counter_heads='synthetic',uid='test')
        P.validate_result(result)
        for change in (dict(stacks='bad'),dict(instances=[False]),dict(classes=[]),dict(n_inst=True),
                       dict(counter=1),dict(mask_model=''),dict(uid=[]),
                       dict(stacks=[dict(polys=[[[0,1,2]]])])):
            with self.assertRaises(ValueError,msg=str(change)): P.validate_result(dict(result,**change))

    def test_requires_renderer_fields_on_nonempty_label_rows(self):
        result=dict(meta(),v=1,frame=dict(width=1920,height=1080),stacks=[],instances=[],classes={},t_ms={},
                    n_inst=1,counter=True,mask_model='seg7_432',counter_heads='pool_v1',uid=1)
        polygon=[[[1,1],[12,1],[12,12],[1,12]]]
        instance=dict(class_id=2,name='forcep',score=.8,xyxy=[1,1,12,12],polys=polygon)
        stack=dict(track=1,shown=3,occluded=False,skipped=False,polys=polygon)
        valid=dict(result,instances=[instance],stacks=[stack])
        self.assertIs(P.validate_result(valid),valid)
        malformed_instances=[{}]
        for field in ('class_id','name','score','xyxy','polys'):
            malformed_instances.append({k:v for k,v in instance.items() if k!=field})
        for change in (dict(class_id=True),dict(class_id='2'),dict(class_id=-1),dict(name=[]),dict(name=''),
                       dict(score='0.8'),dict(score=True),dict(score=float('inf')),dict(xyxy=[1,2,3]),
                       dict(xyxy=[1,2,3,False]),dict(xyxy=[1,2,3,float('nan')]),dict(xyxy=[1,2,3,1e300]),dict(polys=None),
                       dict(polys=[[[1e300,0]]])):
            malformed_instances.append(dict(instance,**change))
        for row in malformed_instances:
            with self.subTest(instance=row), self.assertRaises(ValueError):
                P.validate_result(dict(result,instances=[row]))
        for row in ({},dict(polys=polygon),dict(stack,track='1'),dict(stack,track=True),dict(stack,track=-1),
                    dict(stack,skipped='false'),dict(stack,occluded=[]),dict(stack,shown={})):
            with self.subTest(stack=row), self.assertRaises(ValueError):
                P.validate_result(dict(result,stacks=[row]))
        # Empty arrays remain valid for synthetic/reset records.
        P.validate_result(dict(result,n_inst=0))
        import os
        import sys
        gui=os.path.join(os.path.dirname(os.path.dirname(__file__)),'mac','gui')
        if gui not in sys.path: sys.path.insert(0,gui)
        import overlay_draw
        layer,mask,heat,tags=overlay_draw.render_record(valid,1920,1080,{'instances','outlines','counts'})
        self.assertEqual(layer.shape,(1080,1920,3))
        self.assertTrue(mask.any())
        self.assertEqual(tags[0]['text'],'3')
