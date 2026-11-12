"""Display/action relay contracts, exercised over local worker links."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future
from unittest.mock import patch

from offload import protocol as P
from offload.transport import WorkerServer
from offload.worker import _Outbox, run
from offload.inference import InferenceEngine
from offload.cloud_portal import CloudPortal
from offload.viewer_portal import MultiViewerLink
from test_engine_bridge import until
from test_offload_protocol import stream
import test_offload_portal as portal_fixtures
import test_offload_viewer_portal as viewer_fixtures

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / 'tests/fixtures/display'
SCRATCH = ROOT / '.tmx/2026-11-12T102945_deployment-display-server_codex-45-deployment_by-deployment-bd/scratch'


class Context:
    def wrap_socket(self, sock, **kw):
        return sock


class ProtocolActionTests(unittest.TestCase):
    def test_values_feed_and_ids_are_validated(self):
        for args in ({'id': 'x'}, {'id':'x', 'feed':None}, {'id':'x', 'value':12}, {'id':'x','value':'hello'}):
            self.assertEqual(P.validate_action_args(args), args)
        for args, why in [({'id':'Bad Id'}, 'action id'), ({'id':'x', 'feed':False}, 'feed'),
                          ({'id':'x', 'value':True}, 'value'), ({'id':'x', 'value':float('nan')}, 'value'),
                          ({'id':'x', 'value':None}, 'value')]:
            with self.assertRaisesRegex(ValueError, why): P.validate_action_args(args)
        with self.assertRaises(ValueError): P.validate_action_reply(dict(type='action_reply', id='x', ok=1))


class ActionRelayTests(unittest.TestCase):
    def setUp(self):
        self.server = WorkerServer('127.0.0.1', 0, Context(), 'a'*64, lambda _:None).start()
        self.server.set_stream(stream())
        self.addCleanup(self.server.stop)

    def connect(self, caps=('display',)):
        sock = socket.create_connection(('127.0.0.1', self.server.port), timeout=2)
        self.addCleanup(sock.close)
        P.send_message(sock, dict(type='hello', v=1, worker_id='test', token='a'*64, caps=list(caps)))
        self.assertEqual(P.recv_message(sock)[1]['type'], 'welcome')
        self.assertEqual(P.recv_message(sock)[1]['type'], 'stream')
        return sock

    def ask(self, *args, **kwargs):
        future = Future()
        def call():
            try: future.set_result(self.server.request_action(*args, **kwargs))
            except Exception as exc: future.set_exception(exc)
        thread = threading.Thread(target=call, daemon=True)
        thread.start()
        self.addCleanup(lambda: thread.join(3))
        return future

    def test_action_reaches_the_worker_and_the_reply_comes_back(self):
        sock = self.connect(); pending = self.ask('ptz5x', 'vote.recount'); got = P.recv_message(sock)[1]
        self.assertEqual({k:v for k,v in got.items() if k != 'id'}, dict(type='action', feed_id='ptz5x', action='vote.recount'))
        P.send_message(sock, dict(type='action_reply', id=got['id'], ok=True, message='Counting again'))
        self.assertEqual(pending.result(2), {'message':'Counting again'})

    def test_value_null_feed_and_refusal(self):
        sock=self.connect(); pending=self.ask(None,'rule.set_expected',12); got=P.recv_message(sock)[1]
        self.assertEqual((got['feed_id'],got['value']),(None,12))
        P.send_message(sock,dict(type='action_reply',id=got['id'],ok=False,error='no handler for this action'))
        with self.assertRaisesRegex(ValueError,'no handler for this action'):pending.result(2)

    def test_action_without_worker_or_with_an_old_worker_fails_fast(self):
        started=time.monotonic()
        with self.assertRaisesRegex(ValueError,'no worker is connected'):self.server.request_action('ptz5x','x')
        sock=self.connect(caps=())
        with self.assertRaisesRegex(ValueError,'does not support actions'):self.server.request_action('ptz5x','x')
        self.assertLess(time.monotonic()-started,1)
        sock.settimeout(.3)
        with self.assertRaises(TimeoutError):P.recv_message(sock)

    def test_action_times_out_and_frees_the_slot(self):
        self.connect()
        for _ in range(10):
            with self.assertRaisesRegex(ValueError,'did not answer'):self.server.request_action('ptz5x','x',timeout=.05)

    def test_disconnect_fails_waiters(self):
        sock=self.connect(); pending=self.ask('ptz5x','x'); P.recv_message(sock)
        sock.close()
        with self.assertRaisesRegex(ValueError,'disconnected'):pending.result(1)

