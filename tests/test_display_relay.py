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


