"""SerializedTLS: one TLS socket used by a reader and a writer thread at once (the worker link, both ends)."""
import hashlib
import os
import random
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import time
import unittest

from offload import protocol as P
from test_offload_protocol import meta


def make_cert(folder):
    cert, key = os.path.join(folder, 'cert.pem'), os.path.join(folder, 'key.pem')
    subprocess.run(['openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-keyout', key, '-out', cert,
                    '-days', '1', '-subj', '/CN=holomed-test'], check=True, capture_output=True, timeout=60)
    return cert, key


@unittest.skipUnless(shutil.which('openssl'), 'requires openssl')
class SerializedTLSTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.cert, cls.key = make_cert(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def pair(self, timeout=5., bufsize=None):
        """A connected TLS pair over loopback, both ends wrapped like the worker link's.
        bufsize: small kernel socket buffers, so writers keep hitting EAGAIN while the other thread reads."""
        server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        server_ctx.load_cert_chain(self.cert, self.key)
        client_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        client_ctx.check_hostname, client_ctx.verify_mode = False, ssl.CERT_NONE
        listener = socket.create_server(('127.0.0.1', 0))
        accepted = {}

        def small(sock):
            if bufsize:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, bufsize)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, bufsize)
            return sock
        small(listener)

        def accept():
            raw, _ = listener.accept()
            small(raw).settimeout(5.)
            accepted['sock'] = server_ctx.wrap_socket(raw, server_side=True)
        thread = threading.Thread(target=accept)
        thread.start()
        raw = small(socket.socket())
        raw.settimeout(5.)
        raw.connect(listener.getsockname())
        client = client_ctx.wrap_socket(raw, server_hostname='localhost')
        thread.join(5)
        listener.close()
        server, client = P.serialize_tls(accepted['sock']), P.serialize_tls(client)
        for s in (server, client):
            self.assertIsInstance(s, P.SerializedTLS)
            s.settimeout(timeout)
            self.addCleanup(s.close)
        return server, client

    def test_concurrent_reader_and_writer_on_both_ends(self):
        self.stress(self.pair(timeout=20.), n=300, max_json=200_000, max_au=600_000)

    def test_concurrent_reader_and_writer_with_full_socket_buffers(self):
        # Small kernel buffers and slightly slow readers: each writer keeps hitting EAGAIN while the
        # other thread of the same end is inside an SSL read (the worker link's real pattern).
        self.stress(self.pair(timeout=20., bufsize=16384), n=400, max_json=40_000, max_au=120_000, read_pause=.0005)

    def stress(self, ends, n, max_json, max_au, read_pause=0.):
        server, client = ends
        errors, got = [], {'server': [], 'client': []}

        def payloads(seed):
            rng = random.Random(seed)
            for i in range(n):
                if rng.random() < .5:
                    yield 'json', dict(type='result', i=i, blob='x' * rng.randrange(0, max_json))
                else:
                    yield 'video', (meta(i), rng.randbytes(rng.randrange(1, max_au)))

        def writer(sock, seed):
            try:
                for kind, item in payloads(seed):
                    P.send_message(sock, item) if kind == 'json' else P.send_video(sock, *item)
            except Exception as exc:
                errors.append(('writer', seed, repr(exc)))

        def reader(sock, name, seed):
            try:
                for kind, item in payloads(seed):
                    rkind, payload = P.recv_message(sock)
                    if (rkind, payload if kind == 'json' else (payload[0], hashlib.sha256(payload[1]).digest())) != \
                            (kind, item if kind == 'json' else (item[0], hashlib.sha256(item[1]).digest())):
                        errors.append(('mismatch', name, kind))
                        return
                    got[name].append(kind)
                    if read_pause:
                        time.sleep(read_pause)
            except Exception as exc:
                errors.append(('reader', name, repr(exc)))
        threads = [threading.Thread(target=writer, args=(client, 1)), threading.Thread(target=reader, args=(server, 'server', 1)),
                   threading.Thread(target=writer, args=(server, 2)), threading.Thread(target=reader, args=(client, 'client', 2))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(120)
        self.assertEqual(errors, [])
        self.assertEqual((len(got['server']), len(got['client'])), (n, n))

    def test_idle_blocked_reader_never_holds_up_the_writer(self):
        server, client = self.pair(timeout=30.)
        blocked = threading.Thread(target=lambda: self.assertRaises(Exception, P.recv_message, client), daemon=True)
        blocked.start()  # waits for data that never comes (until the cleanup closes the socket)
        time.sleep(.2)
        received = []
        sink = threading.Thread(target=lambda: received.extend(P.recv_message(server) for _ in range(20)))
        sink.start()
        started = time.monotonic()
        for i in range(20):
            P.send_video(client, meta(i), b'v' * 200_000)
        sink.join(10)
        self.assertEqual(len(received), 20)
        self.assertLess(time.monotonic() - started, 5)

    def test_recv_times_out_like_a_blocking_socket(self):
        server, client = self.pair(timeout=.3)
        started = time.monotonic()
        with self.assertRaises(socket.timeout):
            P.recv_message(client)
        self.assertLess(time.monotonic() - started, 2)

    def test_send_times_out_when_the_peer_stops_reading(self):
        server, client = self.pair(timeout=.5)
        with self.assertRaises(socket.timeout):
            for i in range(200):  # ~ 1.6 GB offered; the peer never reads
                P.send_video(client, meta(i), b'v' * 8_000_000)

    def test_shutdown_from_another_thread_unblocks_the_reader(self):
        server, client = self.pair(timeout=30.)
        outcome = []

        def read():
            try:
                P.recv_message(client)
            except (OSError, ValueError, ConnectionError) as exc:
                outcome.append(type(exc))
        reader = threading.Thread(target=read)
        reader.start()
        time.sleep(.2)
        started = time.monotonic()
        client.shutdown(socket.SHUT_RDWR)
        reader.join(5)
        self.assertFalse(reader.is_alive())
        self.assertEqual(len(outcome), 1)
        self.assertLess(time.monotonic() - started, 2)

    def test_peer_close_is_end_of_stream(self):
        server, client = self.pair()
        P.send_message(server, dict(type='ping'))
        server.shutdown(socket.SHUT_RDWR)
        server.close()
        self.assertEqual(P.recv_message(client), ('json', dict(type='ping')))
        with self.assertRaises((ConnectionError, OSError)):
            P.recv_message(client)

    def test_plain_sockets_pass_through(self):
        a, b = socket.socketpair()
        try:
            self.assertIs(P.serialize_tls(a), a)
        finally:
            a.close()
            b.close()


if __name__ == '__main__':
    unittest.main()
