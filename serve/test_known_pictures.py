"""Pictures that were read before need no turn of the engine: a chat sends all its old pictures with every message, and
while another user's answer runs, each wait for a turn is seconds (Service._pictures_known, Vision.encoded_all).

    python -m unittest serve.test_known_pictures -v
"""
import base64
import io
import tempfile
import threading
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, Vision

ROOT = Path(__file__).resolve().parents[1]


def picture(shade):
    from PIL import Image
    f = io.BytesIO()
    Image.new("RGB", (32, 32), (shade, 0, 0)).save(f, "PNG")
    return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()


class Encoder(Vision):
    """The real cache in front of an encoder process that answers at once."""

    def __init__(self, folder):
        self.dir, self.lock, self.cache, self.encodes = Path(folder), threading.Lock(), {}, 0
        self.last_used, self.lazy_vision, self.elastic, self.proc = 0.0, False, False, self
        self.stdin = self

    def alive(self):
        return True

    def write(self, line):
        self.encodes += 1
        (self.dir / line.split()[-1]).write_bytes(b"SVE1" + bytes(12))

    def flush(self):
        pass

    def _readline(self, *a, **k):
        return "OK 3\n"


class Known(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        tok = ByteTokenizer()
        self.vision = Encoder(d.name)
        self.svc = Service(MockEngine(tok, "x"), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=self.vision)

    def ready(self, messages, wait):
        """Is the request ready for the engine within `wait` seconds?"""
        done, gone, out = threading.Event(), threading.Event(), []

        def go():
            try:
                out.append(self.svc.prepare(messages, None, {}, cancel=gone))
                self.svc.drop_embeddings()
            except Exception as e:  # noqa: BLE001 - shown below
                out.append(e)
            done.set()
        t = threading.Thread(target=go, daemon=True)
        t.start()
        ok = done.wait(wait)
        gone.set()
        t.join(10)
        if ok and isinstance(out[0], Exception):
            raise out[0]
        return ok

    def users(self, *shades):
        return [{"role": "user", "content": [{"type": "text", "text": "what is it"}] +
                 [{"type": "image", "source": picture(s)} for s in shades]}]

    def tools(self, *shades):
        return [{"role": "user", "content": "look"}] + [
            {"role": "tool", "content": [{"type": "image", "source": picture(s)}]} for s in shades]

    def check(self, chat):
        self.assertTrue(self.ready(chat(10, 20), 10))
        self.assertEqual(self.vision.encodes, 2)
        with self.svc.fifo:                                     # another answer has the engine
            self.assertTrue(self.ready(chat(10, 20), 5), "two known pictures waited for the engine's turn")
            self.assertFalse(self.ready(chat(10, 20, 30), 0.5), "a new picture went to the encoder beside a running answer")
        self.assertEqual(self.vision.encodes, 2)
        self.assertTrue(self.ready(chat(10, 20, 30), 10))
        self.assertEqual(self.vision.encodes, 3)

    def test_a_users_pictures(self):
        self.check(self.users)

    def test_a_tools_pictures(self):
        self.check(self.tools)

    def test_a_file_that_is_gone_is_not_known(self):
        self.assertTrue(self.ready(self.users(10), 10))
        src = [picture(10)]
        path, n = self.vision.encoded_all(src)[0]
        self.assertEqual(n, 3)
        path.unlink()
        self.assertIsNone(self.vision.encoded_all(src))

    def test_low_detail_is_another_picture(self):
        self.vision.DETAIL_TOKENS = {"low": 256}
        self.assertTrue(self.ready(self.users(10), 10))
        self.assertIsNone(self.vision.encoded_all([picture(10)], ["low"]))
        self.assertIsNotNone(self.vision.encoded_all([picture(10)], ["high"]))


if __name__ == "__main__":
    unittest.main()
