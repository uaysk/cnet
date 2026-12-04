from contextlib import closing
from http.server import HTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from cnet.service import ForecastEngine, handler
from cnet.workflow import run


class ServiceTests(unittest.TestCase):
    def test_loopback(self):
        with TemporaryDirectory() as location:
            output = Path(location) / 'run'
            run(output, epochs=1)
            engine = ForecastEngine(output)
            with HTTPServer(('127.0.0.1', 0), handler(engine)) as server:
                worker = Thread(target=server.serve_forever, daemon=True)
                worker.start()
                address = f'http://127.0.0.1:{server.server_port}'
                try:
                    with closing(urlopen(address + '/v2/health/ready', timeout=3)) as response:
                        self.assertEqual(response.status, 200)
                    with closing(urlopen(address + '/v2/models/cnet', timeout=3)) as response:
                        meta = json.load(response)
                    payload = dict(inputs=[dict(**meta['inputs'][0], data=[engine.latest])])
                    request = Request(address + '/v2/models/cnet/infer', data=json.dumps(payload).encode())
                    with closing(urlopen(request, timeout=3)) as response:
                        result = json.load(response)
                    low, high = (column['data'] for column in result['outputs'])
                    self.assertEqual(len(low), len(engine.entities) * len(engine.targets))
                    self.assertTrue(all(a <= b for a, b in zip(low, high, strict=True)))
                    with closing(urlopen(address + '/', timeout=3)) as response:
                        self.assertIn(b'forecast explorer', response.read())
                    with closing(urlopen(address + '/api/forecasts', timeout=3)) as response:
                        points = json.load(response)
                        self.assertGreater(points[0]['target_epoch'], points[0]['origin'])
                    bad = Request(address + '/v2/models/cnet/infer', data=b'{}')
                    with self.assertRaises(HTTPError) as error:
                        urlopen(bad, timeout=3)
                    self.assertEqual(error.exception.code, 400)
                finally:
                    server.shutdown()
                    worker.join(timeout=3)
