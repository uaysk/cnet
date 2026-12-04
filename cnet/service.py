"""Bounded CPU inference and a dashboard for an explicitly supplied fixture directory."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import torch

from .calibration import apply_q90
from .fit import CnetForecast
from .panel import Panel
from .workflow import predict

MODEL = 'cnet'
INPUT = dict(name='ORIGIN_EPOCH', datatype='INT64', shape=[1])
HEALTH = {'/v2/health/live', '/v2/health/ready', '/v2/models/cnet/ready', '/v2/models/cnet/versions/1/ready'}


class ForecastEngine:
    def __init__(self, artifact):
        artifact = Path(artifact)
        torch.set_num_threads(1)
        saved = torch.load(artifact / 'weights.pt', map_location='cpu', weights_only=True)
        folder = artifact / 'panel'
        splits = []
        for split in ('train', 'validation', 'test'):
            with np.load(folder / f'{split}.npz', allow_pickle=False) as batch:
                splits.append((batch['ids'], batch['anchors']))
        indices = np.concatenate([row[0] for row in splits])
        anchors = np.concatenate([row[1] for row in splits])
        self.panel = Panel(folder, torch.device('cpu'), forecast_anchors=(indices, anchors))
        if self.panel.meta != saved['meta']:
            raise ValueError('checkpoint and fixture schemas differ')
        self.clock = np.load(folder / 'clock.npy', allow_pickle=False)
        self.offset = np.array(saved['offset'])
        self.model = CnetForecast(self.panel.meta, saved['recipe'])
        self.model.load_state_dict(saved['state'])
        self.model.eval()
        self.burn = saved['recipe']['burn']
        self.entities = self.panel.meta['nodes'] + self.panel.meta['workloads']
        self.targets = [row['name'] for row in self.panel.meta['targets']]
        self.shape = [len(self.entities), len(self.targets)]
        self.columns = [dict(name=name, datatype='FP32', shape=self.shape) for name in ('Q50', 'Q90')]
        self.history = read_history(artifact / 'forecasts.json')
        self.latest = int(self.clock[-1])

    def infer(self, epoch):
        if type(epoch) is not int:
            raise ValueError('ORIGIN_EPOCH must be an integer')
        row = int(np.searchsorted(self.clock, epoch))
        if row == len(self.clock) or self.clock[row] != epoch or row < self.burn:
            raise ValueError('timestamp was not found within the fixture inference range')
        q50, raw_q90 = predict(self.model, self.panel, [row], 'validation', burn=self.burn)
        q90 = apply_q90(q50, raw_q90, self.offset)
        return [dict(**meta, data=value.astype(np.float32).ravel().tolist())
                for meta, value in zip(self.columns, (q50, q90), strict=True)]


def read_history(path):
    with path.open('rb') as source:
        raw = source.read(16 * 1024 * 1024 + 1)
    if len(raw) > 16 * 1024 * 1024:
        raise ValueError('the dashboard fixture is larger than 16 MiB')
    return json.loads(raw)


def handler(engine):
    page = Path(__file__).with_name('dashboard.html').read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body=None, mime='application/json'):
            self.send_response(status)
            if body is not None:
                raw = body if isinstance(body, bytes) else json.dumps(body, allow_nan=False).encode()
                self.send_header('Content-Type', mime)
                self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            if body is not None:
                self.wfile.write(raw)

        def do_GET(self):
            path = urlsplit(self.path)
            if path.path in HEALTH:
                self.reply(200)
            elif path.path in ('/v2/models/cnet', '/v2/models/cnet/versions/1'):
                self.reply(200, dict(name=MODEL, versions=['1'], platform='pytorch',
                                     inputs=[INPUT], outputs=engine.columns))
            elif path.path == '/v2':
                self.reply(200, dict(name='CNET fixture', version='1', extensions=[]))
            elif path.path == '/':
                self.reply(200, page, 'text/html; charset=utf-8')
            elif path.path == '/api/catalog':
                self.reply(200, dict(entities=engine.entities, targets=engine.targets, latest=engine.latest))
            elif path.path == '/api/forecasts':
                try:
                    query = parse_qs(path.query, max_num_fields=4)
                except ValueError:
                    self.reply(400, dict(error='invalid series query'))
                    return
                entity = query.get('entity', [engine.entities[0]])[0]
                target = query.get('target', [engine.targets[0]])[0]
                rows = [row for row in engine.history if row['entity'] == entity and row['target'] == target]
                self.reply(200, rows[-288:])
            else:
                self.reply(404, dict(error='unknown endpoint'))

        def do_POST(self):
            if self.path not in ('/v2/models/cnet/infer', '/v2/models/cnet/versions/1/infer'):
                self.reply(404, dict(error='unknown endpoint'))
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 4096:
                    raise ValueError('invalid body size')
                payload = json.loads(self.rfile.read(size))
                item, = payload['inputs']
                if any(item.get(key) != value for key, value in INPUT.items()):
                    raise ValueError('expected one INT64 ORIGIN_EPOCH input of shape [1]')
                epoch, = item['data']
                result = dict(model_name=MODEL, model_version='1', outputs=engine.infer(epoch))
                if isinstance(payload.get('id'), str):
                    result['id'] = payload['id']
                self.reply(200, result)
            except (KeyError, TypeError, ValueError):
                self.reply(400, dict(error='invalid forecast request'))

    return Handler


def serve(artifact, bind='127.0.0.1', port=8080):
    engine = ForecastEngine(artifact)
    with HTTPServer((bind, port), handler(engine)) as server:
        server.serve_forever()
