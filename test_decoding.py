import ast
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from threading import Thread
import unittest
from unittest.mock import patch

import torch

from decode import accept, generate, pack, propose
from examples import END, PROMPT, SOURCE, prompt, text
from mirai import MODEL, benchmark, measure
from model import DEPTH, train


class Verification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.models = train()

    def test_answers_and_pass_accounting(self):
        for case in ("ascending", "descending"):
            expected = SOURCE if case == "ascending" else SOURCE.replace("<=", ">=")
            baseline = None
            for mode in ("greedy", "chain", "tree"):
                with self.subTest(case=case, mode=mode):
                    calls = []
                    hook = self.models[0].register_forward_hook(lambda *_: calls.append(1))
                    try:
                        output, stats = generate(self.models, mode, case, 160, 6, 4, 3, True)
                    finally:
                        hook.remove()
                    baseline = baseline or output
                    self.assertEqual(output, baseline)
                    self.assertEqual(text(output), expected)
                    ast.parse(text(output))
                    self.assertEqual(output[-1], END)
                    self.assertEqual(len(calls), stats["decode_calls"] + 1)
                    rounds = stats["rounds"]
                    self.assertEqual(sum(len(r["emitted"]) for r in rounds), len(output) - 1)
                    self.assertEqual(sum(r["accepted"] for r in rounds), stats["accepted_nodes"])
                    self.assertEqual(sum(len(r["paths"]) for r in rounds), stats["draft_nodes"])
                    self.assertTrue(all(len(r["paths"]) <= 3 * DEPTH for r in rounds))
                    if mode == "greedy":
                        self.assertEqual(stats["tokens_per_decode_call"], 1)
                        self.assertIsNone(stats["accepted_share"])
                    else:
                        self.assertGreater(stats["accepted_nodes"], 0)

    def test_packed_paths_match_independent_causal_passes(self):
        prefix = prompt("ascending")
        paths = [(3,), (4,), (3, 5), (4, 5), (3, 5, 6)]
        inputs, indices = pack(prefix, paths)
        self.assertFalse(inputs[-1][indices[(4, 5)], indices[(3,)]])
        target = self.models[0]
        logits, _ = target(*inputs)
        for path, row in indices.items():
            independent, _ = target(*pack(prefix + list(path), [])[0])
            torch.testing.assert_close(logits[0, row], independent[0, -1],
                                       atol=1e-5, rtol=1e-5)

    def test_alternatives_obey_marginal_pool(self):
        target, draft, _ = self.models
        scores, hidden = target(*pack(prompt("descending"), [])[0])
        token = scores[0, -1].argmax().item()
        states = draft(hidden[:, -1], target.embedding(torch.tensor([token])))
        pools = target.head(states).topk(3).indices[0].tolist()
        paths = propose("tree", self.models, hidden[:, -1], token, DEPTH, 3, 2)
        self.assertEqual(sum(len(p) == 1 for p in paths), 2)
        for path in paths:
            self.assertIn(path[-1], pools[len(path) - 1])
            self.assertNotIn(END, path[:-1])
            if len(path) > 1:
                self.assertIn(path[:-1], paths)

    def test_one_candidate_gives_same_chain(self):
        for count in (1, 2, 9, 32):
            chain, c = generate(self.models, "chain", "ascending", count, 4, 1, 1, True)
            tree, t = generate(self.models, "tree", "ascending", count, 4, 1, 1, True)
            self.assertEqual(len(tree), count)
            self.assertEqual(tree, chain)
            self.assertEqual(t["rounds"], c["rounds"])
            if count == 1:
                self.assertIsNone(t["tokens_per_decode_call"])

    def test_path_mismatch_cannot_accept_a_sibling_suffix(self):
        indices = {(): 0, (1,): 1, (2,): 2, (2, 3): 3}
        self.assertEqual(accept([1, 3, 3, 5], indices, 8), ([1, 3], 1, 1))
        self.assertEqual(accept([2, 3, 3, 5], indices, 8), ([2, 3, 5], 2, 3))
        self.assertEqual(accept([2, 3, 3, 5], indices, 1), ([2], 1, None))

    def test_stop_without_bonus(self):
        self.assertEqual(accept([END, 3], {(): 0, (END,): 1}, 4), ([END], 1, None))

    def test_invalid_parameters(self):
        for args in ((0, 6, 4, 2), (3, 7, 4, 2), (5, 1, 0, 3), (22, 1, 1, 0)):
            with self.assertRaises(ValueError):
                generate(self.models, "tree", "ascending", *args)


class MiraiContract(unittest.TestCase):
    def test_loopback_server(self):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, payload))
                reply = {
                    "model": "local-model",
                    "choices": [{"finish_reason": "length", "message": {"content": "def"}}],
                    "usage": {"completion_tokens": 6, "spec_verify_ct": 3}
                }
                if len(requests) == 3:
                    reply["usage"].pop("spec_verify_ct")
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(reply).encode())

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                result = benchmark(server.server_port, 16, 2)
            finally:
                server.shutdown()
                worker.join()
        self.assertEqual(len(requests), 3)
        for path, body in requests:
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual(body["messages"], [{"role": "user", "content": PROMPT}])
            self.assertEqual(body["model"], MODEL)
            self.assertEqual(body["max_tokens"], 16)
        self.assertEqual([s["spec_verify_ct"] for s in result["runs"]], [3, None])
        self.assertEqual(result["runs"][0]["completion_tokens"], 6)

    @patch("mirai.HTTPConnection")
    def test_http_failure(self, connection):
        connection.return_value.getresponse.return_value.status = 500
        with self.assertRaises(RuntimeError):
            measure(8000, 20)
        connection.return_value.close.assert_called_once()

    @patch("mirai.measure")
    def test_mixed_models(self, run):
        run.side_effect = [{"reported_model": "first"}, {"reported_model": "second"}]
        with self.assertRaises(ValueError):
            benchmark(8000, 20, 1)
