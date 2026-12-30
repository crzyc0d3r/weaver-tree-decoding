"""Compare three ways to generate the same continuation with greedy verification."""

import argparse
import json
from time import perf_counter

import torch

from examples import END, QUESTIONS, WORDS, prompt, text
from model import DEPTH, MAX_LENGTH, causal, train


def propose(mode, models, previous, current, depth, top_k, beam):
    """Return a prefix-closed list of token paths. The empty path is implicit."""
    if mode == "greedy" or not depth:
        return []
    target, draft, adapter = models
    features = draft(previous, target.embedding(torch.tensor([current])))
    scores, candidates = target.head(features[:, :depth]).topk(top_k)
    if mode == "chain":
        chain, paths = (), []
        for token in candidates[0, :, 0].tolist():
            chain += (token,)
            paths.append(chain)
            if token == END:
                break
        return paths
    if mode != "tree":
        raise ValueError("unknown decoding mode")

    # Expand one level at a time. All live parents at a depth share a batch.
    weights = target.head.weight[candidates]
    paths = []
    frontier = [(0.0, ())]
    for i in range(depth):
        history = torch.tensor([(current,) + path for _, path in frontier])
        upto = slice(0, i + 1)
        corrected = adapter(
            features[:, upto].expand(len(frontier), -1, -1),
            target.embedding(history), scores[:, upto], weights[:, upto]
        )
        log_probs = corrected[:, -1].log_softmax(-1).tolist()
        children = [
            (score + delta, path + (token,))
            for (score, path), row in zip(frontier, log_probs)
            for token, delta in zip(candidates[0, i].tolist(), row)
        ]
        retained = sorted(children, key=lambda pair: (-pair[0], pair[1]))[:beam]
        paths.extend(path for _, path in retained)
        frontier = [(score, path) for score, path in retained if path[-1] != END]
        if not frontier:
            break
    return paths


def pack(prefix, paths):
    """Rows see the common prefix plus themselves and only their own ancestors."""
    n = len(prefix)
    tokens = prefix + [path[-1] for path in paths]
    positions = list(range(n)) + [n + len(path) - 1 for path in paths]
    visible = torch.zeros(len(tokens), len(tokens), dtype=torch.bool)
    visible[:n, :n] = causal(n)
    indices = {(): n - 1}
    for i, path in enumerate(paths, n):
        parent = indices[path[:-1]]
        visible[i] = visible[parent]
        visible[i, i] = True
        indices[path] = i
    return (torch.tensor([tokens]), torch.tensor(positions), visible), indices


def accept(predictions, indices, remaining):
    """Commit exact matches, then one target token on a miss or at a leaf."""
    path = ()
    for _ in range(remaining):
        row = indices[path]
        token = predictions[row]
        child = path + (token,)
        if child not in indices:
            return list(child), len(path), row
        path = child
        if token == END:
            break
    return list(path), len(path), None


@torch.inference_mode()
def generate(models, mode, case, limit, depth, top_k, beam, trace=False):
    target = models[0]
    prefix = prompt(case)
    if not (1 <= limit <= MAX_LENGTH - len(prefix) and 1 <= depth <= DEPTH
            and 1 <= top_k <= len(WORDS) and 1 <= beam <= 32):
        raise ValueError("invalid token, draft, vocabulary or beam limit")
    start = perf_counter()
    inputs, _ = pack(prefix, [])
    logits, states = target(*inputs)
    output = [logits[0, -1].argmax().item()]
    hidden = states[:, -1]
    rounds = []
    accepted = proposed = calls = 0
    while len(output) < limit and output[-1] != END:
        remaining = limit - len(output)
        paths = propose(mode, models, hidden, output[-1], min(depth, remaining),
                        top_k, beam)
        inputs, indices = pack(prefix + output, paths)
        logits, states = target(*inputs)
        calls += 1
        predictions = logits[0].argmax(-1).tolist()
        new, matched, row = accept(predictions, indices, remaining)
        if row is not None:
            hidden = states[:, row]
        accepted += matched
        proposed += len(paths)
        output.extend(new)
        if trace:
            rounds.append({
                "paths": [[WORDS[t] for t in path] for path in paths],
                "accepted": matched, "emitted": [WORDS[t] for t in new],
                "target_token": WORDS[new[-1]] if row is not None else None
            })
    seconds = perf_counter() - start
    stats = {
        "mode": mode, "tokens": len(output), "finish": "end" if output[-1] == END else "limit",
        "prefill_calls": 1, "decode_calls": calls, "draft_nodes": proposed,
        "accepted_nodes": accepted, "accepted_share": accepted / proposed if proposed else None,
        "tokens_per_decode_call": (len(output) - 1) / calls if calls else None,
        "wall_seconds": seconds, "tokens_per_second": len(output) / seconds
    }
    if trace:
        stats["rounds"] = rounds
    return output, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=QUESTIONS, default="ascending")
    parser.add_argument("--limit", type=int, default=160)
    parser.add_argument("--depth", type=int, choices=range(1, DEPTH + 1), default=DEPTH)
    parser.add_argument("--top-k", type=int, choices=range(1, len(WORDS) + 1), default=4)
    parser.add_argument("--beam", type=int, choices=range(1, 33), default=3)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.limit <= MAX_LENGTH - len(prompt(args.case)):
        parser.error(f"limit must be 1 to {MAX_LENGTH - len(prompt(args.case))}")
    torch.set_num_threads(1)
    models = train(top_k=args.top_k)
    results = []
    reference = None
    for mode in ("greedy", "chain", "tree"):
        output, stats = generate(models, mode, args.case, args.limit, args.depth,
                                 args.top_k, args.beam, args.trace)
        if reference is None:
            reference = output
        if output != reference:
            raise RuntimeError(f"{mode} differed from greedy verification")
        results.append(stats)
    print(json.dumps({"prompt": QUESTIONS[args.case], "settings": vars(args),
                      "agreement": True, "response": text(reference),
                      "runs": results}, indent=2))


if __name__ == "__main__":
    main()
