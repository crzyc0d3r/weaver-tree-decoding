# Weaver tree decoding

How many draft tokens can a target model accept in one call? Train a tiny CPU Transformer to write a Python merge function. Generate the same answer three ways, count target calls and inspect every draft branch. A separate client measures one real Mirai server configuration on an Apple Silicon Mac.

![Three parallel shortlists form a prefix tree. A target mask hides sibling branches while one verification pass accepts space, merge and an opening parenthesis.](docs/architecture.svg)

## Run on CPU

Use Python 3.11–3.13 with PyTorch in a virtual environment. The examples train from scratch in memory. After installing PyTorch they need no network, GPU, model download or API key.

```sh
python -m pip install -r requirements.txt
python -B decode.py
python -B decode.py --depth 3 --limit 5 --trace
python -B decode.py --case descending --top-k 6 --beam 4
python -B -m unittest -v
```

The short trace reproduces the first tree round in the figure. The JSON includes the full answer once, plus statistics for all three runs. A token mismatch raises an exception. Try `--top-k 1 --beam 1` to collapse the tree to the chain. The depth ranges from one to six and the beam keeps up to 32 paths per level. Trace output grows with both.

This is a controlled experiment on two **memorized** examples. A word, punctuation symbol or whitespace run forms one token. The training set pairs the ascending and descending prompts with corresponding merge functions. New prompts and general coding ability are outside the experiment.

## How a round works

Prefill processes the prompt and emits the first token. Each mode then uses the same frozen target and greedy token selection.

| Mode | Proposal before the target call |
| --- | --- |
| Greedy | No draft. Generate one token. |
| Chain | Predict the next positions together. Take the highest scoring candidate at each position as one proposed sequence. |
| Tree | Take the top K candidates per position from the same predictions. A one-layer causal Transformer adjusts their scores using the tokens along each path. Keep the highest cumulative log-probability paths at each depth. |

The target has two attention layers. A small feed-forward draft head predicts six future states from the last target state and the token it predicted. Projecting those states through the frozen vocabulary head gives the independent scores. The adapter adds corrections using only the shortlisted projection rows. Training uses the actual previous tokens and skips positions whose answer is absent from the shortlist.

The verifier packs the prompt, generated text and distinct draft nodes into one sequence. Nodes at the same depth share a position. Each sees its own ancestors, itself and the common prefix. One target call scores all rows. Starting at the root, follow the child matching the target's best token. On a miss or a leaf, emit that target token and end the round. Stop immediately on an end marker or the output limit, even in the middle of a matching path.

The experiment implements the main idea from [Trees from Marginals](https://arxiv.org/abs/2607.06763) at small scale. It replaces DFlash with the trained parallel head and uses greedy verification with ordinary attention. It recomputes prefixes, has no KV cache, and omits recurrent model state and fused GPU kernels. The chain is a factorized baseline. Neither draft path loads production Weaver weights.

## Read the measurements

One ascending run on Windows using Python 3.13 and PyTorch 2.9.1 on one CPU thread produced the following counts. Optimization and floating-point differences may change the paths.

| Mode | Output tokens | Prefill calls | Decode calls | Matched nodes / proposed nodes |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 132 | 1 | 131 | — |
| Chain | 132 | 1 | 50 | 81 / 300 |
| Tree | 132 | 1 | 22 | 110 / 396 |

- `tokens` includes the first token and any end marker. `tokens_per_decode_call` divides the tokens **after** prefill by the number of decode calls. It is null if prefill ended generation.
- `accepted_share` divides matched draft nodes by all proposed nodes, including off-path alternatives. It is null without drafts. Target corrections and bonus tokens contribute to output but never count as draft matches.
- `wall_seconds` includes prefill, drafting, verification and any trace collection. `tokens_per_second` divides all output tokens by this interval. Training is excluded. The modes run once in order. More accepted tokens per pass can still mean slower generation because tree expansion and packed attention cost time.

## Measure a local Mirai server

For the original single-request example, the short Homebrew spelling is `brew install mirai`. The [current Uzu installation guide](https://github.com/trymirai/uzu/blob/739e85bdfd14d9399cb822d9d693d581b84ab365/README.md#installation) explicitly selects the cask. Use an Apple Silicon Mac with macOS 27 or newer, enough unified memory and storage for the model, and network access for the initial download.

```sh
brew install --cask mirai
mirai --model trymirai/Qwen3.5-9B-M -m "Write a python function to merge two sorted lists"
```

For measurements start the server, then run the second command from this project in another terminal. The client needs only the Python standard library.

```sh
mirai server --model trymirai/Qwen3.5-9B-M --no-prefix-cache
python -B mirai.py --runs 3 --limit 512
```

The client sends the same prompt to the local chat endpoint with temperature zero and a fixed seed. It excludes one warmup and reports per-request wall time, completion tokens, response text, finish reason and median throughput. This includes HTTP, prompt processing and generation. Check the server's loaded model and the returned identifier. The identifier can differ from the requested repository name. A length stop can truncate the answer. Generated code is returned as text and never executed.

The [CLI](https://github.com/trymirai/uzu/blob/739e85bdfd14d9399cb822d9d693d581b84ab365/crates/legacy/cli/src/main.rs) exposes no switch to select these three methods independently. The [server](https://github.com/trymirai/uzu/blob/739e85bdfd14d9399cb822d9d693d581b84ab365/crates/legacy/cli/src/server/chat_completions.rs) may return `usage.spec_verify_ct`. The client preserves it or returns null. That counter alone cannot identify a specific drafter. The loopback contract was tested with a local fixture. Native Mirai, Metal, model availability on device and 9B performance remain unverified.

## Code map

| File | Responsibility |
| --- | --- |
| [examples.py](examples.py) | Supplies the prompts and code, reversible tokens for the examples and the end marker. |
| [model.py](model.py) | Fits the target, freezes it, fits the parallel proposal head, then trains the residual adapter. |
| [decode.py](decode.py) | Builds chains and trees, packs ancestor masks, commits matches and compares full token streams. |
| [mirai.py](mirai.py) | Runs the independent loopback benchmark and summarizes native response counters. |
| [test_decoding.py](test_decoding.py) | Checks both answers, call counts, isolated paths, limits, stop conditions and HTTP behavior. |
| [requirements.txt](requirements.txt) | Declares the CPU experiment's PyTorch dependency. |
| [docs/architecture.svg](docs/architecture.svg) | Illustrates the three-position trace and two attention rows. |
