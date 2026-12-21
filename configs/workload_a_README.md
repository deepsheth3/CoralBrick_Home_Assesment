# Workload A: Open-SWE session replay (closed loop, no think time)

Source: nvidia/Open-SWE-Traces (CC BY 4.0), revision ff9795fd83e47a856aacbbe8c3775ba5ec3100c8, agents openhands + sweagent.
Built by `scripts/build_workload_a.py` (+ `scripts/patch_reasoning.py`). Session list: `workload_a_sessions.tsv`
(trajectory_id, subset, turns, peak context tokens, kept). Payloads: `/workspace/data/workload_a/sessions/` (2.3 GB, not in git).

- 310 sessions sampled: 11 per openhands subset (14 subsets), 13 per sweagent subset (12 subsets), seed 20261221.
- Seeded sample drawn from the leading files of each subset (streaming shuffle, buffer 64), not uniform over the full subset.
- 4 sessions dropped (rendered last-turn prompt + output > 131,072 tokens) -> 306 sessions, 17,531 requests.
  Turns per session median 49 / p90 105 / max 196; peak context median 41,340 / p90 87,512 / max 123,087 tokens.
- One request per recorded assistant turn: full recorded history up to that turn (never the model's own outputs),
  the session's tool schemas, `max_tokens` = recorded output length (gpt-oss tokenizer) with `ignore_eos`,
  `reasoning_effort: "low"`, streaming with usage.
- Tool calls replayed as `assistant.tool_calls`; results as `role: tool` with `tool_call_id` restored by call order.
  Source-model reasoning is not re-sent in history.
- Sessions run closed loop: the next turn is sent as soon as the previous one finishes (no think time, no tool time).
- Replay: aiperf `--custom-dataset-type raw-payload` (directory mode, one session per file); requires
  `--use-server-token-count` (client re-tokenization undercounts output under ignore_eos + parsers, see LOG.md).
