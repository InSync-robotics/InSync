"""verl agent loops for EB-ALFRED (registered through configs/agent_loops.yaml; runs in the verl env).

eb_alfred_multiturn (InSync and GRPO): one rollout is one episode. The pool executes the planner's plan (at most 25
actions) until an action is rejected; the planner then replans from the prompt re-rendered with the feedback and a new
frame. The episode ends at task success or at EBAlfEnv's limits (30 executed, 10 invalid actions, both counting the
replayed prefix of the start state; at most 12 turns), and also when a plan runs out without a rejection or a turn does
not parse (EmbodiedBench's evaluator asks for a new plan in these two cases). Each turn is one training row; the
trajectory reward and the per-turn violation counts come from the pool's /close.
- A plan is executed by `action_name`; `action_id` is ignored (EmbodiedBench's evaluator executes `action_id`).
- A trajectory whose /reset, /step or /close fails in the pool is dropped from its group, never trained on as a failure.

eb_alfred_singleturn: verl's single-turn loop; the reward (insync_eb.reward) executes the whole plan through /score.
"""
import asyncio
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput
from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op

from insync_eb.pool import MAX_PLAN, parse_response

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

POOL = os.environ.get("MT_POOL_URL", "http://localhost:18765")
MAX_TURNS = 12   # a bound only: every replan follows a rejected action, and EBAlfEnv stops at 10 of them
RESET_WAIT_S = 1800   # total wait for a free session worker (giving up drops the trajectory from its group)
RESET_TRIES = 3       # hard failures (e.g. replay_failed) tolerated per trajectory
BACKOFF_S = 5
# Pool calls run in a dedicated executor: hundreds of trajectories are in flight under dynamic sampling.
_EXEC = ThreadPoolExecutor(max_workers=64, thread_name_prefix="pool")


def _request(endpoint, payload, timeout=900):
    req = urllib.request.Request(f"{POOL.rstrip('/')}/{endpoint}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as f:
            return json.load(f)
    except urllib.error.HTTPError as e:
        try:
            return json.load(e)
        except Exception:
            return {"error": f"http_{e.code}"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def _close_detached(sid):
    """Release a session from a plain thread: a cancelled rollout (dynamic sampling cancels in-flight groups) cannot
    await anything in its `finally`, and a leaked session would hold a THOR worker forever."""
    threading.Thread(target=_request, args=("close", {"session_id": sid}, 300), daemon=True).start()


def collapse_image_blocks(ids, boi, img, eoi):
    """[<|image>, <|image|> x k, <image|>] -> [<|image|>]."""
    out, i, n = [], 0, len(ids)
    while i < n:
        if ids[i] == boi:
            j = i + 1
            while j < n and ids[j] == img:
                j += 1
            if j < n and ids[j] == eoi and j > i + 1:
                out.append(img)
                i = j + 1
                continue
        out.append(ids[i])
        i += 1
    return out


class _Gemma4Images:
    """Gemma 4 only: the prompt ids carry every image already expanded (256 tokens) while vLLM's Gemma 4 processor
    expands each <|image|> again. Send vLLM one placeholder per image; the actor keeps training on the expanded ids."""

    def __init__(self, manager, ids):
        self._manager, self._ids = manager, ids

    def __getattr__(self, name):
        return getattr(self._manager, name)

    async def generate(self, *, prompt_ids, image_data=None, **kwargs):
        if image_data:
            prompt_ids = collapse_image_blocks(prompt_ids, *self._ids)
        return await self._manager.generate(prompt_ids=prompt_ids, image_data=image_data, **kwargs)


def _wrap_gemma4(loop):
    ids = loop.tokenizer.convert_tokens_to_ids(["<|image>", "<|image|>", "<image|>"])
    if not any(i is None or i == getattr(loop.tokenizer, "unk_token_id", None) for i in ids):
        loop.server_manager = _Gemma4Images(loop.server_manager, tuple(ids))


class EBAlfredSingleTurnAgentLoop(SingleTurnAgentLoop):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _wrap_gemma4(self)


class EBAlfredMultiTurnAgentLoop(AgentLoopBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.response_length = self.rollout_config.response_length
        _wrap_gemma4(self)

    async def _post(self, endpoint, payload):
        return await self.loop.run_in_executor(_EXEC, _request, endpoint, payload)

    async def _open_session(self, state_idx):
        deadline, tries = time.monotonic() + RESET_WAIT_S, 0
        while time.monotonic() < deadline:
            r = await self._post("reset", {"state_idx": state_idx})
            if "error" not in r:
                return r
            if r["error"] == "no_free_session_worker":   # capacity, not a fault
                await asyncio.sleep(BACKOFF_S)
                continue
            tries += 1
            logger.warning(f"reset failed for state {state_idx} (try {tries}/{RESET_TRIES}): {r['error']}")
            if tries >= RESET_TRIES:
                return None
            await asyncio.sleep(BACKOFF_S * tries)
        return None

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], priority: int = 0, **kwargs) -> list[AgentLoopOutput]:
        priority = int(priority)
        extra = kwargs.get("extra_info") or {}
        if hasattr(extra, "item"):
            extra = extra.item()
        state_idx = int(extra["state_idx"])
        r = await self._open_session(state_idx)
        if r is None:
            return []   # emit nothing rather than a fabricated trajectory
        sid, skills, prompt_text, frame = r["session_id"], r["skills"], r["prompt"], r.get("frame")

        outs: list[AgentLoopOutput] = []
        n_actions = n_parse_fail = 0
        metrics: dict = {}
        stop = step_error = None
        try:
            for turn in range(MAX_TURNS):
                # the evaluator's message layout: one user turn, [image, text]; the prompt text is rendered pool-side
                msgs = [{"role": "user", "content": [{"type": "image", "image": frame}, {"type": "text", "text": prompt_text}]}]
                mm = await self.process_multi_modal_info(msgs)
                images, videos, audios = mm.get("images"), mm.get("videos"), mm.get("audios")
                mmk = self._get_mm_processor_kwargs(audios)
                prompt_ids = await self.ct_build_initial_tokens(msgs, images=images, videos=videos, audios=audios)
                with simple_timer("generate_sequences", metrics):
                    rid = f"det-{priority}" if getattr(self.rollout_config, "full_determinism", False) else uuid4().hex
                    gen = await self.server_manager.generate(
                        request_id=rid, prompt_ids=prompt_ids, sampling_params=sampling_params, image_data=images,
                        audio_data=audios, video_data=videos, mm_processor_kwargs=mmk, priority=priority)
                resp = gen.token_ids[: self.response_length]
                gx = getattr(gen, "extra_fields", None) or {}
                gs = gx.get("min_global_steps", kwargs.get("global_steps", 0))
                gs_max = gx.get("max_global_steps", kwargs.get("global_steps", 0))
                outs.append(AgentLoopOutput(
                    prompt_ids=prompt_ids, response_ids=resp, response_mask=[1] * len(resp),
                    response_logprobs=gen.log_probs[: self.response_length] if gen.log_probs else None,
                    multi_modal_data=mm, mm_processor_kwargs=mmk, num_turns=2, metrics=metrics,
                    extra_fields={"turn_scores": [], "tool_rewards": [], "mt_turn": turn,
                                  "min_global_steps": 0 if gs is None else int(gs),
                                  "max_global_steps": 0 if gs_max is None else int(gs_max)}))

                # decode exactly the trained tokens, so reward and gradient see the same text
                try:
                    names = parse_response(self.tokenizer.decode(resp, skip_special_tokens=True))
                except Exception:
                    names = []
                if not names:   # an unparseable turn executes nothing and ends the trajectory
                    n_parse_fail += 1
                    break
                stop = None
                for a in names[:MAX_PLAN]:
                    if a not in skills:
                        stop = "unknown_skill"
                        break
                    s = await self._post("step", {"session_id": sid, "action": a, "mt_turn": turn})
                    if "error" in s:
                        stop, step_error = "step_error", s["error"]
                        break
                    n_actions += 1
                    prompt_text, frame = s["prompt"], s["frame"]
                    if s["task_success"] == 1.0 or s["done"]:
                        stop = "done"
                        break
                    if s["success"] != 1.0:
                        stop = "replan"   # rejected: re-prompt with the feedback
                        break
                if stop != "replan":
                    break
            scored = await self._post("close", {"session_id": sid})
            sid = None
        except Exception:
            logger.exception(f"trajectory failed for state {state_idx}")   # drop it, keep the batch
            return []
        finally:
            if sid is not None:
                _close_detached(sid)

        # A pool fault is not a failed episode: drop the trajectory, as for a failed /reset, instead of training on
        # R = 0. A /step that failed on the client side (e.g. timed out) may still have run in the pool, so a clean
        # /close after it does not make the trajectory usable either.
        if stop == "step_error" or "error" in scored:
            logger.warning(f"trajectory dropped for state {state_idx}: pool error "
                           f"{step_error if stop == 'step_error' else scored['error']}")
            return []
        reward = float(scored.get("reward", 0.0))
        succ = float(bool(scored.get("success", False)))
        per_turn_ok = bool(scored.get("per_turn_ok", False))
        v_turn = {int(t): int(v) for t, v in scored.get("per_turn_violations") or []}
        # The trajectory reward goes on the last row (verl broadcasts it to the earlier turns). The per-turn credit
        # fields are read by the patched trainer: P = S - R is the effective (success-floored) penalty, and
        # turn_violations = -1 marks a trajectory whose violations cannot be attributed to turns.
        outs[-1].reward_score = reward
        for i, o in enumerate(outs):
            o.extra_fields["traj_success"] = succ
            o.extra_fields["traj_p_eff"] = float(succ - reward)
            o.extra_fields["turn_violations"] = v_turn.get(i, 0) if per_turn_ok else -1
        outs[-1].extra_fields["reward_extra_info"] = {
            "score": reward,
            "seq_final_reward": reward,   # dynamic-sampling (filter_groups) metric
            "success": succ,
            "violations": float(scored.get("violations", 0)),
            "n_actions": float(n_actions),
            "mt_turns": float(len(outs)),
            "parse_fail": float(n_parse_fail),
            "per_turn_ok": float(per_turn_ok),
        }
        return outs
