"""verl agent loop for the RoboLab planner: one rollout = one RoboLab episode served by pool.py.

Each turn is one planner decision and its own AgentLoopOutput: the prompt (goal, history frames, current exterior and
wrist frames) is rendered by the pool, the response is the planner's JSON, and the pool executes the instruction with
the frozen executor before returning the next prompt. The episode reward comes from the pool's /close and is put on
the last turn; the patched verl spreads the trajectory's advantage over its turns (patches/verl/advantage_turn_weight.patch;
INSYNC_CREDIT=episode|turn).

A reset, step or close that fails raises: verl drops the whole group and refills it, so an episode the pool could not
run or score never enters a batch. If an executor server stays down, every group fails and training stalls on refills
(look for "robolab ... failed" in the trainer log).

All rollouts of one prompt uid (one GRPO group) run on one pool: the first of them claims a pool (/claim, its home
pool first, then any idle pool), the others reset on the claimed pool.

Environment: LL_POOL_URLS (comma list of pool URLs, required).
"""
import asyncio
import hashlib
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

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op
from verl.workers.rollout.replica import TokenOutput

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

POOLS = [u.strip() for u in os.environ.get("LL_POOL_URLS", "").split(",") if u.strip()]
MAX_TURNS = 40            # planner decisions per episode (the task's time budget ends most episodes first)
CLAIM_TTL_S = 120.0       # sibling rollouts reuse their group's pool claim for this long
RESET_WAIT_S = 7200.0     # how long a rollout waits for a pool
RESET_TRIES = 3
BACKOFF_S = 5.0
HTTP_TIMEOUT_S = 5400.0      # a lockstep /step or /close can wait on the whole group
_EXEC = ThreadPoolExecutor(max_workers=64, thread_name_prefix="ll-pool")

_CLAIMS: dict = {}        # uid -> (pool url, monotonic time of the claim); one event loop per AgentLoopWorker
_CLAIM_LOCKS: dict = {}   # uid -> asyncio.Lock
_CLAIM_SINCE: dict = {}   # uid -> wall time of its first /claim (pools serve the oldest waiting uid first)

# every family the judge can emit: one reward/v5_<family> metric each (the key set must be the same on every sample)
V5_FAMILIES = ("already_done", "false_completion", "hand_full", "phantom_hold", "missed_drop", "wrong_held",
               "format_failure")


def _http(pool, ep, payload, timeout):
    req = urllib.request.Request(f"{pool.rstrip('/')}/{ep}", data=json.dumps(payload).encode(),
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


def _close_detached(sid, pool):
    """Release a session from a daemon thread, so a cancelled rollout cannot leak it."""
    threading.Thread(target=_http, args=(pool, "close", {"session_id": sid}, HTTP_TIMEOUT_S), daemon=True).start()


@register("robolab_nextgoal")
class RoboLabNextGoalAgentLoop(AgentLoopBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.response_length = self.rollout_config.response_length

    async def _post(self, pool, ep, payload, timeout=HTTP_TIMEOUT_S):
        return await self.loop.run_in_executor(_EXEC, _http, pool, ep, payload, timeout)

    async def _claimed_pool(self, key, state_idx, order, deadline):
        """The pool reserved for this uid's group; claim one unless a sibling rollout already did."""
        now = time.monotonic()
        for k in [k for k, (_, t) in _CLAIMS.items() if now - t > CLAIM_TTL_S]:
            _CLAIMS.pop(k, None)
        for k in [k for k, l in _CLAIM_LOCKS.items() if k not in _CLAIMS and not l.locked() and k != key]:
            _CLAIM_LOCKS.pop(k, None)
            _CLAIM_SINCE.pop(k, None)
        async with _CLAIM_LOCKS.setdefault(key, asyncio.Lock()):
            c = _CLAIMS.get(key)
            if c is not None and time.monotonic() - c[1] < CLAIM_TTL_S:
                return c[0]
            since = _CLAIM_SINCE.setdefault(key, time.time())
            while time.monotonic() < deadline:
                for pool in order:
                    r = await self._post(pool, "claim", {"state_idx": state_idx, "group_key": key, "since": since}, 60)
                    if isinstance(r, dict) and r.get("ok"):
                        _CLAIMS[key] = (pool, time.monotonic())
                        for p in order:      # leave the other pools' FIFO queues, or they would idle waiting for us
                            if p != pool:
                                asyncio.ensure_future(self._post(p, "claim", {"state_idx": state_idx, "group_key": key,
                                                                              "withdraw": True}, 10))
                        return pool
                await asyncio.sleep(BACKOFF_S)
        raise RuntimeError(f"robolab claim gave up for task {state_idx} uid {key} after {RESET_WAIT_S:.0f}s")

    async def _reset(self, key, state_idx):
        home = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) % len(POOLS)
        order = POOLS[home:] + POOLS[:home]
        deadline = time.monotonic() + RESET_WAIT_S
        tries = 0
        while time.monotonic() < deadline:
            pool = await self._claimed_pool(key, state_idx, order, deadline)
            r = await self._post(pool, "reset", {"state_idx": state_idx, "group_key": key}, RESET_WAIT_S)
            if isinstance(r, dict) and "error" not in r:
                return pool, r
            err = r.get("error") if isinstance(r, dict) else type(r).__name__
            if err == "no_free_session_worker":      # the reservation is gone: claim again
                _CLAIMS.pop(key, None)
                continue
            tries += 1
            logger.warning(f"robolab reset failed for task {state_idx} uid {key} on {pool} ({tries}/{RESET_TRIES}): {err}")
            if tries >= RESET_TRIES:
                break
            await asyncio.sleep(BACKOFF_S * tries)
        # raise (never return []): verl marks the group failed and refills it
        raise RuntimeError(f"robolab reset failed for task {state_idx}")

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], priority: int = 0, **kwargs) -> list[AgentLoopOutput]:
        priority = int(priority)
        extra = kwargs.get("extra_info") or {}
        if hasattr(extra, "item"):
            extra = extra.item()
        state_idx = int(extra["state_idx"])
        if kwargs.get("uid") is None:
            raise RuntimeError("the agent loop needs the prompt uid (one GRPO group per pool group)")
        pool, r = await self._reset(str(kwargs["uid"]), state_idx)
        sid, system, prompt, frames = r["session_id"], r["system"], r["prompt"], r["frames"]

        outs: list[AgentLoopOutput] = []
        metrics: dict = {}
        scored = None
        try:
            for turn in range(MAX_TURNS):
                msgs = [{"role": "system", "content": system},
                        {"role": "user", "content": [{"type": "image", "image": p} for p in frames]
                         + [{"type": "text", "text": prompt}]}]
                mm = await self.process_multi_modal_info(msgs)
                images, videos, audios = mm.get("images"), mm.get("videos"), mm.get("audios")
                mmk = self._get_mm_processor_kwargs(audios)
                prompt_ids = await self.apply_chat_template(msgs, images=images, videos=videos, audios=audios,
                                                            mm_processor_kwargs=mmk)
                with simple_timer("generate_sequences", metrics):
                    gen: TokenOutput = await self.server_manager.generate(
                        request_id=uuid4().hex, prompt_ids=prompt_ids, sampling_params=sampling_params, image_data=images,
                        audio_data=audios, video_data=videos, mm_processor_kwargs=mmk, priority=priority)
                gx = getattr(gen, "extra_fields", None) or {}
                g_min = gx.get("min_global_steps", kwargs.get("global_steps", 0))
                g_max = gx.get("max_global_steps", kwargs.get("global_steps", 0))
                ids = gen.token_ids[: self.response_length]
                outs.append(AgentLoopOutput(
                    prompt_ids=prompt_ids, response_ids=ids, response_mask=[1] * len(ids),
                    response_logprobs=gen.log_probs[: self.response_length] if gen.log_probs else None,
                    multi_modal_data=mm, mm_processor_kwargs=mmk, num_turns=2, metrics=metrics,
                    extra_fields={"min_global_steps": 0 if g_min is None else int(g_min),
                                  "max_global_steps": 0 if g_max is None else int(g_max)}))
                # decode the CAPPED ids, so the pool judges exactly the text that is trained on
                text = self.tokenizer.decode(ids, skip_special_tokens=True)
                s = await self._post(pool, "step", {"session_id": sid, "action": text})
                if not isinstance(s, dict) or "error" in s:
                    # raise, never break + close: that would score the truncated episode as an ordinary failure
                    logger.warning(f"robolab step error for task {state_idx} turn {turn}: {s}")
                    raise RuntimeError(f"robolab step failed for task {state_idx} turn {turn}: {s}")
                prompt, frames, system = s["prompt"], s["frames"], s.get("system", system)
                if s.get("done") or s.get("task_success") == 1.0:
                    break
            scored = await self._post(pool, "close", {"session_id": sid})
            if not isinstance(scored, dict) or "error" in scored:
                # as for a step error: an episode the pool could not score must not enter the batch as reward 0
                raise RuntimeError(f"robolab close failed for task {state_idx}: {scored}")
            sid = None
        except Exception:
            logger.exception(f"robolab trajectory failed for task {state_idx}")
            raise                                   # -> group failure -> refilled
        finally:
            if sid is not None:
                _close_detached(sid, pool)

        sc = scored
        reward = float(sc.get("reward", 0.0))
        fam = sc.get("families") or {}
        positive = float(sc.get("positive", 0.0))
        outs[-1].reward_score = reward
        # Fields the patched trainer reads under INSYNC_CREDIT=turn: the outcome part S, the effective penalty S - R,
        # and each decision's share of the penalty as an integer weight.
        shares = sc.get("turn_penalty") or []
        for i, o in enumerate(outs):
            o.extra_fields["traj_success"] = positive
            o.extra_fields["traj_p_eff"] = float(positive - reward)
            o.extra_fields["turn_violations"] = int(round(1000 * shares[i])) if i < len(shares) else 0
        outs[-1].extra_fields["reward_extra_info"] = {
            "score": reward, "seq_final_reward": reward,
            "success": float(bool(sc.get("success", False))),
            "positive": positive,
            "subtask_score": float(sc.get("score", 0.0)),
            "violations": float(sc.get("violations", 0)),
            "mt_turns": float(len(outs)),
            "truncated": 1.0 if sc.get("truncated") else 0.0,
            **{f"v5_{f}": float(fam.get(f, 0)) for f in V5_FAMILIES},
        }
        return outs
