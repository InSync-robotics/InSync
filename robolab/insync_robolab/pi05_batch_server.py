"""Batched pi0.5 websocket policy server for the RL pools (scripts/serve_pi05.sh <gpu> <port> batch), on 127.0.0.1.

Same checkpoint, transforms and wire format as openpi's scripts/serve_policy.py, but every request is
{"__batch__": [obs, ...]}: the observations go through the policy's input transform, are stacked and padded to --pad-to
(one JIT shape), sampled in ONE call, and each output goes through the output transform. The network has no
cross-sample interaction, so a batched chunk equals the per-request chunk for the same noise.

  python pi05_batch_server.py --port 8020 --config pi05_droid_jointpos --dir <checkpoint>
"""
import argparse
import logging

import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as _model
from openpi.policies import policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config


class BatchPolicy:
    def __init__(self, policy, pad_to):
        self.p, self.pad_to = policy, pad_to

    @property
    def metadata(self):
        return self.p.metadata

    def infer(self, obs):
        reqs = list(obs["__batch__"])
        ins = [self.p._input_transform(jax.tree.map(lambda x: x, r)) for r in reqs]
        ins += [ins[-1]] * max(0, self.pad_to - len(reqs))
        batch = jax.tree.map(lambda *xs: jnp.asarray(np.stack([np.asarray(x) for x in xs])), *ins)
        self.p._rng, rng = jax.random.split(self.p._rng)
        acts = self.p._sample_actions(rng, _model.Observation.from_dict(batch), **self.p._sample_kwargs)
        return {"__batch__": [self.p._output_transform({"state": np.asarray(batch["state"][i]), "actions": np.asarray(acts[i])})
                              for i in range(len(reqs))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8020)
    ap.add_argument("--config", default="pi05_droid_jointpos")
    ap.add_argument("--dir", required=True, help="checkpoint dir (gs://openpi-assets-simeval/pi05_droid_jointpos)")
    ap.add_argument("--pad-to", type=int, default=8, help="batch size every request is padded to (= envs per pool)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    bp = BatchPolicy(policy_config.create_trained_policy(_config.get_config(a.config), a.dir), a.pad_to)
    websocket_policy_server.WebsocketPolicyServer(policy=bp, host="127.0.0.1", port=a.port, metadata=bp.metadata).serve_forever()


if __name__ == "__main__":
    main()
