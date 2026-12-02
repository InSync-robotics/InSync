# Third-party notices

The code written for InSync is licensed under the Apache License 2.0 (see [LICENSE](LICENSE)).
This repository also contains material derived from the projects below. Their copyright notices and licence terms apply
to that material.

Most of it is patch files. In a patch, the added lines are changes by the InSync authors. The removed lines and the
context lines are quoted from the upstream project so that the patch can be applied; they remain under the upstream
terms.

## verl (Apache-2.0)

Copyright 2024 Bytedance Ltd. and/or its affiliates. https://github.com/verl-project/verl

- `embodiedbench/patches/verl-0.9.1.patch` (against verl 0.9.1; it also applies to 0.9.0)
- `robolab/patches/verl/*.patch` (against verl 0.9.0)
- `embodiedbench/insync_eb/agent_loop.py` and `robolab/insync_robolab/agent_loop.py` subclass verl's agent-loop classes
  and follow their structure

The patches comment their changes with "InSync".

## vLLM (Apache-2.0)

Copyright contributors to the vLLM project. https://github.com/vllm-project/vllm

- `embodiedbench/patches/vllm-0.28.0.patch` and `robolab/patches/vllm/flashinfer_import_guard.patch` (against vLLM 0.28.0)

## RoboLab (Apache-2.0)

Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. https://github.com/NVlabs/RoboLab

- `robolab/patches/robolab/raw_contacts.patch` (against v0.3.0)
- `robolab/insync_robolab/pool.py`: `reset_pose_uniform_shared` is adapted from `reset_pose_uniform` in
  `robolab/core/events/reset_pose.py`; the episode loop of `Sim` (`reset_episode`, `pump`, `execute`) follows
  `run_episode` in `robolab/eval/episode.py`; `Sim.evidence` follows the object tracking and the grasp gate of
  `policies/volo/metadata.py`

RoboLab's assets are not redistributed here; they carry their own licences (see RoboLab's `THIRD_PARTY_NOTICES.md`).

## VoLoAgent (Apache-2.0)

https://github.com/NVlabs/VoLoAgent

The part of its `NOTICE` file that applies to the material here:

```
VoLo
Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

This product includes software developed by NVIDIA CORPORATION & AFFILIATES.
```

- `common/prompts.py`: the system prompt, the next-goal prompt template and its parser are adapted from
  `vlm_orchestrator/strategies/next_goal.py` (commit b4e6230); the file keeps the upstream copyright and licence lines,
  and the wrist-camera wording was added by the InSync authors
- `robolab/patches/volo/next_goal_view.patch` (against commit b4e6230)

## openpi (Apache-2.0)

Copyright The openpi authors. https://github.com/Physical-Intelligence/openpi

- `libero/libero_eval.py`: the episode loop follows `examples/libero/main.py`
- `robolab/insync_robolab/pi05_batch_server.py`: the batched `infer` follows `Policy.infer` in
  `src/openpi/policies/policy.py`, and the server start follows `scripts/serve_policy.py`

## robosuite (MIT)

Copyright (c) 2022 Stanford Vision and Learning Lab and UT Robot Perception and Learning Lab.
https://github.com/ARISE-Initiative/robosuite

- `libero/libero_eval.py`: `quat2axisangle` is adapted from robosuite's `transform_utils.quat2axisangle`, through
  openpi's `examples/libero/main.py`

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## EmbodiedBench

https://github.com/EmbodiedBench/EmbodiedBench (commit 9be4e98)

- `embodiedbench/patches/embodiedbench.patch`

At this commit EmbodiedBench has no repository-wide licence. The patch is a zero-context diff: it has no context lines,
and the EmbodiedBench lines it quotes are the five lines it removes. The lines it adds are ours and are licensed as
above. The lines it removes are quoted only so that the patch can be applied, and remain the property of the
EmbodiedBench authors. No EmbodiedBench file is shipped: `embodiedbench/configs/plan_schema.json`, EmbodiedBench's plan
schema, is written by `embodiedbench/patches/apply.sh --eb` from your own EmbodiedBench checkout.

Two of the five patched files are in EmbodiedBench's `embodiedbench/envs/eb_alfred/` directory, which carries the
ALFRED licence (MIT, Copyright (c) 2019 ALFRED); its permission notice is the MIT text above.

## Not redistributed

Software that this code only installs or calls is not part of this repository, and its licence applies when you obtain
it: cosmos-framework (Cosmos3), LIBERO-PRO, Isaac Sim and Isaac Lab, AI2-THOR, ALFRED,
and the Python packages of the requirements files.

## Models and data

The licence above covers the code in this repository. Released model weights and datasets carry their own terms, stated
with each artifact; weights fine-tuned from a base model also remain subject to that base model's terms.
