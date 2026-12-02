# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from NVlabs/VoLoAgent, vlm_orchestrator/strategies/next_goal.py (Apache License, Version 2.0).
# Modified by the InSync authors: standalone copy of the v1_freeform template, system prompt and parser; unused
# arguments and log prints removed; the image description always names two current images (exterior, then wrist).
"""Prompt, system prompt and parser of the next-goal planner, used by robolab/insync_robolab/pool.py and
libero/libero_eval.py (no third-party imports). The current state is two images: exterior camera, then wrist camera.
"""
from __future__ import annotations

import json
import re

SYSTEM_PROMPT = (
    "You are a robot task planner. Given the overall goal, "
    "the history of past checkpoints, and the current scene, "
    "predict the next step the robot should execute."
)


def _build_context_description(num_history_images: int) -> str:
    # Same wording as robolab/patches/volo/next_goal_view.patch adds to VoLo: current = exterior, then wrist.
    cams = "the exterior scene camera first, then the camera on the robot's wrist."
    if num_history_images > 0:
        return (f"You are provided with {num_history_images + 2} images in total: "
                f"the first {num_history_images} images show the history of past states (exterior scene camera), "
                f"and the last 2 images show the current state of the robot: {cams}\n\n")
    return f"You are provided with 2 images showing the current state of the robot: {cams}\n\n"


def next_action_template_v1_freeform(goal: str, num_history_images: int = 0) -> str:
    context_description = _build_context_description(num_history_images)
    format_example = {
        "observation": "<what you see in the current image(s)>",
        "progress": "<current progress toward the goal>",
        "reasoning": "<what should happen next and why>",
        "instruction": "<concise action phrase, e.g. 'pick up the red cup'>",
    }
    return (
        f"You are a robot task planner. The robot's goal is:\n"
        f"{goal}\n\n"
        f"{context_description}"
        f"Based on the images, predict the next sub-task the robot should perform.\n\n"
        f"Instructions:\n"
        f"1. Describe what you see in the current images (one sentence)\n"
        f"2. Assess the current progress towards the goal (one sentence)\n"
        f"3. Explain what action should be taken next and why (one sentence)\n"
        f"4. Provide a concise action phrase for the next sub-task (roughly 3-15 words).\n"
        f"   Describe WHAT to do, not HOW. Be specific about which object(s) and where.\n\n"
        f"You MUST respond with a JSON object containing exactly these four fields. "
        f"Do not include any text outside the JSON block.\n\n"
        f"Output format:\n"
        f"```json\n{json.dumps(format_example, indent=2)}\n```\n"
    )


def next_action_parser_v1_freeform(response: str, *, fallback: str) -> tuple[str, bool, dict | None]:
    """Return (instruction, used_fallback, metadata). Identical decision rules to VoLo's parser."""
    try:
        if not response:
            return fallback, True, None
        json_content = response
        if "```json" in response and "```" in response:
            match = re.search(r"```json(.*)```", response, re.DOTALL)
            if match:
                json_content = match.group(1).strip()
            else:
                return fallback, True, None
        parsed = json.loads(json_content)
        if "instruction" not in parsed:
            return fallback, True, None
        instruction = parsed["instruction"]
        if not instruction or not isinstance(instruction, str):
            return fallback, True, None
        metadata = {
            "observation": parsed.get("observation"),
            "progress": parsed.get("progress"),
            "reasoning": parsed.get("reasoning"),
        }
        return instruction, False, metadata
    except Exception:  # noqa: BLE001 -- any parse problem is a fallback, as in VoLo
        return fallback, True, None
