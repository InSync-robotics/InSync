"""The planner prompt, built with EmbodiedBench's own `VLMPlanner.process_prompt` (n_shots=0, feedback on), so SFT
traces, RL prompts and evaluation share one text. Needs the patched EmbodiedBench checkout ($EB_ROOT) on sys.path."""
import os
import sys

EB_ROOT = os.environ.get('EB_ROOT')
if EB_ROOT and EB_ROOT not in sys.path:
    sys.path.insert(0, EB_ROOT)

from embodiedbench.evaluator.config.system_prompts import alfred_system_prompt  # noqa: E402
from embodiedbench.planner.vlm_planner import VLMPlanner  # noqa: E402


def _planner(skills):
    p = VLMPlanner.__new__(VLMPlanner)
    p.actions = list(skills)
    p.system_prompt = alfred_system_prompt
    p.n_shot = 0
    p.examples = []
    p.language_only = False
    p.chat_history = False
    p.use_feedback = True
    p.available_action_str = p.get_availabel_action_prompt(p.actions)
    return p


def harness_prompt(skills, instruction, history):
    """`history`: (action_id, env_feedback) of every executed action so far, as the evaluator accumulates them."""
    return _planner(skills).process_prompt(instruction, prev_act_feedback=[list(h) for h in history])
