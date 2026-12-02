"""RoboLab's policies/volo/run.py for Cosmos3 with the planner view of the pi0.5 runs.

Under VoLo's cosmos3 protocol the planner would see Cosmos3's 640x540 camera composite. This runner adds the raw
over-shoulder-left frame (observation/image_raw, which VoLo's planner reads first) and the native wrist frame
(observation/wrist_image_left_raw, for --next-goal-wrist), exactly what the planner sees with pi0.5 and in training.
VoLo strips *_raw keys before forwarding to the Cosmos3 server, so Cosmos3's own input is unchanged.

  usage (cwd = RoboLab checkout): python volo_cosmos3_view.py <policies/volo/run.py arguments> --policy cosmos3
"""
import runpy
import sys
import traceback

g = runpy.run_path("policies/volo/run.py", run_name="volo_cosmos3_view")   # app launch + env registration only

from policies.volo.client import VoloCosmos3Client  # noqa: E402  (after the app launch)


class VoloCosmos3PlannerViewClient(VoloCosmos3Client):
    def _extract_observation(self, raw_obs, *, env_id: int = 0) -> dict:
        extracted = super()._extract_observation(raw_obs, env_id=env_id)
        cams = raw_obs["image_obs"]
        extracted["_planner_view"] = cams["over_shoulder_left_camera"][env_id].clone().detach().cpu().numpy()
        extracted["_planner_wrist"] = cams["wrist_cam"][env_id].clone().detach().cpu().numpy()
        return extracted

    def _pack_request(self, extracted_obs: dict, instruction: str) -> dict:
        request = super()._pack_request(extracted_obs, instruction)
        request["observation/image_raw"] = extracted_obs["_planner_view"]
        request["observation/wrist_image_left_raw"] = extracted_obs["_planner_wrist"]
        return request


G = g["main"].__globals__   # run_path returns a copy; main() reads its own module globals
_make_client = G["make_client"]


def make_client(args):
    if args.policy == "cosmos3":
        return VoloCosmos3PlannerViewClient(remote_host=args.remote_host, remote_port=args.remote_port)
    return _make_client(args)


G["make_client"] = make_client

try:
    G["main"]()
except Exception as e:
    print(f"[RoboLab] Terminated with error: {e}")
    traceback.print_exc()
    G["simulation_app"].close()
    sys.exit(1)
