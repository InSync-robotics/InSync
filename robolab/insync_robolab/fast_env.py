"""Run a RoboLab eval script with the simulator speedups the RL pool uses: no history on RoboLab's pairwise contact
sensors and lazy sensor updates (poses, events and ground truth unchanged; images within renderer noise).

The eval script launches Isaac Sim itself, so a one-shot import hook wraps
robolab.core.environments.runtime.parse_env_cfg as soon as that module loads.
  usage (cwd = RoboLab checkout): python fast_env.py policies/volo/run.py <its args...>
"""
import importlib.abc
import importlib.util
import os
import runpy
import sys

TARGET = "robolab.core.environments.runtime"


def speedups(cfg):
    """The speedups on a parsed env cfg (pool.py applies the same ones)."""
    from isaaclab.sensors import ContactSensorCfg
    for v in vars(cfg.scene).values():
        if isinstance(v, ContactSensorCfg) and v.history_length:
            v.history_length = 0
    cfg.scene.lazy_sensor_update = True
    return cfg


def _patch(runtime):
    parse = runtime.parse_env_cfg
    runtime.parse_env_cfg = lambda *a, **k: speedups(parse(*a, **k))


class _Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            _patch(module)
        spec.loader.exec_module = exec_module
        return spec


if __name__ == "__main__":
    script, sys.argv = sys.argv[1], sys.argv[1:]
    sys.meta_path.insert(0, _Hook())
    sys.path[0] = os.path.dirname(os.path.abspath(script))
    runpy.run_path(script, run_name="__main__")
