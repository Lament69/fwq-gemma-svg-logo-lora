from pathlib import Path
import importlib.util
import sys


_ROOT_REWARD = Path(__file__).resolve().parents[1] / "reward.py"
_SPEC = importlib.util.spec_from_file_location("assignment_reward", _ROOT_REWARD)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC and _SPEC.loader
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)


score_svg = _MODULE.score_svg
reward_fn = _MODULE.reward_fn
batch_reward = _MODULE.batch_reward
