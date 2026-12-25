"""Start checkpoint for PPO fine-tuning of a distilled student (``agents/rsl_rl_finetune_cfg.py``).

    uv run --no-sync python scripts/make_finetune_checkpoint.py --student <distillation model.pt> \
        --teacher <teacher model.pt> --out <dir>/model_0.pt

actor = the student's weights, critic = the teacher's critic, no optimizer state (``FinetunePPO`` starts fresh Adam
moments). The actor's action std is set to the teacher's final std (``--std`` to give one value per action instead):
the distilled student's std (0.05) only matters for PPO, and the teacher's critic was trained with the teacher's
exploration.
"""

import argparse
import os

import torch

parser = argparse.ArgumentParser()
parser.add_argument("--student", required=True)
parser.add_argument("--teacher", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--std", type=float, nargs="*", default=None)
args = parser.parse_args()

st = torch.load(args.student, map_location="cpu", weights_only=False)
te = torch.load(args.teacher, map_location="cpu", weights_only=False)
actor = dict(st["student_state_dict"])
std = te["actor_state_dict"]["distribution.std_param"].clone() if args.std is None else torch.tensor(args.std)
assert actor["distribution.std_param"].shape == std.shape, (actor["distribution.std_param"].shape, std.shape)
actor["distribution.std_param"] = std
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
torch.save(
    {"actor_state_dict": actor, "critic_state_dict": te["critic_state_dict"], "iter": 0, "infos": None}, args.out
)
print(f"saved {args.out}: actor from {args.student} (std {std.tolist()}), critic from {args.teacher}")
