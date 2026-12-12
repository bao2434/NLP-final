import json

from conftest import CONFIGS


def write_plan(path, member, items, plan_id="t-v1", orderings=1):
    plan = {"plan_version": 1, "plan_id": plan_id, "member": member,
            "base_config": str(CONFIGS / "base.yaml"), "orderings": orderings,
            "required_accelerator": "any", "items": items}
    path.write_text(json.dumps(plan))
    return path


def item(exp, ds, rng=None, ids=None):
    d = {"experiment": str(exp), "dataset": ds}
    if rng is not None:
        d["range"] = list(rng)
    if ids is not None:
        d["ids"] = ids
    return d


EXP1 = CONFIGS / "smoke_fake.yaml"
EXP4 = CONFIGS / "fake" / "exp4.yaml"
