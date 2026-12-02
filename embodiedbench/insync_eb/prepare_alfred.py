"""One-time setup: make ALFRED-train episodes loadable by EBAlfEnv and translate their expert plans into EB-ALFRED skills.

  1. symlink <alfred>/json_2.1.0/train into EmbodiedBench's data/json_2.1.0/train and write the pp/ann_<i>.json stubs
     EBAlfEnv loads (raw traj_data plus repeat_idx/root/split);
  2. translate each trajectory's `plan.high_pddl` into EB-ALFRED skill strings (composite Clean/Heat/Cool subgoals
     expand into their primitive sequences; trajectories with an inexpressible step or < 2 actions are skipped)
     and write {task, goal, plan} rows to --out;
  3. write EmbodiedBench's data/splits/splits_replay.json (one entry per translated trajectory, 150 per split).

No ALFRED-train trajectory is one of the valid_seen trajectories EB-ALFRED evaluates on; as in ALFRED's seen split,
scenes and tasks (type, objects, receptacle, scene) recur.
  python -m insync_eb.prepare_alfred --alfred <ALFRED root with oct21.json, json_2.1.0/train> --out plans.jsonl
"""
import argparse
import json
import os

SHARD = 150

# ALFRED object names that differ from EB-ALFRED's beyond case
_ALIAS = {
    'sinkbasin': 'Sink', 'bathtubbasin': 'Bathtub', 'sinkbasinfaucet': 'Faucet', 'armchair': 'ArmChair',
    'garbagecan': 'GarbageCan', 'handtowelholder': 'HandTowelHolder', 'towelholder': 'TowelHolder',
    'toiletpaperhanger': 'ToiletPaperHanger', 'stoveburner': 'StoveBurner', 'coffeemachine': 'CoffeeMachine',
    'diningtable': 'DiningTable', 'sidetable': 'SideTable', 'coffeetable': 'CoffeeTable', 'countertop': 'CounterTop',
    'desklamp': 'DeskLamp', 'floorlamp': 'FloorLamp', 'glassbottle': 'Glassbottle', 'winebottle': 'WineBottle',
    'spraybottle': 'SprayBottle', 'soapbottle': 'SoapBottle', 'butterknife': 'ButterKnife', 'creditcard': 'CreditCard',
    'cellphone': 'CellPhone', 'alarmclock': 'AlarmClock', 'baseballbat': 'BaseballBat', 'basketball': 'BasketBall',
    'tennisracket': 'TennisRacket', 'dishsponge': 'DishSponge', 'wateringcan': 'WateringCan',
    'saltshaker': 'SaltShaker', 'peppershaker': 'PepperShaker', 'tissuebox': 'TissueBox', 'toiletpaper': 'ToiletPaper',
    'remotecontrol': 'RemoteControl', 'keychain': 'KeyChain', 'soapbar': 'SoapBar', 'handtowel': 'HandTowel',
    'laundryhamper': 'LaundryHamper',
}


class Vocab:
    """EB-ALFRED's global action space and the object names each skill accepts."""

    def __init__(self):
        from embodiedbench.envs.eb_alfred.EBAlfEnv import get_global_action_space
        self.actions = set(get_global_action_space())
        objs = lambda p: {a[len(p):] for a in self.actions if a.startswith(p)}  # noqa: E731
        self.findable, self.pickable, self.openable = objs('find a '), objs('pick up the '), objs('open the ')
        self.toggleable, self.sliceable = objs('turn on the '), objs('slice the ')
        self.norm = {}
        for s in self.findable | self.pickable | self.openable | self.toggleable | self.sliceable:
            self.norm.setdefault(s.lower().replace(' ', ''), s)

    def name(self, raw):
        """ALFRED object id / argument -> EB object name, or None."""
        if not raw:
            return None
        base = raw.split('|')[0]
        if base.endswith('Sliced'):
            base = base[:-len('Sliced')]
        k = base.lower().replace(' ', '').replace('_', '')
        return _ALIAS.get(k) or self.norm.get(k)

    def render(self, sg, holding):
        """One high_pddl subgoal -> EB skill strings, or None if EB cannot express it. `holding`: EB name held."""
        a, o, args = sg['action'], self.name(sg['obj']), sg['args']
        if a == 'GotoLocation':
            t = self.name(args[0]) if args else None
            return [f'find a {t}'] if t in self.findable else None
        if a == 'PickupObject':
            return [f'pick up the {o}'] if o in self.pickable else None
        if a == 'PutObject':
            return ['put down the object in hand']
        if a == 'SliceObject':
            return [f'slice the {o}'] if o in self.sliceable else None
        if a == 'OpenObject':
            return [f'open the {o}'] if o in self.openable else None
        if a == 'CloseObject':
            return [f'close the {o}'] if o in self.openable else None
        if a == 'ToggleObject':
            return [f'turn on the {o}'] if o in self.toggleable else None
        if a in ('CleanObject', 'HeatObject', 'CoolObject') and holding in self.pickable:
            return {
                'CleanObject': ['put down the object in hand', 'turn on the Faucet', 'turn off the Faucet',
                                f'pick up the {holding}'],
                'HeatObject': ['open the Microwave', 'put down the object in hand', 'close the Microwave',
                               'turn on the Microwave', 'turn off the Microwave', 'open the Microwave',
                               f'pick up the {holding}', 'close the Microwave'],
                'CoolObject': ['open the Fridge', 'put down the object in hand', 'close the Fridge', 'open the Fridge',
                               f'pick up the {holding}', 'close the Fridge'],
            }[a]
        return None   # End / NoOp / unknown


def _short(oid):
    """'Knife|-00.92|+00.77|+02.46' -> 'Knife', keeping a Sliced suffix."""
    if not oid:
        return None
    return oid.split('|')[0] + ('Sliced' if 'Sliced' in oid else '')


def subgoals(traj):
    out = []
    for h in traj['plan']['high_pddl']:
        pa = h.get('planner_action', {}) or {}
        da = h.get('discrete_action', {}) or {}
        a = pa.get('action') or da.get('action')
        if a:
            out.append({'action': a, 'obj': _short(pa.get('objectId')), 'args': da.get('args', [])})
    return out


def translate(traj, vocab):
    """Expert plan as EB skill strings, or None."""
    sgs = subgoals(traj)
    if len(sgs) < 2:
        return None
    acts, holding = [], None
    for sg in sgs:
        out = vocab.render(sg, vocab.name(holding))
        if out is not None:
            acts.extend(out)
        if sg['action'] == 'PickupObject':
            holding = sg['obj']
        elif sg['action'] == 'PutObject':
            holding = None
    if len(acts) < 2 or any(a not in vocab.actions for a in acts):
        return None
    return acts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--alfred', required=True, help='ALFRED root containing oct21.json and json_2.1.0/train')
    ap.add_argument('--out', required=True, help='translated expert plans (jsonl)')
    a = ap.parse_args()
    a.alfred = os.path.abspath(a.alfred)   # the symlink and the stubs' `root` must not depend on the working directory
    from insync_eb.replay import eb_alfred_data
    data = eb_alfred_data()
    src = os.path.join(a.alfred, 'json_2.1.0/train')
    link = os.path.join(data, 'json_2.1.0/train')
    if not os.path.islink(link):
        assert not os.path.exists(link), f'{link} exists and is not a symlink'
        os.symlink(src, link)
    tasks = sorted({e['task'] for e in json.load(open(os.path.join(a.alfred, 'oct21.json')))['train']})
    vocab, plans = Vocab(), {}
    for t in tasks:
        fp = os.path.join(src, t, 'traj_data.json')
        if not os.path.exists(fp):
            continue
        traj = json.load(open(fp))
        os.makedirs(os.path.join(src, t, 'pp'), exist_ok=True)
        for i in range(len(traj['turk_annotations']['anns'])):
            stub = os.path.join(src, t, 'pp', f'ann_{i}.json')
            if not os.path.exists(stub):
                json.dump(dict(traj, ann={}, num={}, repeat_idx=i, root=os.path.join(src, t), split='train'),
                          open(stub, 'w'))
        plan = translate(traj, vocab)
        if plan:
            plans[t] = (traj['turk_annotations']['anns'][0]['task_desc'], plan)
    with open(a.out, 'w') as f:
        for t, (goal, plan) in plans.items():
            f.write(json.dumps({'task': t, 'goal': goal, 'plan': plan}) + '\n')
    names = sorted(plans)
    splits = {f'replay_{i // SHARD:03d}': [{'task': 'train/' + t, 'repeat_idx': 0, 'instruction': plans[t][0]}
                                           for t in names[i:i + SHARD]] for i in range(0, len(names), SHARD)}
    json.dump(splits, open(os.path.join(data, 'splits/splits_replay.json'), 'w'))
    print(f'{len(tasks)} ALFRED-train trajectories, {len(plans)} translated -> {a.out}; {len(splits)} replay splits')


if __name__ == '__main__':
    main()
