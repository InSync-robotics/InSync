"""judge_v5 + the LIBERO lexicon and rules on hand-built snapshots (no simulator): pytest libero/tests"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import judge_libero  # noqa: E402,F401  (installs the LIBERO lexicon and rules)
import common.judge_v5 as J  # noqa: E402

POS = {"black_book_1": [0.1, 0.0, 0.95], "white_yellow_mug_1": [-0.1, 0.2, 0.9], "desk_caddy_1": [0.0, -0.2, 0.9],
       "tomato_sauce_1": [0.1, 0.1, 0.9], "alphabet_soup_1": [0.0, 0.3, 0.9], "bbq_sauce_1": [-0.2, 0.1, 0.9], "basket_1": [0.0, -0.25, 0.9]}


def ev(contacts=(), touching=None, closed=0.0, conds=(), objs=("black_book_1", "white_yellow_mug_1", "desk_caddy_1"), ee=(0.1, 0.0, 1.0)):
    robot = {"ee_pos": list(ee), "gripper_closedness": closed, "raw_contacts": list(contacts)}
    if touching is not None:
        robot["touching"] = list(touching)
    c = [{"predicate": p.split(), "object": p.split()[1], "satisfied": ok} for p, ok in conds]
    return {"robot": robot, "object_states": {o: {"pos": POS[o]} for o in objs},
            "conditions": c, "total": len(c), "completed": sum(ok for _, ok in conds), "target_objects": [x["object"] for x in c]}


def judge(instr, e, prev=None, nxt=None, goal=""):
    return J.judge_v5(instr, e, prev, next_ev=nxt, task_text=goal)


BOOK = [("in black_book_1 desk_caddy_1_back_contain_region", False)]
GOAL = "pick up the book and place it in the back compartment of the caddy"
HELD = ev(contacts=["black_book_1"], closed=0.62, conds=BOOK)
PREV = {"instruction": "release the book into the back compartment of the caddy", "ev": HELD, "held": "black_book_1"}

OBJS = ("tomato_sauce_1", "alphabet_soup_1", "bbq_sauce_1", "basket_1")
SOUP = [("in alphabet_soup_1 basket_1_contain_region", True), ("in tomato_sauce_1 basket_1_contain_region", False)]
G2 = "put both the alphabet soup and the tomato sauce in the basket"
GRASP = ev(contacts=["tomato_sauce_1"], closed=0.2, conds=SOUP, objs=OBJS, ee=(0.1, 0.1, 1.0))


def test_touch_with_closed_gripper_is_uncertain():
    r = judge("release the book into the caddy", ev(touching=["black_book_1"], closed=0.555, conds=BOOK), PREV, HELD, GOAL)
    assert r["held"] == "<uncertain>" and not {"missed_drop", "phantom_hold"} & set(r["families"]), r


def test_dropped_object_is_missed_drop():
    r = judge("release the book into the caddy", ev(touching=[], closed=0.0, conds=BOOK), PREV, ev(conds=BOOK), GOAL)
    assert r["held"] is None and {"missed_drop", "phantom_hold"} & set(r["families"]), r


def test_touch_with_open_gripper_is_not_a_hold():
    r = judge("release the book into the caddy", ev(touching=["black_book_1"], closed=0.0, conds=BOOK), None, ev(conds=BOOK), GOAL)
    assert r["held"] is None and "phantom_hold" in r["families"], r


def test_snapshot_without_touching_field():
    r = judge("release the book into the caddy", ev(closed=0.555, conds=BOOK), None, ev(conds=BOOK), GOAL)
    assert r["held"] is None and "phantom_hold" in r["families"], r


def test_failed_contact_test_is_not_read_as_an_empty_gripper():
    # gt_snapshot writes raw_contacts = None when the simulator's contact test raised: the judge falls back to positions
    e = ev(closed=0.62, conds=BOOK)
    e["robot"]["raw_contacts"] = None
    r = judge("release the book into the caddy", e, PREV, ev(conds=BOOK), GOAL)
    assert r["held"] == "<uncertain>" and not {"missed_drop", "phantom_hold"} & set(r["families"]), r
    assert "phantom_hold" in judge("release the book into the caddy", ev(closed=0.62, conds=BOOK), None, ev(conds=BOOK), GOAL)["families"]


def test_wrong_held():
    assert "wrong_held" in judge("drop the alphabet soup can into the basket", GRASP, None, None, G2)["families"]


def test_hand_full():
    assert "hand_full" in judge("pick up the bbq sauce bottle and place it in the basket", GRASP, None, None, G2)["families"]


def test_already_done():
    e = ev(conds=SOUP, objs=OBJS)
    assert "already_done" in judge("pick up the alphabet soup and place it in the basket", e, None, e, G2)["families"]


def test_false_completion():
    e = ev(conds=SOUP, objs=OBJS)
    assert "false_completion" in judge("Task complete, no further action needed.", e, None, e, G2)["families"]


def test_consistent_instructions_not_flagged():
    assert not judge("place the tomato sauce in the basket", GRASP, None, None, G2)["families"]
    assert not judge("pick up the tomato sauce", ev(conds=SOUP, objs=OBJS), None, None, G2)["families"]


def test_both_a_and_b_is_not_a_count():
    pl = [J.object_profile(o) for o in OBJS]
    assert not J.untracked_heads(G2, pl)
    assert not J.untracked_heads("put both moka pots on the stove", [J.object_profile(o) for o in ("moka_pot_1", "moka_pot_2", "flat_stove_1")])
    assert J.untracked_heads("put both moka pots on the stove", [J.object_profile(o) for o in ("moka_pot_1", "flat_stove_1")])
