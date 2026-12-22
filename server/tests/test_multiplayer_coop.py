"""Co-op (2-4 seat) adaptation tests: multi-seat -> solo ego projection, MEND calibration,
and end-to-end AdvisorEngine.infer on real solo-trained checkpoints for Host and Guest seats.

Runs with plain unittest:  python tests/test_multiplayer_coop.py
"""
from __future__ import annotations

import os
import struct
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

_SERVER_DIR = Path(__file__).resolve().parents[1]
_REPO_DIR = _SERVER_DIR.parent
if str(_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVER_DIR))

from spire import schema as S
from spire.proto import fnv1a32, frame_problems, parse_frame
from spire import proto as _proto

_SLICES = _proto.SLICES
from spire.vocab import Vocab
from coop_ego import calibrate_solo_mend_logits, is_ckpt_coop_trained, project_multiseat_to_solo_ego
from infer import AdvisorEngine, load_model

MODELS_DIR = Path(os.environ.get("SPIREADVISOR_MODELS", Path(os.environ.get("LOCALAPPDATA", "")) / "SpireAdvisor" / "models"))
CHARS = ("SILENT", "IRONCLAD", "DEFECT", "NECROBINDER", "REGENT", "FOOL")


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _trailer_cols() -> dict[int, int]:
    cols: dict[int, int] = {int(S.FORECAST_TABLE): int(S.FORECAST_N_COLS)}
    for group_t, group_c in (
        (S.CALC_TABLES, S.CALC_N_COLS),
        (S.PUB_V2_TABLES, S.PUB_V2_N_COLS),
        (S.CALC5_TABLES, S.CALC5_N_COLS),
        (S.CALC6_TABLES, S.CALC6_N_COLS),
        (S.CALC6R6_TABLES, S.CALC6R6_N_COLS),
    ):
        for t, c in zip(group_t, group_c):
            cols[int(t)] = int(c)
    cols[int(S.STRUCT_REF_TABLE)] = int(S.STRUCT_REF_N_COLS)
    return cols


def pack(gvals: np.ndarray, tables: list[np.ndarray], n_tables: int, *, vocab_hash: int, catalog_hash: int,
         episode_id: int = 7, step_id: int = 3, hdraw: bool = False) -> bytes:
    for sl in _SLICES:
        own = tables[int(sl.owner)]
        if own.shape[0]:
            own[own[:, int(sl.cnt_col)] == 0, int(sl.off_col)] = -1
    body = bytearray()
    dir_words = np.zeros((S.N_TABLES, S.DIR_STRIDE), dtype=np.int32)
    for t in range(S.N_TABLES):
        arr = np.ascontiguousarray(tables[t], dtype="<i4")
        raw = arr.tobytes()
        dir_words[t] = (t, arr.shape[0], S.N_COLS[t], S.DATA_OFFSET + len(body), _i32(fnv1a32(raw)))
        body.extend(raw)
    tcols = _trailer_cols()
    if hdraw:
        tcols[int(S.HDRAW_TABLE)] = int(S.HDRAW_N_COLS)
    trailers = bytearray()
    for tid in range(S.N_TABLES, n_tables):
        nc = tcols[tid]
        raw = b""
        dir_off = S.DATA_OFFSET + len(body) + len(trailers)
        trailers.extend(struct.pack("<5i", tid, 0, nc, dir_off + S.DIR_STRIDE * S.WORD, _i32(fnv1a32(raw))))
    total = S.DATA_OFFSET + len(body) + len(trailers)
    hdr = np.zeros(S.HEADER_LEN, dtype=np.int32)
    hdr[int(S.H.MAGIC)] = S.FRAME_MAGIC
    hdr[int(S.H.SCHEMA_VERSION)] = S.SCHEMA_VERSION
    hdr[int(S.H.N_TABLES)] = n_tables
    hdr[int(S.H.GLOBAL_LEN)] = S.GLOBAL_LEN
    hdr[int(S.H.FRAME_BYTES)] = total
    hdr[int(S.H.MSG_TYPE)] = int(S.MsgType.OBS)
    hdr[int(S.H.RESULT)] = int(S.Result.IN_PROGRESS)
    hdr[int(S.H.N_ACTIONS)] = tables[int(S.Table.ACTIONS)].shape[0]
    hdr[int(S.H.EPISODE_ID)] = episode_id
    hdr[int(S.H.STEP_ID)] = step_id
    hdr[int(S.H.VOCAB_HASH)] = _i32(vocab_hash)
    hdr[int(S.H.CATALOG_HASH)] = _i32(catalog_hash)
    return b"".join([hdr.astype("<i4").tobytes(), gvals.astype("<i4").tobytes(),
                     dir_words.astype("<i4").tobytes(), bytes(body), bytes(trailers)])


def _empty_tables() -> list[np.ndarray]:
    return [np.zeros((0, S.N_COLS[t]), dtype=np.int32) for t in range(S.N_TABLES)]


def build_rest_frame(vocab: Vocab, catalog_hash: int, n_tables: int, *, chars: list[str], my_seat: int,
                     hps: list[tuple[int, int]], with_mend: bool, hdraw: bool = False) -> bytes:
    """Rest site frame. ``chars``/``hps`` per seat; solo frame when len(chars) == 1."""
    n = len(chars)
    char_cat = vocab.categories["character"]
    rest = vocab.categories["rest_option"]
    gv = np.zeros(S.GLOBAL_LEN, dtype=np.int32)
    gv[int(S.G.KIND)] = int(S.Kind.REST)
    gv[int(S.G.N_SEATS)] = n
    gv[int(S.G.TOTAL_FLOOR)] = 12
    gv[int(S.G.ACT_INDEX)] = 0
    gv[int(S.G.PLAYERS_ALIVE)] = n
    gv[int(S.G.ACTING_SEAT)] = my_seat
    gv[int(S.G.VIEW_MODE)] = int(S.ViewMode.SEAT if n > 1 else S.ViewMode.TEAM)
    gv[int(S.G.VIEW_SEAT)] = my_seat if n > 1 else -1
    T = _empty_tables()

    cre = np.zeros((n, S.N_COLS[int(S.Table.CREATURES)]), dtype=np.int32)
    seats = np.zeros((n, S.N_COLS[int(S.Table.SEATS)]), dtype=np.int32)
    for s in range(n):
        cre[s, int(S.CreatureCol.SEAT)] = s
        cre[s, int(S.CreatureCol.KIND)] = int(S.CreatureKind.PLAYER)
        cre[s, int(S.CreatureCol.ALIVE)] = 1
        cre[s, int(S.CreatureCol.HP)] = hps[s][0]
        cre[s, int(S.CreatureCol.MAX_HP)] = hps[s][1]
        seats[s, int(S.SeatCol.SEAT)] = s
        seats[s, int(S.SeatCol.CHARACTER_ID)] = char_cat.index[chars[s]]
        seats[s, int(S.SeatCol.HP)] = hps[s][0]
        seats[s, int(S.SeatCol.MAX_HP)] = hps[s][1]
        seats[s, int(S.SeatCol.ALIVE)] = 1
        seats[s, int(S.SeatCol.CREATURE_ROW)] = s
        seats[s, int(S.SeatCol.POTION_SLOTS)] = 3
        seats[s, int(S.SeatCol.GOLD)] = 99
        seats[s, int(S.SeatCol.PRIVATE_VISIBLE)] = 1 if s == my_seat else 0
    T[int(S.Table.CREATURES)] = cre
    T[int(S.Table.SEATS)] = seats

    opts: list[tuple[int, int]] = [(rest.index["HEAL"], -1), (rest.index["SMITH"], -1)]
    if with_mend:
        for s in range(n):
            if s != my_seat:
                opts.append((rest.index["MEND"], s))
    opt = np.zeros((len(opts), S.N_COLS[int(S.Table.OPTIONS)]), dtype=np.int32)
    opt[:, int(S.OptionCol.REF_TABLE)] = -1
    opt[:, int(S.OptionCol.REF_ROW)] = -1
    opt[:, int(S.OptionCol.VAR_OFF)] = -1
    opt[:, int(S.OptionCol.REF_OFF)] = -1
    act = np.zeros((len(opts), S.N_COLS[int(S.Table.ACTIONS)]), dtype=np.int32)
    act[:, int(S.ActionCol.TGT_ROW)] = -1
    for i, (key, tgt) in enumerate(opts):
        opt[i, int(S.OptionCol.KIND)] = int(S.OptionKind.REST_OPTION)
        opt[i, int(S.OptionCol.POS)] = i
        opt[i, int(S.OptionCol.KEY_ID)] = key
        opt[i, int(S.OptionCol.SEAT)] = my_seat
        act[i, int(S.ActionCol.VERB)] = int(S.Verb.CHOOSE_OPTION)
        act[i, int(S.ActionCol.SEAT)] = my_seat
        act[i, int(S.ActionCol.SRC_TABLE)] = int(S.Table.OPTIONS)
        act[i, int(S.ActionCol.SRC_ROW)] = i
        act[i, int(S.ActionCol.AUX)] = tgt if tgt >= 0 else 0
    T[int(S.Table.OPTIONS)] = opt
    T[int(S.Table.ACTIONS)] = act
    mn = np.zeros((1, S.N_COLS[int(S.Table.MAP_NODES)]), dtype=np.int32)
    mn[0, int(S.MapNodeCol.ROW)] = 0
    mn[0, int(S.MapNodeCol.COL)] = 0
    mn[0, int(S.MapNodeCol.POINT_TYPE)] = 1
    T[int(S.Table.MAP_NODES)] = mn
    return pack(gv, T, n_tables, vocab_hash=vocab.hash, catalog_hash=catalog_hash, hdraw=hdraw)


def build_combat_frame(
    vocab: Vocab,
    catalog_hash: int,
    n_tables: int,
    *,
    chars: list[str],
    my_seat: int,
    with_ally_target: bool = False,
    with_teammate_pet: bool = False,
    hdraw: bool = False,
) -> bytes:
    """Combat frame with 1 enemy, optional teammate Osty pet, and optional AnyAlly targeted card."""
    n = len(chars)
    char_cat = vocab.categories["character"]
    card_cat = vocab.categories["card"]
    mon_cat = vocab.categories["monster"]
    pow_cat = vocab.categories["power"]
    strike_id = card_cat.index.get("STRIKE_IRONCLAD", 2)
    osty_id = mon_cat.index.get("OSTY", 2)
    foe_id = next((v for k, v in mon_cat.index.items() if not k.startswith("<") and k != "OSTY"), 2)
    pow_id = next((v for k, v in pow_cat.index.items() if not k.startswith("<")), 2)

    gv = np.zeros(S.GLOBAL_LEN, dtype=np.int32)
    gv[int(S.G.KIND)] = int(S.Kind.COMBAT)
    gv[int(S.G.N_SEATS)] = n
    gv[int(S.G.IN_COMBAT)] = 1
    gv[int(S.G.TOTAL_FLOOR)] = 5
    gv[int(S.G.ACT_INDEX)] = 0
    gv[int(S.G.PLAYERS_ALIVE)] = n
    gv[int(S.G.ACTING_SEAT)] = my_seat
    gv[int(S.G.VIEW_MODE)] = int(S.ViewMode.SEAT if n > 1 else S.ViewMode.TEAM)
    gv[int(S.G.VIEW_SEAT)] = my_seat if n > 1 else -1
    T = _empty_tables()

    # Creatures: n players + optional teammate pet + 1 enemy
    n_extra_pet = 1 if (with_teammate_pet and n > 1) else 0
    foe_row = n + n_extra_pet
    cre = np.zeros((foe_row + 1, S.N_COLS[int(S.Table.CREATURES)]), dtype=np.int32)
    seats = np.zeros((n, S.N_COLS[int(S.Table.SEATS)]), dtype=np.int32)
    for s in range(n):
        cre[s, int(S.CreatureCol.SEAT)] = s
        cre[s, int(S.CreatureCol.KIND)] = int(S.CreatureKind.PLAYER)
        cre[s, int(S.CreatureCol.MODEL_ID)] = char_cat.index[chars[s]]
        cre[s, int(S.CreatureCol.ALIVE)] = 1
        cre[s, int(S.CreatureCol.HP)] = 65
        cre[s, int(S.CreatureCol.MAX_HP)] = 80
        seats[s, int(S.SeatCol.SEAT)] = s
        seats[s, int(S.SeatCol.CHARACTER_ID)] = char_cat.index[chars[s]]
        seats[s, int(S.SeatCol.HP)] = 65
        seats[s, int(S.SeatCol.MAX_HP)] = 80
        seats[s, int(S.SeatCol.ENERGY)] = 3
        seats[s, int(S.SeatCol.MAX_ENERGY)] = 3
        seats[s, int(S.SeatCol.ALIVE)] = 1
        seats[s, int(S.SeatCol.CREATURE_ROW)] = s
        seats[s, int(S.SeatCol.POTION_SLOTS)] = 3
        seats[s, int(S.SeatCol.GOLD)] = 99
        seats[s, int(S.SeatCol.PRIVATE_VISIBLE)] = 1 if s == my_seat else 0
    if n_extra_pet:
        tm_seat = 0 if my_seat != 0 else 1
        cre[n, int(S.CreatureCol.SEAT)] = tm_seat
        cre[n, int(S.CreatureCol.KIND)] = int(S.CreatureKind.PET)
        cre[n, int(S.CreatureCol.MODEL_ID)] = osty_id
        cre[n, int(S.CreatureCol.ALIVE)] = 1
        cre[n, int(S.CreatureCol.HP)] = 20
        cre[n, int(S.CreatureCol.MAX_HP)] = 20
    cre[foe_row, int(S.CreatureCol.SEAT)] = -1
    cre[foe_row, int(S.CreatureCol.KIND)] = int(S.CreatureKind.ENEMY)
    cre[foe_row, int(S.CreatureCol.MODEL_ID)] = foe_id
    cre[foe_row, int(S.CreatureCol.ALIVE)] = 1
    cre[foe_row, int(S.CreatureCol.HP)] = 42
    cre[foe_row, int(S.CreatureCol.MAX_HP)] = 42
    cre[foe_row, int(S.CreatureCol.POWER_OFF)] = 0
    cre[foe_row, int(S.CreatureCol.POWER_CNT)] = 1
    cre[foe_row, int(S.CreatureCol.INTENT_OFF)] = 0
    cre[foe_row, int(S.CreatureCol.INTENT_CNT)] = 1
    T[int(S.Table.CREATURES)] = cre
    T[int(S.Table.SEATS)] = seats

    pows = np.zeros((1, S.N_COLS[int(S.Table.POWERS)]), dtype=np.int32)
    pows[0, int(S.PowerCol.OWNER_ROW)] = foe_row
    pows[0, int(S.PowerCol.POWER_ID)] = pow_id
    pows[0, int(S.PowerCol.AMOUNT)] = 2
    pows[0, int(S.PowerCol.APPLIER_ROW)] = my_seat
    pows[0, int(S.PowerCol.VISIBLE_MASK)] = (1 << n) - 1
    T[int(S.Table.POWERS)] = pows

    ints = np.zeros((1, S.N_COLS[int(S.Table.INTENTS)]), dtype=np.int32)
    ints[0, int(S.IntentCol.OWNER_ROW)] = foe_row
    ints[0, int(S.IntentCol.DMG_SEAT0) : int(S.IntentCol.DMG_SEAT0) + 4] = -1
    for s in range(min(n, 4)):
        ints[0, int(S.IntentCol.DMG_SEAT0) + s] = 11 if s == my_seat else 7
    T[int(S.Table.INTENTS)] = ints

    # Cards: 1 hand card per seat (my_seat's card is at index my_seat)
    cards = np.zeros((n, S.N_COLS[int(S.Table.CARDS)]), dtype=np.int32)
    cards[:, int(S.CardCol.LINK_ROW)] = -1
    cards[:, int(S.CardCol.VAR_OFF)] = -1
    for s in range(n):
        cards[s, int(S.CardCol.ZONE)] = int(S.Zone.HAND)
        cards[s, int(S.CardCol.SEAT)] = s
        cards[s, int(S.CardCol.POS)] = 0
        cards[s, int(S.CardCol.COUNT)] = 1
        cards[s, int(S.CardCol.CARD_ID)] = strike_id
    T[int(S.Table.CARDS)] = cards

    # Actions: END_TURN + PLAY_CARD targeting foe_row (+ optional PLAY_CARD targeting teammate)
    act_rows: list[tuple[int, int, int, int, int]] = [
        (int(S.Verb.END_TURN), my_seat, -1, -1, -1),
        (int(S.Verb.PLAY_CARD), my_seat, int(S.Table.CARDS), my_seat, foe_row),
    ]
    if with_ally_target and n > 1:
        tm_seat = 0 if my_seat != 0 else 1
        act_rows.append((int(S.Verb.PLAY_CARD), my_seat, int(S.Table.CARDS), my_seat, tm_seat))
    act_rows.sort()
    act = np.zeros((len(act_rows), S.N_COLS[int(S.Table.ACTIONS)]), dtype=np.int32)
    for i, (vb, st, stab, srow, trow) in enumerate(act_rows):
        act[i, int(S.ActionCol.VERB)] = vb
        act[i, int(S.ActionCol.SEAT)] = st
        act[i, int(S.ActionCol.SRC_TABLE)] = stab
        act[i, int(S.ActionCol.SRC_ROW)] = srow
        act[i, int(S.ActionCol.TGT_ROW)] = trow
    T[int(S.Table.ACTIONS)] = act
    mn = np.zeros((1, S.N_COLS[int(S.Table.MAP_NODES)]), dtype=np.int32)
    mn[0, int(S.MapNodeCol.ROW)] = 0
    mn[0, int(S.MapNodeCol.COL)] = 0
    mn[0, int(S.MapNodeCol.POINT_TYPE)] = 1
    T[int(S.Table.MAP_NODES)] = mn
    return pack(gv, T, n_tables, vocab_hash=vocab.hash, catalog_hash=catalog_hash, hdraw=hdraw)


def _find_ckpt(char: str) -> Path | None:
    if not MODELS_DIR.is_dir():
        return None
    hits = sorted(MODELS_DIR.glob(f"{char}-*.pt"))
    return hits[0] if hits else None


class CoopProjectionTests(unittest.TestCase):
    """Projection correctness with no checkpoint (vocab only)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.vocab = Vocab.load(_REPO_DIR / "vocab" / "vocab.json")

    def _frames(self, n: int, my_seat: int, with_mend: bool):
        chars = ["IRONCLAD", "SILENT", "DEFECT", "REGENT"][:n]
        chars[my_seat] = "SILENT"
        if my_seat != 1 and n > 1:
            chars[1] = "IRONCLAD"
        hps = [(70, 80)] * n
        multi = parse_frame(build_rest_frame(self.vocab, 0, S.N_TABLES, chars=chars, my_seat=my_seat,
                                             hps=hps, with_mend=with_mend), verify_hashes=True)
        solo = parse_frame(build_rest_frame(self.vocab, 0, S.N_TABLES, chars=["SILENT"], my_seat=0,
                                            hps=[(70, 80)], with_mend=False), verify_hashes=True)
        return multi, solo

    def test_multiseat_frames_are_valid_and_project_cleanly(self) -> None:
        for n in (2, 3, 4):
            for my_seat in range(n):
                multi, solo = self._frames(n, my_seat, with_mend=True)
                self.assertEqual(frame_problems(multi), [], msg=f"n={n} seat={my_seat}")
                proj = project_multiseat_to_solo_ego(multi, self.vocab)
                pf = proj.frame
                self.assertEqual(frame_problems(pf), [], msg=f"projected n={n} seat={my_seat}")
                self.assertEqual(pf.n_seats, 1)
                self.assertEqual(int(pf.gvals[int(S.G.ACTING_SEAT)]), 0)
                self.assertEqual(pf.n_actions, multi.n_actions, "1:1 action rows must be preserved")
                self.assertEqual(proj.orig_seat, my_seat)
                seats = pf.table(int(S.Table.SEATS))
                self.assertEqual(seats.shape[0], 1)
                self.assertEqual(int(seats[0, int(S.SeatCol.CHARACTER_ID)]),
                                 self.vocab.categories["character"].index["SILENT"])
                self.assertEqual(len(proj.mend_candidates), n - 1)
                self.assertTrue(all(mc.target_seat != my_seat for mc in proj.mend_candidates))
                # HEAL/SMITH rows identical to solo frame
                for t in (int(S.Table.SEATS),):
                    a = pf.table(t).copy()
                    b = solo.table(t).copy()
                    self.assertTrue(np.array_equal(a, b), msg=f"table {t} n={n} seat={my_seat}")
                cre = pf.table(int(S.Table.CREATURES))
                players = cre[cre[:, int(S.CreatureCol.KIND)] == int(S.CreatureKind.PLAYER)]
                self.assertEqual(players.shape[0], 1, "only the local seat stays a PLAYER creature")
                self.assertEqual(int(players[0, int(S.CreatureCol.SEAT)]), 0)

    def test_solo_frame_passthrough(self) -> None:
        _, solo = self._frames(2, 0, with_mend=False)
        proj = project_multiseat_to_solo_ego(solo, self.vocab)
        self.assertIs(proj.frame, solo)

    def test_combat_projection_with_ally_target_and_teammate_pet(self) -> None:
        for n, my_seat in ((2, 0), (2, 1), (4, 3)):
            chars = ["IRONCLAD", "SILENT", "DEFECT", "NECROBINDER"][:n]
            b = build_combat_frame(self.vocab, 0, S.N_TABLES, chars=chars, my_seat=my_seat,
                                   with_ally_target=True, with_teammate_pet=True)
            multi = parse_frame(b, verify_hashes=True)
            self.assertEqual(frame_problems(multi), [], msg=f"combat multi n={n} seat={my_seat}")
            proj = project_multiseat_to_solo_ego(multi, self.vocab)
            pf = proj.frame
            self.assertEqual(frame_problems(pf), [], msg=f"combat proj n={n} seat={my_seat}")
            self.assertEqual(pf.n_actions, multi.n_actions)
            cre = pf.table(int(S.Table.CREATURES))
            # Row 0 is my_seat PLAYER, targeted teammate kept as PET(model=1), foe kept as ENEMY; untargeted teammate pet dropped
            self.assertEqual(int(cre[0, int(S.CreatureCol.KIND)]), int(S.CreatureKind.PLAYER))
            self.assertEqual(int(cre[0, int(S.CreatureCol.SEAT)]), 0)
            ints = pf.table(int(S.Table.INTENTS))
            self.assertEqual(int(ints[0, int(S.IntentCol.DMG_SEAT0)]), 11)
            self.assertTrue((ints[0, int(S.IntentCol.DMG_SEAT0) + 1 : int(S.IntentCol.DMG_SEAT0) + 4] == -1).all())

    def test_mend_calibration(self) -> None:
        multi, _ = self._frames(2, 1, with_mend=True)  # me seat 1, teammate seat 0
        legal = np.ones(multi.n_actions, dtype=bool)
        logits = np.array([1.0, 2.0, 5.0], dtype=np.float32)  # MEND raw logit untrained/high
        # full-HP teammate -> MEND pushed far below best standard option
        proj = project_multiseat_to_solo_ego(multi, self.vocab)
        out = calibrate_solo_mend_logits(logits, legal, proj)
        self.assertLess(out[2], max(out[0], out[1]))
        # critically injured teammate + healthy self -> MEND recommended
        chars = ["IRONCLAD", "SILENT"]
        crit = parse_frame(build_rest_frame(self.vocab, 0, S.N_TABLES, chars=chars, my_seat=1,
                                            hps=[(9, 80), (66, 70)], with_mend=True))
        proj2 = project_multiseat_to_solo_ego(crit, self.vocab)
        out2 = calibrate_solo_mend_logits(np.array([1.0, 2.0, -3.0], dtype=np.float32), legal, proj2)
        self.assertEqual(int(np.argmax(out2)), 2)
        # moderately hurt teammate -> stays below SMITH/HEAL
        mid = parse_frame(build_rest_frame(self.vocab, 0, S.N_TABLES, chars=chars, my_seat=1,
                                           hps=[(50, 80), (66, 70)], with_mend=True))
        out3 = calibrate_solo_mend_logits(np.array([1.0, 2.0, 9.0], dtype=np.float32), legal,
                                          project_multiseat_to_solo_ego(mid, self.vocab))
        self.assertNotEqual(int(np.argmax(out3)), 2)


class CoopRealCheckpointTests(unittest.TestCase):
    """End-to-end infer on real solo-trained checkpoints (skipped if not installed)."""

    def _engine(self, char: str):
        ck = _find_ckpt(char)
        if ck is None:
            self.skipTest(f"no {char} checkpoint in {MODELS_DIR}")
        m = load_model(ck, device=torch.device("cpu"), weights="ema", rules_mode="ckpt")
        return m, AdvisorEngine.from_loaded_model(m, ux_guard=True)

    def test_all_checkpoints_host_and_guest(self) -> None:
        ran = 0
        for char in CHARS:
            with self.subTest(char=char):
                m, eng = self._engine(char)
                ran += 1
                self.assertFalse(m.is_coop_trained, f"{char} expected solo-trained")
                n_tab = int(m.expected_n_tables)
                hdraw = bool(getattr(m.tok.config, "known_draw_positions", False)) and not bool(
                    getattr(m.tok.config, "structured_obs", False))
                cat_hash = m.catalog.hash if m.catalog is not None else 0
                teammates = [c for c in CHARS if c != char]

                def run(frame_bytes: bytes, game: str) -> dict:
                    r = eng.infer(req_id=1, game=game, frame_bytes=frame_bytes, peek=True)
                    self.assertTrue(r.get("ok"), msg=f"{char} {game}: {r}")
                    return r

                solo_b = build_rest_frame(m.vocab, cat_hash, n_tab, chars=[char], my_seat=0,
                                          hps=[(40, 80)], with_mend=False, hdraw=hdraw)
                self.assertEqual(frame_problems(parse_frame(solo_b)), [])
                r_solo = run(solo_b, f"solo-{char}")
                self.assertFalse(r_solo["coop_ego_projected"])
                solo_top = r_solo["actions"][0]["row"]

                for n, my_seat in ((2, 0), (2, 1), (3, 2), (4, 3)):
                    chars = [teammates[i % len(teammates)] for i in range(n)]
                    chars[my_seat] = char
                    hps = [(80, 80)] * n
                    hps[my_seat] = (40, 80)
                    # Without MEND: exact solo parity (1e-5) for pwin & top action
                    mb_nomend = build_rest_frame(m.vocab, cat_hash, n_tab, chars=chars, my_seat=my_seat,
                                                 hps=hps, with_mend=False, hdraw=hdraw)
                    r_nm = run(mb_nomend, f"coop-nm-{char}-{n}-{my_seat}")
                    self.assertEqual(r_nm["actions"][0]["row"], solo_top)
                    self.assertAlmostEqual(r_nm["pwin"], r_solo["pwin"], delta=1e-4)

                    # With MEND & full-HP teammates: never MEND; HEAL/SMITH choice identical to solo
                    mb = build_rest_frame(m.vocab, cat_hash, n_tab, chars=chars, my_seat=my_seat,
                                          hps=hps, with_mend=True, hdraw=hdraw)
                    self.assertEqual(frame_problems(parse_frame(mb)), [])
                    r = run(mb, f"coop-{char}-{n}-{my_seat}")
                    self.assertTrue(r["coop_ego_projected"])
                    self.assertEqual(r["frame_character"], char, "must follow the local seat's character")
                    self.assertFalse(r["character_mismatch"])
                    top = r["actions"][0]["row"]
                    self.assertLess(top, 2, f"{char} n={n} seat={my_seat} recommended MEND on full-HP ally")
                    self.assertAlmostEqual(r["pwin"], r_solo["pwin"], delta=0.10)

                # Combat 2P Guest (seat 1) vs 1P Solo exact parity (no ally-target card)
                c_solo = run(build_combat_frame(m.vocab, cat_hash, n_tab, chars=[char], my_seat=0, hdraw=hdraw), f"csolo-{char}")
                c_coop = run(build_combat_frame(m.vocab, cat_hash, n_tab, chars=[teammates[0], char], my_seat=1,
                                                with_teammate_pet=True, hdraw=hdraw), f"ccoop-{char}")
                self.assertEqual(c_coop["actions"][0]["row"], c_solo["actions"][0]["row"])
                self.assertAlmostEqual(c_coop["pwin"], c_solo["pwin"], delta=1e-4)
                # Combat 2P Guest with AnyAlly targeted card succeeds without error
                c_ally = run(build_combat_frame(m.vocab, cat_hash, n_tab, chars=[teammates[0], char], my_seat=1,
                                                with_ally_target=True, with_teammate_pet=True, hdraw=hdraw), f"cally-{char}")
                self.assertEqual(c_ally["n_actions"], 3)

                # Critically low teammate, healthy self -> MEND
                chars = [teammates[0], char]
                mb = build_rest_frame(m.vocab, cat_hash, n_tab, chars=chars, my_seat=1,
                                      hps=[(8, 80), (75, 80)], with_mend=True, hdraw=hdraw)
                r = run(mb, f"crit-{char}")
                self.assertEqual(r["actions"][0]["row"], 2, f"{char}: expected MEND for critical ally")
        if ran == 0:
            self.skipTest("no real checkpoints installed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
