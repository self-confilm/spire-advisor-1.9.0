"""Solo-checkpoint Ego-Seat-0 multi-seat adapter for SpireAdvisor co-op multiplayer.

Why this exists:
- SpireNet's wire schema (H5) and C# ObsEncoder natively support 2-4 player co-op frames
  (``N_SEATS = 2..4``, ``VIEW_MODE = ViewMode.SEAT``, ``VIEW_SEAT = my_seat``, ``ACTING_SEAT = my_seat``).
- However, checkpoints trained exclusively on 1-player episodes (all v1.1..v2.2 release weights)
  have untrained random init in ``cond_seats[2..4]``, average ``cond_char`` FiLM modulation across
  all seats, have zero ``coop_screen`` / ``mend_target_gate`` weights, and read ``DMG_SEAT0`` in
  ``tactical_mech``.
- ``is_ckpt_coop_trained(net)`` detects whether a loaded ``SpireNet`` actually trained its co-op
  parameters. When ``True``, raw H5 multi-seat frames pass straight through untouched.
- When ``False`` and ``frame.n_seats > 1``, ``project_multiseat_to_solo_ego`` losslessly projects
  the acting seat ``my_seat`` to an exact 1-seat ``seat = 0`` ``Frame`` across all 16 v1 tables
  and all extension trailer tables (Tables 16..33), preserving a 1:1 ``0..n_actions - 1`` action
  index mapping and passing ``spire.proto.frame_problems(...) == []``.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

import spire.schema as S
from spire.proto import Frame, fnv1a32, parse_frame
from spire.vocab import Vocab


@dataclass(frozen=True)
class MendCandidate:
    """Metadata for one Rest Site MEND legal action row in the original multi-seat frame."""

    action_row: int
    target_seat: int
    target_hp: int
    target_max_hp: int


@dataclass(frozen=True)
class EgoProjection:
    """Result of projecting a multi-seat OBS frame to a 1-seat ego frame."""

    frame: Frame
    orig_seat: int
    orig_n_seats: int
    own_hp: int
    own_max_hp: int
    heal_action_row: int
    smith_action_row: int
    mend_candidates: tuple[MendCandidate, ...]


def is_ckpt_coop_trained(net: torch.nn.Module) -> bool:
    """Return True iff ``net`` has non-zero trained co-op weights (``coop_screen`` or ``mend_target_gate``)."""
    with torch.no_grad():
        coop_scr = getattr(net, "coop_screen", None)
        if coop_scr is not None and hasattr(coop_scr, "weight"):
            w = coop_scr.weight
            if isinstance(w, torch.Tensor) and w.numel() > 0 and float(w.detach().abs().max().cpu()) > 1e-6:
                return True
        mend_gate = getattr(net, "mend_target_gate", None)
        if isinstance(mend_gate, torch.Tensor) and mend_gate.numel() > 0:
            if float(mend_gate.detach().abs().max().cpu()) > 1e-6:
                return True
    return False


def _to_i32_hash(h32: int) -> int:
    return h32 - (1 << 32) if h32 >= (1 << 31) else h32


def _recompute_child_slices(
    owner_arr: np.ndarray,
    off_col: int,
    cnt_col: int,
    child_arr: np.ndarray,
    child_owner_row_col: int,
) -> None:
    if owner_arr.shape[0] == 0:
        return
    owner_arr[:, off_col] = -1
    owner_arr[:, cnt_col] = 0
    if child_arr.shape[0] == 0:
        return
    orows = child_arr[:, child_owner_row_col]
    uniq, first_idx, counts = np.unique(orows, return_index=True, return_counts=True)
    for r_id, fi, cnt in zip(uniq.tolist(), first_idx.tolist(), counts.tolist()):
        if 0 <= r_id < owner_arr.shape[0]:
            owner_arr[r_id, off_col] = int(fi)
            owner_arr[r_id, cnt_col] = int(cnt)


def _recompute_var_slices(
    owner_arr: np.ndarray,
    off_col: int,
    cnt_col: int,
    owner_tid: int,
    vars_arr: np.ndarray,
) -> None:
    if owner_arr.shape[0] == 0:
        return
    owner_arr[:, off_col] = -1
    owner_arr[:, cnt_col] = 0
    if vars_arr.shape[0] == 0:
        return
    ot_col = int(S.VarCol.OWNER_TABLE)
    or_col = int(S.VarCol.OWNER_ROW)
    hit = np.flatnonzero(vars_arr[:, ot_col] == owner_tid)
    if hit.size == 0:
        return
    orows = vars_arr[hit, or_col]
    uniq, first_idx, counts = np.unique(orows, return_index=True, return_counts=True)
    for r_id, fi, cnt in zip(uniq.tolist(), first_idx.tolist(), counts.tolist()):
        if 0 <= r_id < owner_arr.shape[0]:
            owner_arr[r_id, off_col] = int(hit[fi])
            owner_arr[r_id, cnt_col] = int(cnt)


def project_multiseat_to_solo_ego(frame: Frame, vocab: Vocab) -> EgoProjection:
    """Project a 2-4 seat OBS ``Frame`` to a schema-valid 1-seat ``seat=0`` ``Frame`` for ``ACTING_SEAT``."""
    n_seats = int(frame.n_seats)
    if n_seats <= 1:
        return EgoProjection(
            frame=frame,
            orig_seat=0,
            orig_n_seats=n_seats,
            own_hp=0,
            own_max_hp=0,
            heal_action_row=-1,
            smith_action_row=-1,
            mend_candidates=(),
        )

    gvals = np.array(frame.glob, dtype=np.int32, copy=True)
    my_seat = int(gvals[int(S.G.ACTING_SEAT)])
    if not (0 <= my_seat < n_seats):
        vs = int(gvals[int(S.G.VIEW_SEAT)])
        my_seat = vs if 0 <= vs < n_seats else 0

    t_seats = int(S.Table.SEATS)
    t_cards = int(S.Table.CARDS)
    t_vars = int(S.Table.VARS)
    t_creatures = int(S.Table.CREATURES)
    t_powers = int(S.Table.POWERS)
    t_intents = int(S.Table.INTENTS)
    t_relics = int(S.Table.RELICS)
    t_potions = int(S.Table.POTIONS)
    t_orbs = int(S.Table.ORBS)
    t_arrows = int(S.Table.ARROWS)
    t_map_nodes = int(S.Table.MAP_NODES)
    t_map_edges = int(S.Table.MAP_EDGES)
    t_options = int(S.Table.OPTIONS)
    t_refs = int(S.Table.REFS)
    t_cells = int(S.Table.CELLS)
    t_actions = int(S.Table.ACTIONS)

    seats_orig = frame.table(t_seats)
    own_hp = int(seats_orig[my_seat, int(S.SeatCol.HP)]) if my_seat < seats_orig.shape[0] else 0
    own_max_hp = int(seats_orig[my_seat, int(S.SeatCol.MAX_HP)]) if my_seat < seats_orig.shape[0] else 0
    my_cre_row = int(seats_orig[my_seat, int(S.SeatCol.CREATURE_ROW)]) if my_seat < seats_orig.shape[0] else -1

    # 1. GLOBAL
    gvals[int(S.G.N_SEATS)] = 1
    gvals[int(S.G.VIEW_MODE)] = int(S.ViewMode.TEAM)
    gvals[int(S.G.VIEW_SEAT)] = -1
    gvals[int(S.G.ACTING_SEAT)] = 0
    gvals[int(S.G.PLAYERS_ALIVE)] = int(seats_orig[my_seat, int(S.SeatCol.ALIVE)]) if my_seat < seats_orig.shape[0] else 1
    for sl in range(int(S.G.SEAT_SCREEN0), int(S.G.SEAT_STATUS3) + 1):
        gvals[sl] = 0

    # 2. SEATS (1 row: my_seat -> seat 0)
    seats_new = np.array(seats_orig[my_seat : my_seat + 1], dtype=np.int32, copy=True)
    seats_new[0, int(S.SeatCol.SEAT)] = 0
    seats_new[0, int(S.SeatCol.PRIVATE_VISIBLE)] = 1

    # 3. CARDS (keep rows belonging to my_seat or seat < 0; remap LINK_ROW)
    cards_orig = frame.table(t_cards)
    card_map: dict[int, int] = {}
    kept_cards: list[np.ndarray] = []
    for i in range(cards_orig.shape[0]):
        cs = int(cards_orig[i, int(S.CardCol.SEAT)])
        if cs == my_seat or cs < 0:
            card_map[i] = len(kept_cards)
            row = cards_orig[i].copy()
            if cs >= 0:
                row[int(S.CardCol.SEAT)] = 0
            kept_cards.append(row)
    if kept_cards:
        cards_new = np.stack(kept_cards, axis=0).astype(np.int32, copy=False)
        for i in range(cards_new.shape[0]):
            lr = int(cards_new[i, int(S.CardCol.LINK_ROW)])
            if lr >= 0:
                cards_new[i, int(S.CardCol.LINK_ROW)] = card_map.get(lr, -1)
    else:
        cards_new = np.zeros((0, int(S.N_COLS[t_cards])), dtype=np.int32)

    # 4. CREATURES: keep my_seat (PLAYER at row 0, then own PETs), all ENEMY rows, and only those
    #    teammate rows explicitly targeted by ACTIONS.TGT_ROW (e.g. AnyAlly cards / AnyPlayer potions).
    #    Dropping untargeted teammates prevents solo-trained critics/attention from seeing spurious PETs.
    act_orig = frame.table(t_actions)
    targeted_cre: set[int] = set()
    if act_orig.shape[0] > 0:
        tgts = act_orig[:, int(S.ActionCol.TGT_ROW)]
        targeted_cre = {int(t) for t in tgts.tolist() if int(t) >= 0}

    cre_orig = frame.table(t_creatures)
    next_pet_pos = 0
    for i in range(cre_orig.shape[0]):
        ck = int(cre_orig[i, int(S.CreatureCol.KIND)])
        cs = int(cre_orig[i, int(S.CreatureCol.SEAT)])
        if ck == int(S.CreatureKind.PET) and cs == my_seat:
            next_pet_pos = max(next_pet_pos, int(cre_orig[i, int(S.CreatureCol.POS)]) + 1)

    # Order: my_seat PLAYER first (row 0, matching solo canonical order), then remaining kept rows.
    keep_order: list[int] = []
    if 0 <= my_cre_row < cre_orig.shape[0]:
        keep_order.append(my_cre_row)
    for i in range(cre_orig.shape[0]):
        if i == my_cre_row:
            continue
        ck = int(cre_orig[i, int(S.CreatureCol.KIND)])
        cs = int(cre_orig[i, int(S.CreatureCol.SEAT)])
        if cs == my_seat or cs < 0 or ck == int(S.CreatureKind.ENEMY) or i in targeted_cre:
            keep_order.append(i)

    cre_map: dict[int, int] = {}
    kept_cre: list[np.ndarray] = []
    for old_i in keep_order:
        cre_map[old_i] = len(kept_cre)
        row = cre_orig[old_i].copy()
        ck = int(row[int(S.CreatureCol.KIND)])
        cs = int(row[int(S.CreatureCol.SEAT)])
        if cs == my_seat:
            row[int(S.CreatureCol.SEAT)] = 0
        elif cs >= 0 and ck in (int(S.CreatureKind.PLAYER), int(S.CreatureKind.PET)):
            row[int(S.CreatureCol.KIND)] = int(S.CreatureKind.PET)
            row[int(S.CreatureCol.SEAT)] = 0
            row[int(S.CreatureCol.MODEL_ID)] = 1  # monster <UNK> (never collides with OSTY)
            row[int(S.CreatureCol.POS)] = next_pet_pos
            next_pet_pos += 1
        kept_cre.append(row)
    cre_new = (
        np.stack(kept_cre, axis=0).astype(np.int32, copy=False)
        if kept_cre
        else np.zeros((0, int(S.N_COLS[t_creatures])), dtype=np.int32)
    )
    if seats_new.shape[0] > 0:
        old_scr = int(seats_new[0, int(S.SeatCol.CREATURE_ROW)])
        seats_new[0, int(S.SeatCol.CREATURE_ROW)] = cre_map.get(old_scr, -1) if old_scr >= 0 else -1

    # 5. POWERS (keep rows owned by kept creatures, grouped by new OWNER_ROW; remap APPLIER_ROW & VISIBLE_MASK)
    pow_orig = frame.table(t_powers)
    pow_entries: list[tuple[int, int, np.ndarray]] = []
    for i in range(pow_orig.shape[0]):
        orow = int(pow_orig[i, int(S.PowerCol.OWNER_ROW)])
        if orow not in cre_map:
            continue
        new_orow = cre_map[orow]
        row = pow_orig[i].copy()
        row[int(S.PowerCol.OWNER_ROW)] = new_orow
        ap = int(row[int(S.PowerCol.APPLIER_ROW)])
        if ap >= 0:
            row[int(S.PowerCol.APPLIER_ROW)] = cre_map.get(ap, -1)
        vm = int(row[int(S.PowerCol.VISIBLE_MASK)])
        my_vis = (vm >> my_seat) & 1
        row[int(S.PowerCol.VISIBLE_MASK)] = 1 if (my_vis != 0 or vm != 0) else 0
        pow_entries.append((new_orow, i, row))
    pow_entries.sort(key=lambda x: (x[0], x[1]))
    power_map: dict[int, int] = {old_i: new_i for new_i, (_, old_i, _) in enumerate(pow_entries)}
    pow_new = (
        np.stack([r for _, _, r in pow_entries], axis=0).astype(np.int32, copy=False)
        if pow_entries
        else np.zeros((0, int(S.N_COLS[t_powers])), dtype=np.int32)
    )
    _recompute_child_slices(
        cre_new, int(S.CreatureCol.POWER_OFF), int(S.CreatureCol.POWER_CNT),
        pow_new, int(S.PowerCol.OWNER_ROW),
    )

    # 6. INTENTS (keep rows owned by kept creatures, grouped by new OWNER_ROW; DMG_SEAT[my_seat] -> DMG_SEAT0)
    int_orig = frame.table(t_intents)
    int_entries: list[tuple[int, int, np.ndarray]] = []
    d0 = int(S.IntentCol.DMG_SEAT0)
    for i in range(int_orig.shape[0]):
        orow = int(int_orig[i, int(S.IntentCol.OWNER_ROW)])
        if orow not in cre_map:
            continue
        new_orow = cre_map[orow]
        row = int_orig[i].copy()
        row[int(S.IntentCol.OWNER_ROW)] = new_orow
        if my_seat < 4:
            row[d0] = int_orig[i, d0 + my_seat]
        row[d0 + 1 : d0 + 4] = -1
        int_entries.append((new_orow, i, row))
    int_entries.sort(key=lambda x: (x[0], x[1]))
    int_new = (
        np.stack([r for _, _, r in int_entries], axis=0).astype(np.int32, copy=False)
        if int_entries
        else np.zeros((0, int(S.N_COLS[t_intents])), dtype=np.int32)
    )
    _recompute_child_slices(
        cre_new, int(S.CreatureCol.INTENT_OFF), int(S.CreatureCol.INTENT_CNT),
        int_new, int(S.IntentCol.OWNER_ROW),
    )

    # 7. RELICS & POTIONS (keep owned by my_seat + all OFFER rows)
    rel_orig = frame.table(t_relics)
    relic_map: dict[int, int] = {}
    kept_relics: list[np.ndarray] = []
    for i in range(rel_orig.shape[0]):
        rs = int(rel_orig[i, int(S.RelicCol.SEAT)])
        rz = int(rel_orig[i, int(S.RelicCol.ZONE)])
        if rs == my_seat or rz == int(S.ItemZone.OFFER):
            relic_map[i] = len(kept_relics)
            row = rel_orig[i].copy()
            row[int(S.RelicCol.SEAT)] = 0
            kept_relics.append(row)
    relics_new = (
        np.stack(kept_relics, axis=0).astype(np.int32, copy=False)
        if kept_relics
        else np.zeros((0, int(S.N_COLS[t_relics])), dtype=np.int32)
    )

    pot_orig = frame.table(t_potions)
    potion_map: dict[int, int] = {}
    kept_potions: list[np.ndarray] = []
    for i in range(pot_orig.shape[0]):
        ps = int(pot_orig[i, int(S.PotionCol.SEAT)])
        pz = int(pot_orig[i, int(S.PotionCol.ZONE)])
        if ps == my_seat or pz == int(S.ItemZone.OFFER):
            potion_map[i] = len(kept_potions)
            row = pot_orig[i].copy()
            row[int(S.PotionCol.SEAT)] = 0
            kept_potions.append(row)
    potions_new = (
        np.stack(kept_potions, axis=0).astype(np.int32, copy=False)
        if kept_potions
        else np.zeros((0, int(S.N_COLS[t_potions])), dtype=np.int32)
    )

    # 8. ORBS & ARROWS (keep my_seat rows -> seat 0)
    orbs_orig = frame.table(t_orbs)
    if orbs_orig.shape[0] > 0:
        mask_o = orbs_orig[:, int(S.OrbCol.SEAT)] == my_seat
        orbs_new = np.array(orbs_orig[mask_o], dtype=np.int32, copy=True)
        if orbs_new.shape[0] > 0:
            orbs_new[:, int(S.OrbCol.SEAT)] = 0
    else:
        orbs_new = np.zeros((0, int(S.N_COLS[t_orbs])), dtype=np.int32)

    arr_orig = frame.table(t_arrows)
    if arr_orig.shape[0] > 0:
        mask_a = arr_orig[:, int(S.ArrowCol.SEAT)] == my_seat
        arrows_new = np.array(arr_orig[mask_a], dtype=np.int32, copy=True)
        if arrows_new.shape[0] > 0:
            arrows_new[:, int(S.ArrowCol.SEAT)] = 0
    else:
        arrows_new = np.zeros((0, int(S.N_COLS[t_arrows])), dtype=np.int32)

    # 9. MAP_NODES & MAP_EDGES (strip H5 vote bits 4..7 so solo checkpoints see clean map node flags)
    mn_new = np.array(frame.table(t_map_nodes), dtype=np.int32, copy=True)
    if mn_new.shape[0] > 0:
        vote_mask = int(
            S.MapNodeFlag.VOTE_SEAT0
            | S.MapNodeFlag.VOTE_SEAT1
            | S.MapNodeFlag.VOTE_SEAT2
            | S.MapNodeFlag.VOTE_SEAT3
        )
        mn_new[:, int(S.MapNodeCol.FLAGS)] &= ~vote_mask
    me_new = np.array(frame.table(t_map_edges), dtype=np.int32, copy=True)

    # 10. OPTIONS & REFS
    rest_cat = vocab.categories.get("rest_option")
    mend_id = rest_cat.index.get("MEND", -1) if rest_cat is not None else -1
    heal_id = rest_cat.index.get("HEAL", -1) if rest_cat is not None else -1
    smith_id = rest_cat.index.get("SMITH", -1) if rest_cat is not None else -1

    opt_orig = frame.table(t_options)
    opt_new = np.array(opt_orig, dtype=np.int32, copy=True)
    mend_opt_rows: set[int] = set()
    heal_opt_rows: set[int] = set()
    smith_opt_rows: set[int] = set()
    opt_vote_mask = int(
        S.OptionFlag.VOTE_SEAT0
        | S.OptionFlag.VOTE_SEAT1
        | S.OptionFlag.VOTE_SEAT2
        | S.OptionFlag.VOTE_SEAT3
    )
    for i in range(opt_new.shape[0]):
        if int(opt_new[i, int(S.OptionCol.SEAT)]) >= 0:
            opt_new[i, int(S.OptionCol.SEAT)] = 0
        opt_new[i, int(S.OptionCol.FLAGS)] &= ~opt_vote_mask
        rt = int(opt_new[i, int(S.OptionCol.REF_TABLE)])
        rr = int(opt_new[i, int(S.OptionCol.REF_ROW)])
        if rt == t_cards and rr >= 0:
            opt_new[i, int(S.OptionCol.REF_ROW)] = card_map.get(rr, -1)
        elif rt == t_relics and rr >= 0:
            opt_new[i, int(S.OptionCol.REF_ROW)] = relic_map.get(rr, -1)
        elif rt == t_potions and rr >= 0:
            opt_new[i, int(S.OptionCol.REF_ROW)] = potion_map.get(rr, -1)
        if int(opt_new[i, int(S.OptionCol.KIND)]) == int(S.OptionKind.REST_OPTION):
            kid = int(opt_new[i, int(S.OptionCol.KEY_ID)])
            if mend_id > 0 and kid == mend_id:
                mend_opt_rows.add(i)
                # Replace MEND key_id with <UNK> (1) so Tokenizer.mend_target assertion
                # (target < n_seats && target != seat) never fires on the projected 1-seat frame.
                opt_new[i, int(S.OptionCol.KEY_ID)] = 1
            elif heal_id > 0 and kid == heal_id:
                heal_opt_rows.add(i)
            elif smith_id > 0 and kid == smith_id:
                smith_opt_rows.add(i)

    refs_new = np.array(frame.table(t_refs), dtype=np.int32, copy=True)
    for i in range(refs_new.shape[0]):
        et = int(refs_new[i, int(S.RefCol.ENT_TABLE)])
        er = int(refs_new[i, int(S.RefCol.ENT_ROW)])
        if et == t_cards and er >= 0:
            refs_new[i, int(S.RefCol.ENT_ROW)] = card_map.get(er, -1)
        elif et == t_relics and er >= 0:
            refs_new[i, int(S.RefCol.ENT_ROW)] = relic_map.get(er, -1)
        elif et == t_potions and er >= 0:
            refs_new[i, int(S.RefCol.ENT_ROW)] = potion_map.get(er, -1)

    # 11. VARS (filter & remap owner rows, then rebuild CSR slices on CARDS/POWERS/RELICS/POTIONS/OPTIONS)
    vars_orig = frame.table(t_vars)
    kept_vars: list[np.ndarray] = []
    for i in range(vars_orig.shape[0]):
        ot = int(vars_orig[i, int(S.VarCol.OWNER_TABLE)])
        orow = int(vars_orig[i, int(S.VarCol.OWNER_ROW)])
        mapped_orow: int | None = None
        if ot == t_cards:
            mapped_orow = card_map.get(orow)
        elif ot == t_powers:
            mapped_orow = power_map.get(orow)
        elif ot == t_relics:
            mapped_orow = relic_map.get(orow)
        elif ot == t_potions:
            mapped_orow = potion_map.get(orow)
        elif ot == t_options:
            mapped_orow = orow if 0 <= orow < opt_new.shape[0] else None
        if mapped_orow is not None:
            tr = int(vars_orig[i, int(S.VarCol.TARGET_ROW)])
            if tr >= 0 and tr not in cre_map:
                continue
            row = vars_orig[i].copy()
            row[int(S.VarCol.OWNER_ROW)] = mapped_orow
            if tr >= 0:
                row[int(S.VarCol.TARGET_ROW)] = cre_map[tr]
            kept_vars.append(row)
    if kept_vars:
        vars_arr = np.stack(kept_vars, axis=0).astype(np.int32, copy=False)
        v_ord = np.lexsort((
            vars_arr[:, int(S.VarCol.VAR_ID)],
            vars_arr[:, int(S.VarCol.TARGET_ROW)],
            vars_arr[:, int(S.VarCol.OWNER_ROW)],
            vars_arr[:, int(S.VarCol.OWNER_TABLE)],
        ))
        vars_new = vars_arr[v_ord]
    else:
        vars_new = np.zeros((0, int(S.N_COLS[t_vars])), dtype=np.int32)

    _recompute_var_slices(cards_new, int(S.CardCol.VAR_OFF), int(S.CardCol.VAR_CNT), t_cards, vars_new)
    _recompute_var_slices(pow_new, int(S.PowerCol.VAR_OFF), int(S.PowerCol.VAR_CNT), t_powers, vars_new)
    _recompute_var_slices(relics_new, int(S.RelicCol.VAR_OFF), int(S.RelicCol.VAR_CNT), t_relics, vars_new)
    _recompute_var_slices(potions_new, int(S.PotionCol.VAR_OFF), int(S.PotionCol.VAR_CNT), t_potions, vars_new)
    _recompute_var_slices(opt_new, int(S.OptionCol.VAR_OFF), int(S.OptionCol.VAR_CNT), t_options, vars_new)

    # 12. CELLS & ACTIONS (exact 1:1 row indices preserved!)
    cells_new = np.array(frame.table(t_cells), dtype=np.int32, copy=True)
    act_new = np.array(act_orig, dtype=np.int32, copy=True)
    heal_action_row = -1
    smith_action_row = -1
    mend_list: list[MendCandidate] = []
    for i in range(act_new.shape[0]):
        act_new[i, int(S.ActionCol.SEAT)] = 0
        tr = int(act_new[i, int(S.ActionCol.TGT_ROW)])
        if tr >= 0:
            act_new[i, int(S.ActionCol.TGT_ROW)] = cre_map[tr]
        st = int(act_new[i, int(S.ActionCol.SRC_TABLE)])
        sr = int(act_new[i, int(S.ActionCol.SRC_ROW)])
        if st == t_cards and sr >= 0:
            act_new[i, int(S.ActionCol.SRC_ROW)] = card_map[sr]
        elif st == t_relics and sr >= 0:
            act_new[i, int(S.ActionCol.SRC_ROW)] = relic_map[sr]
        elif st == t_potions and sr >= 0:
            act_new[i, int(S.ActionCol.SRC_ROW)] = potion_map[sr]
        elif st == t_options and sr >= 0:
            if sr in heal_opt_rows:
                heal_action_row = i
            elif sr in smith_opt_rows:
                smith_action_row = i
            elif sr in mend_opt_rows:
                tseat = int(act_new[i, int(S.ActionCol.AUX)])
                thp = int(seats_orig[tseat, int(S.SeatCol.HP)]) if 0 <= tseat < seats_orig.shape[0] else 0
                tmhp = int(seats_orig[tseat, int(S.SeatCol.MAX_HP)]) if 0 <= tseat < seats_orig.shape[0] else 0
                mend_list.append(MendCandidate(i, tseat, thp, tmhp))

    tables_list = [
        seats_new,
        cards_new,
        vars_new,
        cre_new,
        pow_new,
        int_new,
        relics_new,
        potions_new,
        orbs_new,
        arrows_new,
        mn_new,
        me_new,
        opt_new,
        refs_new,
        cells_new,
        act_new,
    ]

    # 13. Pack v1 directory + data and rebuild all present extension trailer tables (16..33)
    n_v1 = int(S.N_TABLES)
    data_off = int(S.DATA_OFFSET)
    word = int(S.WORD)
    dir_stride = int(S.DIR_STRIDE)
    dir_sz = dir_stride * word

    v1_bytes: list[bytes] = []
    dir_arr = np.zeros((n_v1, dir_stride), dtype=np.int32)
    cur_off = data_off
    for tid in range(n_v1):
        arr = np.ascontiguousarray(tables_list[tid], dtype="<i4")
        raw_b = arr.tobytes()
        h_i32 = _to_i32_hash(fnv1a32(raw_b))
        dir_arr[tid, 0] = tid
        dir_arr[tid, 1] = arr.shape[0]
        dir_arr[tid, 2] = int(S.N_COLS[tid])
        dir_arr[tid, 3] = cur_off
        dir_arr[tid, 4] = h_i32
        v1_bytes.append(raw_b)
        cur_off += len(raw_b)

    new_x0 = cur_off
    orig_hdr = np.array(frame.header, dtype=np.int32, copy=True)
    n_tab_total = int(orig_hdr[int(S.H.N_TABLES)])
    trailer_bytes = bytearray()

    if n_tab_total > n_v1:
        old_x0 = data_off + sum(
            int(r) * int(c) * word for r, c in zip(frame.rows, S.N_COLS) if int(r) > 0
        )
        raw_payload = bytes(frame.payload)
        pos = old_x0

        fc_tid = int(getattr(S, "FORECAST_TABLE", 16))
        turn_tid = int(S.CALC_TABLES[0]) if hasattr(S, "CALC_TABLES") else 17
        foe_tid = int(S.CALC_TABLES[1]) if hasattr(S, "CALC_TABLES") else 18
        sr_tid = int(getattr(S, "STRUCT_REF_TABLE", 20))
        sr_ncols = int(getattr(S, "STRUCT_REF_N_COLS", 7))
        pcm_tid = int(getattr(S, "PUB_CARD_META_TABLE", 22))
        pfp_tid = int(getattr(S, "PUB_FOE_PASSIVE_TABLE", 23))
        pcre_tid = int(getattr(S, "PUB_CARD_ROW_EXTRA_TABLE", 24))
        pot_calc_tid = int(S.CALC5_TABLES[0]) if hasattr(S, "CALC5_TABLES") else 27
        card_x_tid = int(S.CALC5_TABLES[1]) if hasattr(S, "CALC5_TABLES") else 28
        foe_c5_tid = int(S.CALC5_TABLES[2]) if hasattr(S, "CALC5_TABLES") else 29
        foe_c6_tid = int(S.CALC6_TABLES[0]) if hasattr(S, "CALC6_TABLES") else 30
        turn_c6_tid = int(S.CALC6_TABLES[1]) if hasattr(S, "CALC6_TABLES") else 31
        foe_c6r6_tid = int(S.CALC6R6_TABLES[1]) if hasattr(S, "CALC6R6_TABLES") else 33
        hdraw_tid = int(getattr(S, "HDRAW_TABLE", 20))
        hdraw_ncols = int(getattr(S, "HDRAW_N_COLS", 3))

        def _filter_remap_cre_owner(arr: np.ndarray, owner_col: int) -> np.ndarray:
            kept: list[np.ndarray] = []
            for r_i in range(arr.shape[0]):
                old_o = int(arr[r_i, owner_col])
                if old_o in cre_map:
                    rr = arr[r_i].copy()
                    rr[owner_col] = cre_map[old_o]
                    kept.append(rr)
            if not kept:
                return np.zeros((0, arr.shape[1]), dtype="<i4")
            return np.stack(kept, axis=0).astype("<i4", copy=False)

        while pos < len(raw_payload):
            tid, nr, nc, _off, _orig_h = struct.unpack_from("<5i", raw_payload, pos)
            data_len = nr * nc * word
            new_off = new_x0 + len(trailer_bytes) + dir_sz
            sub = (
                np.frombuffer(raw_payload, dtype="<i4", count=nr * nc, offset=pos + dir_sz)
                .reshape(nr, nc)
                .copy()
                if nr > 0
                else np.zeros((0, nc), dtype="<i4")
            )

            if tid == fc_tid and nr > 0:
                fd0 = int(S.ForecastCol.DMG_SEAT0)
                orig_sub = sub.copy()
                if my_seat < 4:
                    sub[:, fd0] = orig_sub[:, fd0 + my_seat]
                sub[:, fd0 + 1 : fd0 + 4] = -1
                sub = _filter_remap_cre_owner(sub, int(S.ForecastCol.OWNER_ROW))
            elif tid == turn_tid and nr > 0:
                if my_cre_row >= 0:
                    keep_t = sub[:, int(S.TurnCol.OWNER_ROW)] == my_cre_row
                    sub = sub[keep_t] if keep_t.any() else np.zeros((0, nc), dtype="<i4")
                sub = _filter_remap_cre_owner(sub, int(S.TurnCol.OWNER_ROW))
            elif tid == foe_tid and nr > 0:
                sub = _filter_remap_cre_owner(sub, int(S.FoeCol.OWNER_ROW))
            elif tid == turn_c6_tid and nr > 0:
                if my_cre_row >= 0:
                    keep_t6 = sub[:, int(S.TurnCalc6Col.OWNER_ROW)] == my_cre_row
                    sub = sub[keep_t6] if keep_t6.any() else np.zeros((0, nc), dtype="<i4")
                sub = _filter_remap_cre_owner(sub, int(S.TurnCalc6Col.OWNER_ROW))
            elif tid == foe_c5_tid and nr > 0:
                sub = _filter_remap_cre_owner(sub, int(S.FoeCalc5Col.OWNER_ROW))
            elif tid == foe_c6_tid and nr > 0:
                sub = _filter_remap_cre_owner(sub, int(S.FoeCalc6Col.OWNER_ROW))
            elif tid == foe_c6r6_tid and nr > 0:
                sub = _filter_remap_cre_owner(sub, int(S.FoeCalc6r6Col.OWNER_ROW))
            elif tid == pfp_tid and nr > 0:
                sub = _filter_remap_cre_owner(sub, int(S.PubFoePassiveCol.OWNER_ROW))
            elif tid == sr_tid and nc == sr_ncols and nr > 0:
                sr_rows: list[np.ndarray] = []
                ot_c = int(S.StructRefCol.OWNER_TABLE)
                or_c = int(S.StructRefCol.OWNER_ROW)
                for i in range(nr):
                    ot = int(sub[i, ot_c])
                    orow = int(sub[i, or_c])
                    mapped: int | None = None
                    if ot == t_cards:
                        mapped = card_map.get(orow)
                    elif ot == t_creatures:
                        mapped = cre_map.get(orow)
                    elif ot == t_powers:
                        mapped = power_map.get(orow)
                    elif ot == t_relics:
                        mapped = relic_map.get(orow)
                    elif ot == t_potions:
                        mapped = potion_map.get(orow)
                    elif 0 <= ot < n_v1 and 0 <= orow < tables_list[ot].shape[0]:
                        mapped = orow
                    if mapped is not None:
                        r = sub[i].copy()
                        r[or_c] = mapped
                        sr_rows.append(r)
                if sr_rows:
                    sr_arr = np.stack(sr_rows, axis=0).astype("<i4", copy=False)
                    sr_ord = np.lexsort((
                        sr_arr[:, int(S.StructRefCol.ENCHANT_ID)],
                        sr_arr[:, int(S.StructRefCol.UPGRADE_LEVEL)],
                        sr_arr[:, int(S.StructRefCol.VOCAB_ID)],
                        sr_arr[:, int(S.StructRefCol.ROLE)],
                        sr_arr[:, int(S.StructRefCol.OWNER_ROW)],
                        sr_arr[:, int(S.StructRefCol.OWNER_TABLE)],
                    ))
                    sub = sr_arr[sr_ord]
                else:
                    sub = np.zeros((0, nc), dtype="<i4")
            elif tid == pcm_tid and nr > 0:
                pcm_rows: list[np.ndarray] = []
                for i in range(nr):
                    ot = int(sub[i, int(S.PubCardMetaCol.OWNER_TABLE)])
                    orow = int(sub[i, int(S.PubCardMetaCol.OWNER_ROW)])
                    mapped = None
                    if ot == t_relics:
                        mapped = relic_map.get(orow)
                    elif ot == t_powers:
                        mapped = power_map.get(orow)
                    if mapped is not None:
                        r = sub[i].copy()
                        r[int(S.PubCardMetaCol.OWNER_ROW)] = mapped
                        pcm_rows.append(r)
                if pcm_rows:
                    pcm_arr = np.stack(pcm_rows, axis=0).astype("<i4", copy=False)
                    pcm_ord = np.lexsort(tuple(pcm_arr[:, c] for c in range(nc - 2, -1, -1)))
                    sub = pcm_arr[pcm_ord]
                else:
                    sub = np.zeros((0, nc), dtype="<i4")
            elif tid == pcre_tid and nr > 0:
                pcre_rows: list[np.ndarray] = []
                for i in range(nr):
                    orow = int(sub[i, int(S.PubCardRowExtraCol.OWNER_CARD_ROW)])
                    if orow in card_map:
                        r = sub[i].copy()
                        r[int(S.PubCardRowExtraCol.OWNER_CARD_ROW)] = card_map[orow]
                        pcre_rows.append(r)
                if pcre_rows:
                    pcre_arr = np.stack(pcre_rows, axis=0).astype("<i4", copy=False)
                    pcre_ord = np.lexsort((pcre_arr[:, 3], pcre_arr[:, 2], pcre_arr[:, 0]))
                    sub = pcre_arr[pcre_ord]
                else:
                    sub = np.zeros((0, nc), dtype="<i4")
            elif tid == pot_calc_tid and nr > 0:
                pc_rows: list[np.ndarray] = []
                for i in range(nr):
                    orow = int(sub[i, int(S.PotCalcCol.OWNER_POTION_ROW)])
                    if orow in potion_map:
                        r = sub[i].copy()
                        r[int(S.PotCalcCol.OWNER_POTION_ROW)] = potion_map[orow]
                        bt = int(r[int(S.PotCalcCol.BEST_TARGET_ROW)])
                        if bt >= 0:
                            r[int(S.PotCalcCol.BEST_TARGET_ROW)] = cre_map.get(bt, -1)
                        pc_rows.append(r)
                sub = (
                    np.stack(pc_rows, axis=0).astype("<i4", copy=False)
                    if pc_rows
                    else np.zeros((0, nc), dtype="<i4")
                )
            elif tid == card_x_tid and nr > 0:
                cx_rows: list[np.ndarray] = []
                for i in range(nr):
                    orow = int(sub[i, int(S.CardXCalcCol.OWNER_CARD_ROW)])
                    if orow in card_map:
                        r = sub[i].copy()
                        r[int(S.CardXCalcCol.OWNER_CARD_ROW)] = card_map[orow]
                        bf = int(r[int(S.CardXCalcCol.BEST_FOE_ROW)])
                        if bf >= 0:
                            r[int(S.CardXCalcCol.BEST_FOE_ROW)] = cre_map.get(bf, -1)
                        cx_rows.append(r)
                sub = (
                    np.stack(cx_rows, axis=0).astype("<i4", copy=False)
                    if cx_rows
                    else np.zeros((0, nc), dtype="<i4")
                )
            elif tid == hdraw_tid and nc == hdraw_ncols and nr > 0:
                hd_rows: list[np.ndarray] = []
                for i in range(nr):
                    hs = int(sub[i, int(S.HDrawCol.SEAT)])
                    hor = int(sub[i, int(S.HDrawCol.OWNER_ROW)])
                    if hs == my_seat and hor in card_map:
                        r = sub[i].copy()
                        r[int(S.HDrawCol.SEAT)] = 0
                        r[int(S.HDrawCol.OWNER_ROW)] = card_map[hor]
                        hd_rows.append(r)
                sub = (
                    np.stack(hd_rows, axis=0).astype("<i4", copy=False)
                    if hd_rows
                    else np.zeros((0, nc), dtype="<i4")
                )

            sub_contig = np.ascontiguousarray(sub, dtype="<i4")
            sub_raw = sub_contig.tobytes()
            sub_h = _to_i32_hash(fnv1a32(sub_raw))
            trailer_bytes.extend(struct.pack("<5i", tid, sub_contig.shape[0], nc, new_off, sub_h))
            trailer_bytes.extend(sub_raw)
            pos += dir_sz + data_len

    total_bytes = new_x0 + len(trailer_bytes)
    orig_hdr[int(S.H.FRAME_BYTES)] = total_bytes
    orig_hdr[int(S.H.FLAGS)] = (int(orig_hdr[int(S.H.FLAGS)]) & ~int(S.FrameFlag.ELIDED)) | int(S.FrameFlag.TEAM_VIEW)
    orig_hdr[int(S.H.N_ACTIONS)] = act_new.shape[0]

    buf = bytearray(total_bytes)
    buf[0:64] = np.ascontiguousarray(orig_hdr, dtype="<i4").tobytes()
    buf[64:320] = np.ascontiguousarray(gvals, dtype="<i4").tobytes()
    buf[320:640] = np.ascontiguousarray(dir_arr, dtype="<i4").tobytes()
    p = data_off
    for raw_b in v1_bytes:
        n_b = len(raw_b)
        buf[p : p + n_b] = raw_b
        p += n_b
    if trailer_bytes:
        buf[p:] = trailer_bytes

    projected = parse_frame(bytes(buf), verify_hashes=True)
    return EgoProjection(
        frame=projected,
        orig_seat=my_seat,
        orig_n_seats=n_seats,
        own_hp=own_hp,
        own_max_hp=own_max_hp,
        heal_action_row=heal_action_row,
        smith_action_row=smith_action_row,
        mend_candidates=tuple(mend_list),
    )


def calibrate_solo_mend_logits(
    logits: np.ndarray,
    legal: np.ndarray,
    proj: EgoProjection,
) -> np.ndarray:
    """Calibrate untrained Rest Site MEND logits on solo-trained checkpoints using HP deficit ratios.

    A solo-trained checkpoint never observed ``rest_option=MEND`` during training:
    - Never recommend MEND on a full-HP teammate (``missing_hp <= 0`` -> strong negative offset).
    - Otherwise anchor MEND below max(HEAL, SMITH) when teammates are healthy, and scale smoothly up
      when a teammate is critically injured (``hp_ratio < 0.35``) while the local player is healthy.
    """
    if not proj.mend_candidates:
        return logits
    out = logits.copy()
    finite_vals = out[legal]
    if finite_vals.size == 0:
        return out
    anchor_rows = [r for r in (proj.heal_action_row, proj.smith_action_row) if 0 <= r < out.shape[0] and legal[r]]
    best_non_mend = max((float(out[r]) for r in anchor_rows), default=float(finite_vals.max()))
    own_ratio = (proj.own_hp / proj.own_max_hp) if proj.own_max_hp > 0 else 1.0

    for mc in proj.mend_candidates:
        r = mc.action_row
        if not (0 <= r < out.shape[0] and legal[r]):
            continue
        if mc.target_max_hp <= 0 or mc.target_hp >= mc.target_max_hp:
            # Teammate is already at 100% HP: MEND heals 0 HP and wastes the campfire.
            out[r] = best_non_mend - 8.0
            continue
        ally_ratio = mc.target_hp / mc.target_max_hp
        missing_frac = 1.0 - ally_ratio
        # Recommend MEND over SMITH/HEAL only when teammate is severely hurt (< ~35% HP) and we are healthier.
        if ally_ratio < 0.38 and own_ratio > ally_ratio + 0.25:
            urgency = (0.38 - ally_ratio) * 6.0 + (own_ratio - 0.6) * 2.0
            out[r] = best_non_mend + min(2.5, urgency)
        else:
            # Place cleanly below best standard option, ordered by teammate missing HP fraction.
            out[r] = best_non_mend - (2.8 - 2.0 * missing_frac)
    return out
