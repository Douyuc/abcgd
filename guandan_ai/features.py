"""Fast, pure-Python state and action feature extraction shared between training and serving."""

from __future__ import annotations

from collections import Counter

from .cards import (
    RANK_POWER,
    SUITS,
    WILDCARD_CARD,
    card_power,
    card_rank,
    card_suit,
)
from .decomposer import HandPlan
from .rules import (
    BOMB,
    FOUR_JOKERS,
    PAIR,
    SINGLE,
    STEEL_PLATE,
    STRAIGHT,
    STRAIGHT_FLUSH,
    TRIPLE_PAIR,
    TRIPLET,
    TRIPLET_WITH_PAIR,
    EvaluatedPlay,
)
from .tracker import GameState, TrickContext

RANKS_15 = ("3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2", "BJ", "RJ")
RANK_INDEX_15 = {r: i for i, r in enumerate(RANKS_15)}

CARD_TYPES_10 = (
    SINGLE,
    PAIR,
    TRIPLET,
    TRIPLET_WITH_PAIR,
    STRAIGHT,
    TRIPLE_PAIR,
    STEEL_PLATE,
    BOMB,
    STRAIGHT_FLUSH,
    FOUR_JOKERS,
)
CARD_TYPE_INDEX_10 = {t: i for i, t in enumerate(CARD_TYPES_10)}

ROLES_4 = ("ATTACKER", "SUPPORTER", "STOPPER", "DEFEND_URGENT")
ROLE_INDEX_4 = {r: i for i, r in enumerate(ROLES_4)}

STATE_DIM = 112
ACTION_DIM = 86

# Curated high-signal (state_idx, action_idx) interaction pairs for low-dim LinearResidualScorer
CROSS_PAIRS: list[tuple[int, int]] = [
    (53, 17),  # min_enemy_le5 * is_bomb
    (54, 17),  # min_enemy_le10 * is_bomb
    (54, 0),   # min_enemy_le10 * is_pass
    (55, 4),   # is_leading * TRIPLET (replaces inverted min_enemy_le5 * is_pass)
    (54, 76),  # min_enemy_le10 * heur_score (replaces inverted my_rem * is_bomb)
    (55, 2),   # is_leading * SINGLE
    (55, 3),   # is_leading * PAIR
    (55, 5),   # is_leading * TRIPLET_WITH_PAIR
    (55, 6),   # is_leading * STRAIGHT
    (55, 7),   # is_leading * TRIPLE_PAIR
    (55, 8),   # is_leading * STEEL_PLATE
    (56, 0),   # partner_is_winning * is_pass
    (58, 0),   # pass_gives_lead_to_enemy * is_pass
    (59, 0),   # partner_still_to_act * is_pass
    (90, 0),   # role_STOPPER * is_pass
    (91, 0),   # role_DEFEND_URGENT * is_pass
    (89, 0),   # role_SUPPORTER * is_pass
    (21, 16),  # my_rem/27 * h2_as_wc
    (43, 16),  # min_enemy_rem/27 * h2_as_wc
    (21, 0),   # my_rem/27 * is_pass
    (64, 18),  # target_is_bomb * is_bob
    (47, 0),   # partner_finished * is_pass
    (92, 0),   # we_are_fastest * is_pass
    (76, 76),  # eff_turns/15 * heur_score/10
]


def compute_cross_features(state_vec: list[float], action_vec: list[float]) -> list[float]:
    """Compute curated state x action interaction terms."""
    return [state_vec[si] * action_vec[ai] for si, ai in CROSS_PAIRS]


def remaining_after(hand: list[str], play: EvaluatedPlay) -> list[str]:
    """Return hand cards remaining after removing `play.cards`."""
    rem_counts = Counter(hand)
    for c in play.cards:
        rem_counts[c] -= 1
    out: list[str] = []
    for c, cnt in rem_counts.items():
        if cnt > 0:
            out.extend([c] * cnt)
    return out


def move_preserves_group(play: EvaluatedPlay, plan: HandPlan) -> bool:
    """True if play matches an existing group in the optimal hand decomposition."""
    play_cnt = Counter(play.cards)
    for g in plan.groups:
        if g.card_type == play.card_type and g.comp_key == play.comp_key and Counter(g.cards) == play_cnt:
            return True
    return False


def effective_ranks(play: EvaluatedPlay) -> list[str]:
    """Return effective card ranks after resolving H2 wildcard declarations."""
    if not play.wildcard:
        return [card_rank(c) for c in play.cards]
    targets = play.wildcard[0][1].split(",")
    t_idx = 0
    out: list[str] = []
    for c in play.cards:
        if c == WILDCARD_CARD and t_idx < len(targets):
            out.append(card_rank(targets[t_idx]))
            t_idx += 1
        else:
            out.append(card_rank(c))
    return out


def wing_pair_power(play: EvaluatedPlay) -> int:
    """For TRIPLET_WITH_PAIR, return RANK_POWER of the attached 2-card wing pair."""
    if play.card_type != TRIPLET_WITH_PAIR:
        return 0
    counts = Counter(effective_ranks(play))
    for r, cnt in counts.items():
        if cnt == 2:
            return RANK_POWER[r]
    return 0


def natural_twos_in_low_seq(play: EvaluatedPlay) -> int:
    """Count natural '2' cards buried in a Tier-1 sequence combo (A2345, 23456, 223344, etc.)."""
    if play.tier != 1 or play.card_type not in (STRAIGHT, TRIPLE_PAIR, STEEL_PLATE):
        return 0
    wc_targets = play.wildcard[0][1].split(",") if play.wildcard else []
    wc_count = len(wc_targets)
    return (
        sum(1 for c in play.cards if card_rank(c) == "2")
        - wc_count
        + sum(1 for t in wc_targets if t == WILDCARD_CARD)
    )


def structural_break_penalty(play: EvaluatedPlay, plan_before: HandPlan) -> float:
    """Penalize non-plan plays that break bombs, straight flushes, triplets, or top-joker pairs."""
    used = Counter(play.cards)
    penalty = 0.0
    if play.tier >= 2:
        # Penalize splitting a larger bomb in plan_before into a smaller sub-bomb (e.g. 6-bomb -> 4-bomb)
        if play.card_type == BOMB:
            for g in plan_before.groups:
                if g.tier >= 2 and g.card_type == BOMB:
                    g_cnt = Counter(g.cards)
                    if any(used[c] > 0 and g_cnt[c] > 0 for c in used) and used != g_cnt:
                        if len(play.cards) < len(g.cards):
                            penalty = max(penalty, 5.5)
        return penalty

    for g in plan_before.groups:
        g_cnt = Counter(g.cards)
        if not any(used[c] > 0 and g_cnt[c] > 0 for c in used):
            continue
        if g.card_type == STRAIGHT_FLUSH:
            penalty = max(penalty, 5.0)
        elif g.tier >= 2:
            penalty = max(penalty, 4.5)
        elif g.card_type in (TRIPLET, TRIPLET_WITH_PAIR):
            if g.card_type == TRIPLET:
                trip_rank = card_rank(next(iter(g_cnt)))
            else:
                r_counts = Counter(card_rank(c) for c in g.cards)
                trip_rank = max(r_counts, key=lambda r: r_counts[r])
            if any(card_rank(c) == trip_rank for c in play.cards):
                p_val = 3.5 if RANK_POWER[trip_rank] >= 14 else 2.6
                penalty = max(penalty, p_val)
        elif g.card_type in (TRIPLE_PAIR, STEEL_PLATE):
            if used != g_cnt:
                penalty = max(penalty, 2.5)
        elif g.card_type == PAIR and g.comp_key[0] >= 16:
            if len(play.cards) == 1:
                penalty = max(penalty, 2.4)
        elif g.card_type == PAIR and g.comp_key[0] == 15 and plan_before.num_turns <= 3:
            if len(play.cards) == 1:
                penalty = max(penalty, 2.2)
    return penalty


def fast_hand_summary(cards: list[str]) -> dict:
    """Ultra-fast (<0.05ms) structural summary of a card list for feature computation."""
    if not cards:
        return {
            "len": 0,
            "n_bombs": 0,
            "n_triplets": 0,
            "n_pairs": 0,
            "n_singles": 0,
            "n_controls": 0,
            "est_turns": 0.0,
            "max_single": 0,
            "min_single": 0,
            "has_4j": 0.0,
            "has_sf": 0.0,
            "rank_counts": {},
        }

    rank_counts: dict[str, int] = {}
    suit_ranks: dict[str, set[int]] = {"S": set(), "H": set(), "D": set(), "C": set()}
    h2_cnt = 0
    max_s = 0
    min_s = 99
    for c in cards:
        r = card_rank(c)
        rank_counts[r] = rank_counts.get(r, 0) + 1
        p = RANK_POWER[r]
        if p > max_s:
            max_s = p
        if p < min_s:
            min_s = p
        if c == WILDCARD_CARD:
            h2_cnt += 1
        s = card_suit(c)
        if s is not None:
            if r == "A":
                suit_ranks[s].add(1)
                suit_ranks[s].add(14)
            else:
                suit_ranks[s].add(RANK_POWER[r] if r != "2" else 2)

    bj = rank_counts.get("BJ", 0)
    rj = rank_counts.get("RJ", 0)
    has_4j = 1.0 if (bj == 2 and rj == 2) else 0.0

    n_bombs = 1 if has_4j else 0
    n_triplets = 0
    n_pairs = 0
    n_singles = 0
    n_controls = n_bombs

    for r, cnt in rank_counts.items():
        if r in ("BJ", "RJ"):
            if has_4j:
                continue
            n_controls += cnt
            if cnt == 2:
                n_pairs += 1
            elif cnt == 1:
                n_singles += 1
            continue
        if cnt >= 4:
            n_bombs += 1
            n_controls += 1
        elif cnt == 3:
            n_triplets += 1
        elif cnt == 2:
            n_pairs += 1
            if r == "2":
                n_controls += 1
        elif cnt == 1:
            n_singles += 1
            if r == "2":
                n_controls += 1

    # Quick check if any 5-card SF exists (with H2)
    has_sf = 0.0
    if len(cards) >= 5:
        for s, rset in suit_ranks.items():
            for low in range(1, 11):
                missing = 0
                for k in range(low, low + 5):
                    if k not in rset:
                        missing += 1
                        if missing > h2_cnt:
                            break
                if missing <= h2_cnt:
                    has_sf = 1.0
                    break
            if has_sf:
                break

    # Estimate turns by pairing triplets with pairs (up to available pairs)
    paired_triplets = min(n_triplets, n_pairs)
    rem_pairs = n_pairs - paired_triplets
    est_turns = float(n_bombs + n_triplets + rem_pairs + n_singles)

    return {
        "len": len(cards),
        "n_bombs": n_bombs,
        "n_triplets": n_triplets,
        "n_pairs": n_pairs,
        "n_singles": n_singles,
        "n_controls": n_controls,
        "est_turns": max(1.0, est_turns),
        "max_single": max_s,
        "min_single": 0 if min_s == 99 else min_s,
        "has_4j": has_4j,
        "has_sf": has_sf,
        "rank_counts": rank_counts,
    }


def determine_role_fast(plan: HandPlan, state: GameState) -> str:
    """Classify current tactical role consistently across strategy and features."""
    if any(s in state.finished_seats for s in (state.next_seat, state.prev_seat)):
        return "STOPPER"
    min_enemy_rem = min(
        [state.rem_count[s] for s in (state.next_seat, state.prev_seat) if s not in state.finished_seats],
        default=99,
    )
    if min_enemy_rem <= 5:
        return "DEFEND_URGENT"
    partner_rem = state.rem_count[state.partner_seat]
    if (
        state.partner_seat not in state.finished_seats
        and partner_rem <= 5
        and plan.effective_turns > partner_rem * 0.9 + 1.5
    ):
        return "SUPPORTER"
    return "ATTACKER"


def extract_state_features(
    hand: list[str],
    plan_before: HandPlan,
    state: GameState,
    ctx: TrickContext,
    legal_moves: list[EvaluatedPlay],
    seq: int = 0,
) -> tuple[list[float], dict]:
    """Extract fixed-length STATE_DIM vector and reusable state_cache for candidate actions."""
    vec: list[float] = []
    hand_sum = fast_hand_summary(hand)
    r_cnt = hand_sum["rank_counts"]

    # 1. Hand rank histogram (15) + H2 / non-H2 2 / suits / len (7) = 22
    for r in RANKS_15:
        denom = 2.0 if r in ("BJ", "RJ") else 4.0
        vec.append(min(2.0, r_cnt.get(r, 0) / denom))

    h2_cnt = sum(1 for c in hand if c == WILDCARD_CARD)
    non_h2_2 = max(0, r_cnt.get("2", 0) - h2_cnt)
    suit_cnt = {s: 0 for s in SUITS}
    for c in hand:
        s = card_suit(c)
        if s is not None:
            suit_cnt[s] += 1

    vec.append(h2_cnt / 2.0)
    vec.append(non_h2_2 / 6.0)
    for s in SUITS:
        vec.append(suit_cnt[s] / 13.0)
    vec.append(len(hand) / 27.0)

    # 2. Unknown pool rank counts (15) + unknown H2 + total unseen (2) = 17
    unseen_r = state.unseen_rank_counts()
    for r in RANKS_15:
        denom = 2.0 if r in ("BJ", "RJ") else 8.0
        vec.append(unseen_r.get(r, 0) / denom)
    unk_h2 = state.unknown_pool.get(WILDCARD_CARD, 0)
    tot_unseen = sum(cnt for cnt in state.unknown_pool.values() if cnt > 0)
    vec.append(unk_h2 / 2.0)
    vec.append(tot_unseen / 81.0)

    # 3. Seat counts & endgame status (16)
    my_rem = len(hand)
    next_rem = state.rem_count[state.next_seat]
    partner_rem = state.rem_count[state.partner_seat]
    prev_rem = state.rem_count[state.prev_seat]
    active_enemies = [
        state.rem_count[s] for s in (state.next_seat, state.prev_seat) if s not in state.finished_seats
    ]
    min_enemy_rem = min(active_enemies) if active_enemies else 0
    max_enemy_rem = max(active_enemies) if active_enemies else 0

    partner_finished = 1.0 if state.partner_seat in state.finished_seats else 0.0
    next_finished = 1.0 if state.next_seat in state.finished_seats else 0.0
    prev_finished = 1.0 if state.prev_seat in state.finished_seats else 0.0

    vec.extend([
        my_rem / 27.0,
        next_rem / 27.0,
        partner_rem / 27.0,
        prev_rem / 27.0,
        min_enemy_rem / 27.0,
        max_enemy_rem / 27.0,
        (partner_rem - my_rem) / 27.0,
        (min_enemy_rem - my_rem) / 27.0,
        partner_finished,
        next_finished,
        prev_finished,
        1.0 if (not next_finished and next_rem == 1) else 0.0,
        1.0 if (not next_finished and next_rem == 2) else 0.0,
        1.0 if (not partner_finished and partner_rem <= 2) else 0.0,
        1.0 if (active_enemies and min_enemy_rem <= 5) else 0.0,
        1.0 if (active_enemies and min_enemy_rem <= 10) else 0.0,
    ])

    # 4. Current trick context (20)
    target = ctx.target_play
    winning_rem = state.rem_count.get(ctx.winning_seat, 0) if ctx.winning_seat else 0
    vec.extend([
        1.0 if ctx.is_leading else 0.0,
        1.0 if ctx.partner_is_winning else 0.0,
        1.0 if ctx.partner_has_passed else 0.0,
        1.0 if ctx.pass_gives_lead_to_enemy else 0.0,
        1.0 if ctx.partner_still_to_act else 0.0,
        (target.tier / 6.0) if target else 0.0,
        (target.comp_key[0] / 17.0) if (target and target.comp_key) else (1.0 if (target and target.card_type == FOUR_JOKERS) else 0.0),
        (len(target.cards) / 6.0) if target else 0.0,
        winning_rem / 27.0,
        1.0 if (target and target.tier >= 2) else 0.0,
    ])
    t_idx = CARD_TYPE_INDEX_10.get(target.card_type, -1) if target else -1
    for i in range(10):
        vec.append(1.0 if i == t_idx else 0.0)

    # 5. Plan & hand structure (18)
    role = determine_role_fast(plan_before, state)
    r_idx = ROLE_INDEX_4.get(role, 0)
    fastest_other = min(
        [partner_rem if not partner_finished else 99, min_enemy_rem if active_enemies else 99]
    )
    vec.extend([
        plan_before.num_turns / 15.0,
        plan_before.effective_turns / 15.0,
        plan_before.bomb_count / 4.0,
        plan_before.control_count / 8.0,
        max(-1.0, min(1.0, plan_before.score / 20.0)),
        hand_sum["n_singles"] / 10.0,
        hand_sum["n_pairs"] / 8.0,
        hand_sum["n_triplets"] / 4.0,
        hand_sum["n_bombs"] / 4.0,
        hand_sum["has_sf"],
        hand_sum["has_4j"],
        hand_sum["max_single"] / 17.0,
        hand_sum["min_single"] / 17.0,
    ])
    for i in range(4):
        vec.append(1.0 if i == r_idx else 0.0)
    vec.append(1.0 if my_rem <= fastest_other else 0.0)

    # 6. Card counting, pass signals & move availability (19)
    for s in (state.seat, state.next_seat, state.partner_seat, state.prev_seat):
        vec.append(len(state.played_by_seat.get(s, ())) / 27.0)
    for s in (state.next_seat, state.partner_seat, state.prev_seat):
        pk = state.passed_max_key.get((s, SINGLE))
        vec.append((pk[0] / 17.0) if pk else 0.0)
    for s in (state.next_seat, state.partner_seat, state.prev_seat):
        pk = state.passed_max_key.get((s, PAIR))
        vec.append((pk[0] / 17.0) if pk else 0.0)
    p_end_s = state.passed_min_endgame.get((state.partner_seat, SINGLE))
    p_end_p = state.passed_min_endgame.get((state.partner_seat, PAIR))
    vec.append((p_end_s[0] / 17.0) if p_end_s else 0.0)
    vec.append((p_end_p[0] / 17.0) if p_end_p else 0.0)

    # Avoid slow SF unseen scan unless needed — compute rough bomb tier fast
    max_enemy_cards = max(
        next_rem if not next_finished else 0,
        prev_rem if not prev_finished else 0,
    )
    max_en_bomb_tier = 1
    if max_enemy_cards >= 4:
        if state.unknown_pool.get("BJ", 0) == 2 and state.unknown_pool.get("RJ", 0) == 2:
            max_en_bomb_tier = 6
        else:
            for r, cnt in unseen_r.items():
                if r in ("BJ", "RJ"):
                    continue
                sz = min(max_enemy_cards, cnt + (unk_h2 if r != "2" else 0))
                if sz >= 6:
                    max_en_bomb_tier = max(max_en_bomb_tier, 5)
                elif sz == 5:
                    max_en_bomb_tier = max(max_en_bomb_tier, 3)
                elif sz == 4:
                    max_en_bomb_tier = max(max_en_bomb_tier, 2)
    vec.append(max_en_bomb_tier / 6.0)

    has_t1 = any(m.tier == 1 for m in legal_moves)
    has_bomb = any(m.tier >= 2 for m in legal_moves)

    # Precompute non-bomb max single power, SF cards, & plan group keys
    bomb_cards: Counter[str] = Counter()
    sf_cards: Counter[str] = Counter()
    plan_sigs: set[tuple[str, tuple[int, ...], tuple[tuple[str, int], ...]]] = set()
    for g in plan_before.groups:
        plan_sigs.add((g.card_type, g.comp_key, tuple(sorted(Counter(g.cards).items()))))
        if g.tier >= 2:
            bomb_cards.update(g.cards)
        if g.card_type == STRAIGHT_FLUSH:
            sf_cards.update(g.cards)
    non_bomb_cards = [c for c in hand if bomb_cards[c] == 0]
    pool_cards = non_bomb_cards if non_bomb_cards else hand
    max_non_bomb_single_p = max((card_power(c) for c in pool_cards), default=0)

    has_clean_t1_follow = (not ctx.is_leading) and any(
        m.tier == 1 and (move_preserves_group(m, plan_before) or structural_break_penalty(m, plan_before) == 0.0)
        for m in legal_moves
    )

    has_hi_s = any(
        state.is_highest_remaining(SINGLE, (card_power(c),))
        for c in hand
    )
    has_hi_p = any(
        cnt >= 2 and state.is_highest_remaining(PAIR, (RANK_POWER[r],))
        for r, cnt in r_cnt.items()
    )

    vec.extend([
        min(1.0, len(legal_moves) / 50.0),
        1.0 if has_t1 else 0.0,
        1.0 if has_bomb else 0.0,
        1.0 if has_hi_s else 0.0,
        1.0 if has_hi_p else 0.0,
        min(1.0, seq / 120.0),
    ])

    assert len(vec) == STATE_DIM, f"Expected STATE_DIM={STATE_DIM}, got {len(vec)}"

    state_cache = {
        "hand_sum": hand_sum,
        "my_rem": my_rem,
        "next_rem": next_rem,
        "partner_rem": partner_rem,
        "prev_rem": prev_rem,
        "min_enemy_rem": min_enemy_rem,
        "partner_finished": partner_finished > 0.5,
        "next_finished": next_finished > 0.5,
        "plan_sigs": plan_sigs,
        "bomb_cards": bomb_cards,
        "sf_cards": sf_cards,
        "max_non_bomb_single_p": max_non_bomb_single_p,
        "partner_cap_p": p_end_s[0] if p_end_s else 15,
        "role": role,
        "max_en_bomb_tier": max_en_bomb_tier,
        "has_clean_t1_follow": has_clean_t1_follow,
    }
    return vec, state_cache


def extract_action_features(
    play: EvaluatedPlay | None,
    hand: list[str],
    plan_before: HandPlan,
    state: GameState,
    ctx: TrickContext,
    state_cache: dict,
    plan_after: HandPlan | None = None,
    heur_score: float = 0.0,
    best_heur_score: float = 0.0,
    heur_rank: int = 0,
) -> list[float]:
    """Extract fixed-length ACTION_DIM vector for a candidate play (or PASS if play is None)."""
    hand_sum = state_cache["hand_sum"]
    my_rem = state_cache["my_rem"]
    next_rem = state_cache["next_rem"]
    partner_rem = state_cache["partner_rem"]
    min_enemy_rem = state_cache["min_enemy_rem"]
    target = ctx.target_play

    def _append_lookahead_feats(
        target_vec: list[float], pa: HandPlan, h_sc: float
    ) -> None:
        h_clipped = max(-10.0, min(10.0, h_sc))
        b_clipped = max(-10.0, min(10.0, best_heur_score))
        target_vec.extend([
            pa.num_turns / 15.0,
            max(-1.0, min(1.0, (pa.num_turns - plan_before.num_turns) / 4.0)),
            pa.effective_turns / 15.0,
            max(-1.0, min(1.0, (pa.effective_turns - plan_before.effective_turns) / 4.0)),
            max(-1.0, min(1.0, (pa.score - plan_before.score) / 10.0)),
            pa.bomb_count / 4.0,
            max(-1.0, min(1.0, (pa.bomb_count - plan_before.bomb_count) / 2.0)),
            pa.control_count / 8.0,
            1.0 if pa.num_turns == 1 else 0.0,
            1.0 if pa.num_turns <= 2 else 0.0,
            max(-1.0, min(1.0, h_clipped / 10.0)),
            max(-1.0, min(1.0, (h_clipped - b_clipped) / 8.0)),
            1.0 if heur_rank == 0 else 0.0,
            1.0 if heur_rank <= 2 else 0.0,
        ])

    if play is None:
        vec = [0.0] * 66
        vec[0] = 1.0  # is_pass
        # rem_len & rem_sum stay equal to before -> normalized rem_len
        vec[34] = my_rem / 27.0
        vec[35] = hand_sum["est_turns"] / 15.0
        vec[41] = 1.0 if hand_sum["est_turns"] <= 1.0 else 0.0
        vec[42] = 1.0 if hand_sum["est_turns"] <= 2.0 else 0.0
        vec[43] = hand_sum["max_single"] / 17.0
        # pass tactical signals
        vec[62] = 1.0 if (ctx.pass_gives_lead_to_enemy and not state_cache["next_finished"] and min_enemy_rem <= 7) else 0.0
        vec[63] = 1.0 if ctx.partner_is_winning else 0.0
        _append_lookahead_feats(vec, plan_after if plan_after is not None else plan_before, heur_score)
        zombie_pass = (
            1.0
            if (
                not ctx.partner_is_winning
                and target is not None
                and target.tier == 1
                and state_cache["has_clean_t1_follow"]
                and (
                    state_cache["role"] == "STOPPER"
                    or min_enemy_rem <= 10
                    or (my_rem >= 14 and min_enemy_rem <= 15 and len(target.cards) >= 3)
                )
            )
            else 0.0
        )
        vec.extend([0.0, 0.0, zombie_pass, 0.0, 0.0, 0.0])
        assert len(vec) == ACTION_DIM, f"Expected ACTION_DIM={ACTION_DIM}, got {len(vec)}"
        return vec

    vec: list[float] = []
    is_finishing = 1.0 if len(play.cards) == my_rem else 0.0
    t_idx = CARD_TYPE_INDEX_10.get(play.card_type, -1)
    p_val = play.comp_key[0] if play.comp_key else (18 if play.card_type == FOUR_JOKERS else 0)
    uses_h2 = sum(1 for c in play.cards if c == WILDCARD_CARD)
    h2_as_wc = 1.0 if play.wildcard else 0.0
    is_bomb = 1.0 if play.tier >= 2 else 0.0
    is_bob = 1.0 if (play.tier >= 2 and target is not None and target.tier >= 2) else 0.0

    # 1. Basic move properties (19)
    vec.append(0.0)  # is_pass
    vec.append(is_finishing)
    for i in range(10):
        vec.append(1.0 if i == t_idx else 0.0)
    vec.extend([
        play.tier / 6.0,
        p_val / 18.0,
        len(play.cards) / 6.0,
        uses_h2 / 2.0,
        h2_as_wc,
        is_bomb,
        is_bob,
    ])

    # 2. Played cards rank histogram (15)
    p_rcnt: dict[str, int] = {}
    for c in play.cards:
        r = card_rank(c)
        p_rcnt[r] = p_rcnt.get(r, 0) + 1
    for r in RANKS_15:
        vec.append(p_rcnt.get(r, 0) / 4.0)

    # 3. Post-move fast summary & deltas (10)
    rem_hand = remaining_after(hand, play)
    rem_sum = fast_hand_summary(rem_hand)
    vec.extend([
        rem_sum["len"] / 27.0,
        rem_sum["est_turns"] / 15.0,
        max(-1.0, min(1.0, (rem_sum["est_turns"] - hand_sum["est_turns"]) / 5.0)),
        max(-1.0, min(1.0, (rem_sum["n_bombs"] - hand_sum["n_bombs"]) / 2.0)),
        max(-1.0, min(1.0, (rem_sum["n_controls"] - hand_sum["n_controls"]) / 3.0)),
        max(-1.0, min(1.0, (rem_sum["n_singles"] - hand_sum["n_singles"]) / 4.0)),
        max(-1.0, min(1.0, (rem_sum["n_pairs"] - hand_sum["n_pairs"]) / 3.0)),
        1.0 if rem_sum["est_turns"] <= 1.0 else 0.0,
        1.0 if rem_sum["est_turns"] <= 2.0 else 0.0,
        rem_sum["max_single"] / 17.0,
    ])

    # 4. Tactical & strategic cross features (22)
    sig = (play.card_type, play.comp_key, tuple(sorted(Counter(play.cards).items())))
    preserves_group = 1.0 if sig in state_cache["plan_sigs"] else 0.0
    brk = 0.0 if preserves_group else structural_break_penalty(play, plan_before)
    bomb_cards: Counter[str] = state_cache["bomb_cards"]
    breaks_bomb = 1.0 if (play.tier == 1 and any(bomb_cards[c] > 0 for c in play.cards)) else 0.0
    wing_p = wing_pair_power(play)
    nat2 = natural_twos_in_low_seq(play)

    overshoot = 0.0
    if target is not None and play.tier == target.tier and play.comp_key and target.comp_key:
        overshoot = max(0.0, min(1.0, (play.comp_key[0] - target.comp_key[0]) / 14.0))

    is_highest_rem = (
        1.0
        if (play.tier == 1 and play.card_type in (SINGLE, PAIR) and state.is_highest_remaining(play.card_type, play.comp_key))
        else 0.0
    )

    overtakes_p = 1.0 if ctx.partner_is_winning else 0.0
    overtakes_fin_p = 1.0 if (ctx.partner_is_winning and state_cache["partner_finished"]) else 0.0
    overtakes_p_1turn = 1.0 if (ctx.partner_is_winning and play.tier == 1 and rem_sum["est_turns"] <= 1.0 and breaks_bomb == 0.0) else 0.0
    overtakes_slow_p = 1.0 if (ctx.partner_is_winning and not state_cache["partner_finished"] and partner_rem >= 10 and my_rem <= 8) else 0.0

    next_is_1c = (not state_cache["next_finished"]) and (next_rem == 1)
    next_is_2c = (not state_cache["next_finished"]) and (next_rem == 2)
    max_nb_s = state_cache["max_non_bomb_single_p"]
    blocks_1c_max = 1.0 if (next_is_1c and play.card_type == SINGLE and play.tier == 1 and p_val >= max_nb_s) else 0.0
    feeds_1c_small = 1.0 if (next_is_1c and play.card_type == SINGLE and play.tier == 1 and p_val < max_nb_s and is_highest_rem == 0.0) else 0.0
    blocks_2c = 1.0 if (next_is_2c and play.card_type == PAIR and play.tier == 1 and (p_val >= 14 or is_highest_rem == 1.0)) else 0.0

    feeds_p_ok = 0.0
    feeds_p_big = 0.0
    if ctx.is_leading and not state_cache["partner_finished"] and partner_rem <= 3:
        cap_p = state_cache["partner_cap_p"]
        if partner_rem == 1 and play.card_type == SINGLE and play.tier == 1:
            if p_val < min(15, cap_p):
                feeds_p_ok = 1.0
            elif p_val >= 15 and rem_sum["est_turns"] >= 2.0:
                feeds_p_big = 1.0
        elif partner_rem == 2 and play.card_type == PAIR and play.tier == 1 and p_val < 15:
            feeds_p_ok = 1.0

    bomb_urgent = 1.0 if (play.tier >= 2 and not ctx.partner_is_winning and min_enemy_rem <= 8) else 0.0
    bomb_waste = 1.0 if (play.tier >= 2 and min_enemy_rem >= 12 and rem_sum["len"] >= 4) else 0.0
    sole_h2_single = (
        play.card_type == SINGLE
        and len(play.cards) == 1
        and play.cards[0] == WILDCARD_CARD
        and not is_finishing
        and my_rem > 2
        and not (next_is_1c and p_val >= max_nb_s)
    )
    early_big_s = (
        1.0
        if ((play.card_type == SINGLE and play.tier == 1 and p_val >= 15 and my_rem >= 18) or sole_h2_single)
        else 0.0
    )
    takes_lead_multi = 1.0 if (not ctx.is_leading and play.tier == 1 and len(play.cards) >= 5) else 0.0

    vec.extend([
        preserves_group,
        brk / 5.0,
        breaks_bomb,
        wing_p / 17.0,
        nat2 / 2.0,
        overshoot,
        is_highest_rem,
        overtakes_p,
        overtakes_fin_p,
        overtakes_p_1turn,
        overtakes_slow_p,
        blocks_1c_max,
        feeds_1c_small,
        blocks_2c,
        feeds_p_ok,
        feeds_p_big,
        bomb_urgent,
        bomb_waste,
        0.0,  # pass_gives_lead_urgent (only for PASS)
        0.0,  # pass_keeps_partner_winning (only for PASS)
        early_big_s,
        takes_lead_multi,
    ])

    pa_eff = plan_after if plan_after is not None else (
        HandPlan(groups=(), num_turns=0, effective_turns=0.0, bomb_count=0, control_count=0, score=20.0)
        if not rem_hand
        else plan_before
    )
    _append_lookahead_feats(vec, pa_eff, heur_score)

    # 5. Route A high-signal tactical guard features (6 -> indices 80..85)
    splits_larger_bomb = 0.0
    if play.card_type == BOMB and not is_finishing:
        non_wc_ranks = [card_rank(c) for c in play.cards if c != WILDCARD_CARD]
        if non_wc_ranks:
            b_rank = non_wc_ranks[0]
            in_hand_nat = hand_sum["rank_counts"].get(b_rank, 0)
            played_nat = sum(1 for c in play.cards if card_rank(c) == b_rank and c != WILDCARD_CARD)
            if in_hand_nat > played_nat:
                splits_larger_bomb = 1.0
        if splits_larger_bomb == 0.0 and brk >= 5.0:
            splits_larger_bomb = 1.0

    endgame_bomb_lockout = (
        1.0
        if (
            play.tier >= 2
            and not ctx.partner_is_winning
            and pa_eff.num_turns == 1
            and (min_enemy_rem <= 6 or play.tier >= state_cache["max_en_bomb_tier"])
        )
        else 0.0
    )
    lead_sheds_orphan_single = (
        1.0
        if (
            ctx.is_leading
            and play.card_type == SINGLE
            and p_val <= 11
            and preserves_group == 1.0
            and hand_sum["n_singles"] >= 3
            and my_rem >= 16
            and not any(g.tier == 1 and len(g.cards) >= 5 for g in plan_before.groups)
        )
        else 0.0
    )
    active_stopper_follow = (
        1.0
        if (
            not ctx.is_leading
            and not ctx.partner_is_winning
            and state_cache["role"] == "STOPPER"
            and brk == 0.0
        )
        else 0.0
    )
    breaks_sf_for_tier1 = (
        1.0
        if (play.tier == 1 and any(state_cache["sf_cards"][c] > 0 for c in play.cards))
        else 0.0
    )

    vec.extend([
        splits_larger_bomb,
        endgame_bomb_lockout,
        0.0,  # zombie_pass_risk (only for PASS)
        lead_sheds_orphan_single,
        active_stopper_follow,
        breaks_sf_for_tier1,
    ])

    assert len(vec) == ACTION_DIM, f"Expected ACTION_DIM={ACTION_DIM}, got {len(vec)}"
    return vec


def prune_candidates_for_nn(
    legal_moves: list[EvaluatedPlay],
    plan_before: HandPlan,
    max_cands: int = 28,
) -> list[EvaluatedPlay]:
    """Deterministically prune a large legal move list while preserving key tactical plays."""
    if len(legal_moves) <= max_cands:
        return list(legal_moves)

    selected: list[EvaluatedPlay] = []
    seen_ids: set[int] = set()

    def add_move(m: EvaluatedPlay) -> None:
        mid = id(m)
        if mid not in seen_ids:
            seen_ids.add(mid)
            selected.append(m)

    # 1. Preserve optimal hand-decomposition groups
    for m in legal_moves:
        if move_preserves_group(m, plan_before):
            add_move(m)

    # 2. Preserve all bombs (prefer full plan-group / larger bombs ahead of split sub-bombs)
    bombs = sorted(
        [m for m in legal_moves if m.tier >= 2],
        key=lambda m: (not move_preserves_group(m, plan_before), -len(m.cards), m.tier, m.comp_key),
    )
    for b in bombs[:12]:
        add_move(b)

    # 3. Preserve highest & lowest natural single/pair (critical for 1-card/2-card blocks & feeds)
    singles = sorted([m for m in legal_moves if m.card_type == SINGLE], key=lambda m: m.comp_key)
    if singles:
        add_move(singles[0])
        add_move(singles[-1])
    pairs = sorted([m for m in legal_moves if m.card_type == PAIR], key=lambda m: m.comp_key)
    if pairs:
        add_move(pairs[0])
        add_move(pairs[-1])

    # 4. Fill remaining slots with natural/multi-card/low-cost moves
    rest = [m for m in legal_moves if id(m) not in seen_ids]
    rest.sort(
        key=lambda m: (
            WILDCARD_CARD in m.cards,
            m.tier > 1,
            -len(m.cards),
            m.comp_key[0] if m.comp_key else 99,
        )
    )
    for m in rest:
        if len(selected) >= max_cands:
            break
        add_move(m)

    return selected[:max_cands]

