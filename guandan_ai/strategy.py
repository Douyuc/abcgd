"""Multi-stage decision engine: heuristic strategy, bomb discipline, and PIMC endgame search."""

from __future__ import annotations

import math
import random
import time
from collections import Counter

from .cards import (
    NEXT_SEAT_MAP,
    PARTNER_MAP,
    RANK_POWER,
    SEATS,
    WILDCARD_CARD,
    card_power,
    card_rank,
    sort_cards_asc,
    sort_hand,
)
from .decomposer import HandPlan, decompose_hand
from .features import (
    extract_action_features,
    extract_state_features,
    prune_candidates_for_nn,
    structural_break_penalty,
)
from .nn_eval import PurePythonQNet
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
    RuleViolation,
    can_beat,
    evaluate_play,
    generate_legal_moves,
)
from .tracker import GameState, TrickContext

PASS_RESPONSE = {"action": "pass"}


def _remaining_after(hand: list[str], play: EvaluatedPlay) -> list[str]:
    """Return hand cards remaining after removing `play.cards`."""
    rem_counts = Counter(hand)
    for c in play.cards:
        rem_counts[c] -= 1
    out: list[str] = []
    for c, cnt in rem_counts.items():
        if cnt > 0:
            out.extend([c] * cnt)
    return out


def _move_preserves_group(play: EvaluatedPlay, plan: HandPlan) -> bool:
    """True if play matches an existing group in the optimal hand decomposition."""
    play_cnt = Counter(play.cards)
    for g in plan.groups:
        if g.card_type == play.card_type and g.comp_key == play.comp_key and Counter(g.cards) == play_cnt:
            return True
    return False


def _effective_ranks(play: EvaluatedPlay) -> list[str]:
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


def _wing_pair_power(play: EvaluatedPlay) -> int:
    """For TRIPLET_WITH_PAIR, return RANK_POWER of the attached 2-card wing pair."""
    if play.card_type != TRIPLET_WITH_PAIR:
        return 0
    counts = Counter(_effective_ranks(play))
    for r, cnt in counts.items():
        if cnt == 2:
            return RANK_POWER[r]
    return 0


def _natural_twos_in_low_seq(play: EvaluatedPlay) -> int:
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


def _structural_break_penalty(play: EvaluatedPlay, plan_before: HandPlan) -> float:
    """Shared structural break penalty including sub-bomb and straight-flush protection."""
    return structural_break_penalty(play, plan_before)


def _score_lead_move(
    play: EvaluatedPlay,
    hand: list[str],
    plan_before: HandPlan,
    state: GameState,
    role: str,
    plan_after: HandPlan | None = None,
) -> float:
    """Heuristic score for leading `play` when we have the lead."""
    rem_hand = _remaining_after(hand, play)
    if not rem_hand:
        return 1e6  # Instant win!

    if plan_after is None:
        plan_after = decompose_hand(rem_hand, max_nodes=45)
    in_plan = _move_preserves_group(play, plan_before)

    score = plan_after.score
    if in_plan:
        score += 1.2
    else:
        brk = _structural_break_penalty(play, plan_before)
        if brk >= 4.5 and plan_after.num_turns >= 3:
            brk += 2.5  # Strongly protect bombs & straight flushes in opening/midgame leads
        if play.tier == 1 and any(
            g.card_type == STRAIGHT_FLUSH and any(c in g.cards for c in play.cards)
            for g in plan_before.groups
        ):
            brk = max(brk, 5.0)
        score -= brk

    # Base preference: shed multi-card / lower-power combos early, keep high singles/pairs/bombs for control
    n_cards = len(play.cards)
    if play.tier >= 2:
        # Don't lead bombs unless finishing right after (1 turn left with control)
        if plan_after.num_turns == 1:
            score += 4.0
        else:
            score -= 8.0 + 1.5 * play.tier
    else:
        p = play.comp_key[0]
        if play.card_type == TRIPLET_WITH_PAIR:
            wing_p = _wing_pair_power(play)
            if wing_p >= 13:
                score -= 0.45 * (wing_p - 12)
                if wing_p >= 15 and len(hand) > 5:
                    score -= 3.5
                elif wing_p >= 15:
                    score -= 1.2
            score += 1.55 + 0.18 * n_cards - 0.06 * max(0, p - 9)
            if p >= 15 and len(hand) >= 10 and plan_before.num_turns >= 3:
                score -= 2.5  # Protect natural 222 triplet from early burn
        elif play.card_type in (STEEL_PLATE, TRIPLE_PAIR, STRAIGHT):
            nat_twos = _natural_twos_in_low_seq(play)
            if nat_twos > 0 and plan_after.num_turns >= 2:
                score -= 1.8 * nat_twos
            score += 1.55 + 0.18 * n_cards - 0.06 * max(0, p - 9)
        elif play.card_type == TRIPLET:
            score += 0.5 - 0.05 * max(0, p - 10)
        elif play.card_type == PAIR:
            if p >= 15:
                score -= 1.2  # Save pair of 2s / jokers for control unless finishing
            else:
                score += 0.35 - 0.04 * max(0, p - 8)
        elif play.card_type == SINGLE:
            if p >= 15:
                score -= 1.5
            else:
                score += 0.15 - 0.04 * max(0, p - 9)

        # If we have only 2 turns left:
        if plan_before.num_turns == 2 and plan_after.num_turns == 1:
            min_en_lead = min(
                [state.rem_count[s] for s in (state.next_seat, state.prev_seat) if s not in state.finished_seats],
                default=99,
            )
            if state.is_highest_remaining(play.card_type, play.comp_key) or (
                min_en_lead <= 7
                and (
                    (play.card_type == PAIR and play.comp_key[0] >= 15)
                    or play.comp_key[0] == 17
                )
            ):
                score += 5.0
            elif (
                plan_after.bomb_count == 1
                and min_en_lead >= 7
                and state.partner_seat not in state.finished_seats
            ):
                # Save bomb as guaranteed closer for jiefeng when enemies aren't about to win
                score += 3.5

    # Hard guard: do not throw H2 wildcard away as a plain single unless finishing or forced 1-card block
    if (
        play.card_type == SINGLE
        and len(play.cards) == 1
        and play.cards[0] == WILDCARD_CARD
        and len(hand) > 2
    ):
        next_s_rem = state.rem_count[state.next_seat]
        if state.next_seat in state.finished_seats or next_s_rem != 1:
            score -= 7.5

    # Tactical adjustments by role & opponent card counts
    next_rem = state.rem_count[state.next_seat]
    partner_rem = state.rem_count[state.partner_seat]

    # Don't feed a 1-card or 2-card enemy opponent!
    if state.next_seat not in state.finished_seats:
        if next_rem == 1 and play.tier == 1:
            if play.card_type != SINGLE:
                score += 4.0
            else:
                bomb_cards = Counter()
                for g in plan_before.groups:
                    if g.tier >= 2:
                        bomb_cards.update(g.cards)
                non_bomb_cards = [c for c in hand if bomb_cards[c] == 0]
                max_single_p = (
                    max(card_power(c) for c in non_bomb_cards)
                    if non_bomb_cards
                    else max(card_power(c) for c in hand)
                )
                has_non_single_t1 = any(g.tier == 1 and g.card_type != SINGLE for g in plan_before.groups)
                if state.is_highest_remaining(SINGLE, play.comp_key) and _structural_break_penalty(play, plan_before) == 0.0:
                    score += 2.5 if not has_non_single_t1 else 0.8
                elif play.comp_key[0] == max_single_p and play.comp_key[0] >= 14:
                    score -= 3.8 if has_non_single_t1 else 1.2
                else:
                    score -= 8.5
        elif next_rem == 2 and play.card_type == PAIR and play.tier == 1:
            if not state.is_highest_remaining(PAIR, play.comp_key):
                score -= 1.5 if play.comp_key[0] >= 14 else 7.0

    # Supporter role: partner is close to winning (<= 4 cards)
    if role == "SUPPORTER" and state.partner_seat not in state.finished_seats:
        partner_cap = state.passed_min_endgame.get((state.partner_seat, SINGLE))
        cap_p = partner_cap[0] if partner_cap else 15
        if partner_rem == 1 and play.card_type == SINGLE and play.tier == 1:
            if play.comp_key[0] < min(15, cap_p):
                score += 4.5 - 0.15 * play.comp_key[0]  # Small playable single to feed partner!
            elif play.comp_key[0] >= 15 and plan_after.num_turns >= 2:
                score -= 2.5  # Never feed 2/Joker to a 1-card partner when partner likely can't beat it
        elif partner_rem == 2 and play.card_type == PAIR and play.tier == 1:
            if play.comp_key[0] < 15:
                score += 4.2 - 0.15 * play.comp_key[0]
        elif partner_rem == 3 and play.card_type in (TRIPLET, PAIR, SINGLE) and play.tier == 1:
            if play.comp_key[0] < 15:
                score += 2.5 - 0.1 * play.comp_key[0]
        elif partner_rem in (4, 5) and play.card_type in (PAIR, SINGLE) and play.tier == 1:
            if play.comp_key[0] <= 12:
                score += 1.2 - 0.05 * play.comp_key[0]

    # Avoid wasting H2 unnecessarily when leading weak combos
    if WILDCARD_CARD in play.cards and play.tier == 1 and plan_after.num_turns >= 3:
        score -= 1.8

    return score


def _score_follow_move(
    play: EvaluatedPlay,
    hand: list[str],
    plan_before: HandPlan,
    ctx: TrickContext,
    state: GameState,
    role: str,
    plan_after: HandPlan | None = None,
) -> float:
    """Heuristic score for following with `play` (compared against PASS baseline = 0.0)."""
    rem_hand = _remaining_after(hand, play)
    if not rem_hand:
        return 1e6  # Instant win!

    target = ctx.target_play
    assert target is not None

    if plan_after is None:
        plan_after = decompose_hand(rem_hand, max_nodes=40)
    in_plan = _move_preserves_group(play, plan_before)
    plan_delta = plan_after.score - plan_before.score  # Usually negative (we spent a play), or positive if cleared junk

    next_rem = state.rem_count[state.next_seat]
    prev_rem = state.rem_count[state.prev_seat]
    partner_rem = state.rem_count[state.partner_seat]
    min_enemy_rem = min(
        [state.rem_count[s] for s in (state.next_seat, state.prev_seat) if s not in state.finished_seats],
        default=99,
    )

    # 1. Partner is currently winning the trick
    if ctx.partner_is_winning:
        # Never bomb partner!
        if play.tier >= 2:
            return -100.0
        # Special case: next opponent has 1 card left and partner led a low single (< A) -> block with highest single!
        if (
            state.next_seat not in state.finished_seats
            and next_rem == 1
            and target.card_type == SINGLE
            and target.comp_key[0] < 14
            and play.card_type == SINGLE
            and play.tier == 1
        ):
            pass  # Fall through to 1-card next-opponent blocking rule below
        else:
            brk = _structural_break_penalty(play, plan_before)
            # Case A: Taking lead leaves us with 1 final turn -> sprint for 1st place!
            if (
                plan_after.num_turns == 1
                and brk == 0.0
                and (target.comp_key[0] <= 14 or len(hand) <= 4)
            ):
                ctrl_bonus = 1.5 if state.is_highest_remaining(play.card_type, play.comp_key) else 0.0
                return 8.5 + ctrl_bonus - 0.1 * play.comp_key[0]
            # Case B: Partner just finished (p_rem == 0) on a mid/low card & enemies are close -> block intercept!
            if (
                state.partner_seat in state.finished_seats
                and target.tier == 1
                and target.comp_key[0] <= 13
                and min_enemy_rem <= 7
                and brk == 0.0
                and (play.comp_key[0] >= 14 or plan_after.num_turns <= 3)
            ):
                ctrl_bonus = 1.2 if state.is_highest_remaining(play.card_type, play.comp_key) else 0.0
                return 3.2 + ctrl_bonus - 0.05 * play.comp_key[0]
            # Case C: Fast hand overtaking a slow partner (>=10 cards) while enemies threaten
            if (
                state.partner_seat not in state.finished_seats
                and partner_rem >= 10
                and len(hand) <= 8
                and plan_after.num_turns <= 2
                and min_enemy_rem <= 8
                and target.comp_key[0] <= 13
                and brk == 0.0
            ):
                return 2.8 - 0.05 * play.comp_key[0]
            # Otherwise pass when partner is winning, unless partner played something tiny & next enemy is dangerous
            if target.comp_key[0] >= 11 or next_rem > 5 or partner_rem <= 4:
                return -20.0
            # Only raise partner if next opponent is very low and our play is cheap & non-destructive
            if in_plan and play.comp_key[0] <= 13 and WILDCARD_CARD not in play.cards:
                return 0.5 + plan_delta * 0.3
            return -15.0

    # 1.5 Iron rule: Next opponent has 1 card (or 2 cards) -> block with highest single / pair!
    if state.next_seat not in state.finished_seats:
        if next_rem == 1 and target.card_type == SINGLE and play.card_type == SINGLE and play.tier == 1:
            bomb_cards = Counter()
            for g in plan_before.groups:
                if g.tier >= 2:
                    bomb_cards.update(g.cards)
            non_bomb_cards = [c for c in hand if bomb_cards[c] == 0]
            pool_cards = non_bomb_cards if non_bomb_cards else hand
            max_beat_p = max(card_power(c) for c in pool_cards)
            if max_beat_p <= target.comp_key[0]:
                max_beat_p = max(card_power(c) for c in hand)
            if play.comp_key[0] == max_beat_p:
                return 6.5 + 0.05 * play.comp_key[0]
            return -12.0
        if next_rem == 2 and target.card_type == PAIR and play.card_type == PAIR and play.tier == 1:
            rank_cnt = Counter(card_rank(c) for c in hand)
            pair_powers = [
                RANK_POWER[r]
                for r, cnt in rank_cnt.items()
                if 2 <= cnt <= 3 and RANK_POWER[r] > target.comp_key[0]
            ]
            max_pair_p = max(pair_powers) if pair_powers else play.comp_key[0]
            if play.comp_key[0] == max_pair_p and play.comp_key[0] >= 14:
                return 4.5 + 0.05 * play.comp_key[0]
            if play.comp_key[0] < max_pair_p and play.comp_key[0] < 14:
                return -9.0

    # 2. Check bomb discipline for ALL Tier >= 2 plays (both over Tier 1 and bomb-over-bomb)
    if play.tier >= 2:
        # Never split a 5/6/7-bomb into a smaller 4-bomb unless emptying hand
        if play.card_type == BOMB:
            non_wc = [card_rank(c) for c in play.cards if c != WILDCARD_CARD]
            if non_wc:
                b_rank = non_wc[0]
                in_hand_nat = sum(1 for c in hand if c != WILDCARD_CARD and card_rank(c) == b_rank)
                played_nat = sum(1 for c in play.cards if c != WILDCARD_CARD and card_rank(c) == b_rank)
                if in_hand_nat > played_nat:
                    return -30.0
        if _structural_break_penalty(play, plan_before) >= 5.0:
            return -30.0

        # Endgame bomb lockout: 1 turn left after bombing against low-card or inferior-bomb enemy -> lock 1st place!
        if (
            plan_after.num_turns == 1
            and (
                min_enemy_rem <= 6
                or play.tier >= state.max_possible_enemy_bomb_tier()
                or len(hand) <= 10
            )
        ):
            return 14.0 - 0.5 * (play.tier - 2)

        urgent_stop = (
            min_enemy_rem <= 8
            or (role == "STOPPER" and min_enemy_rem <= 10)
            or (ctx.winning_seat is not None and state.rem_count[ctx.winning_seat] <= 8)
        )
        self_lock = (
            plan_after.num_turns <= 2
            and (plan_after.control_count >= plan_after.num_turns or plan_after.num_turns == 1)
        ) or plan_after.effective_turns <= 2.4
        partner_rescue = (
            state.partner_seat not in state.finished_seats
            and partner_rem <= 3
            and ctx.pass_gives_lead_to_enemy
        )
        partner_sprint_2nd = (
            state.partner_seat in state.finished_seats
            and ctx.pass_gives_lead_to_enemy
            and _structural_break_penalty(play, plan_before) == 0.0
            and (plan_after.effective_turns <= 5.5 or min_enemy_rem <= 11)
        )
        # Mid-game & surplus-bomb tempo steal
        tempo_steal = (
            ctx.pass_gives_lead_to_enemy
            and _structural_break_penalty(play, plan_before) == 0.0
            and (
                (plan_before.bomb_count >= 2 and plan_after.effective_turns <= 4.5)
                or (plan_before.bomb_count >= 3 and plan_after.effective_turns <= 5.5)
                or (min_enemy_rem <= 11 and plan_after.effective_turns <= 3.6)
            )
        )

        if not (urgent_stop or self_lock or partner_rescue or tempo_steal or partner_sprint_2nd):
            return -40.0  # Strict bomb discipline: do NOT waste bombs on non-threatening plays/bombs!

        win_rem = state.rem_count[ctx.winning_seat] if ctx.winning_seat is not None else 99
        critical_head_block = (
            not ctx.partner_is_winning
            and (
                win_rem <= 5
                or (
                    win_rem <= 6
                    and (target.tier >= 2 or target.comp_key[0] >= 15 or len(target.cards) >= 5)
                )
            )
        )
        bomb_cost = 2.5 + 1.2 * (play.tier - 2)
        if critical_head_block:
            head_boost = 2.0 if win_rem <= 2 else 1.0
            return 9.5 + head_boost + plan_delta * 0.4 - bomb_cost
        if urgent_stop and (ctx.pass_gives_lead_to_enemy or (role == "STOPPER" and min_enemy_rem <= 10)):
            stopper_boost = 1.0 if (role == "STOPPER" and min_enemy_rem <= 6) else 0.0
            return 8.5 + stopper_boost + plan_delta * 0.4 - bomb_cost
        if self_lock:
            return 10.5 + plan_delta * 0.3 - bomb_cost
        if partner_sprint_2nd:
            return 7.5 + plan_delta * 0.4 - bomb_cost
        if tempo_steal:
            return 6.0 + plan_delta * 0.4 - bomb_cost
        if partner_rescue:
            return 5.5 + plan_delta * 0.4 - bomb_cost
        return -5.0

    # 3. Normal Tier-1 beating (or bomb-over-bomb)
    score = 1.6  # Base incentive to take tempo when enemy is winning
    if in_plan:
        score += 1.4
        if play.tier == 1 and target.card_type == PAIR and WILDCARD_CARD not in play.cards:
            score += 0.35
            if plan_after.num_turns == 1 and min_enemy_rem <= 4 and play.comp_key[0] >= 13:
                score += 2.2  # Block low-card enemy with high control pair before finishing
        # Slightly boost picking up cheap/mid tempo if we hold big multi-card combos waiting to be led
        if (
            play.tier == 1
            and play.comp_key[0] <= 11
            and any(g.tier == 1 and len(g.cards) >= 5 for g in plan_before.groups)
        ):
            score += 0.7
    else:
        # Penalize breaking good combos/bombs/triplets
        brk = _structural_break_penalty(play, plan_before)
        if min_enemy_rem <= 3 and play.comp_key[0] >= 15:
            brk *= 0.5
        score += plan_delta * 0.9 - brk

    if play.card_type == TRIPLET_WITH_PAIR:
        wing_p = _wing_pair_power(play)
        if wing_p >= 13:
            score -= 0.45 * (wing_p - 12)
            if wing_p >= 15 and len(hand) > 5:
                score -= 3.5
            elif wing_p >= 15:
                score -= 1.2
    elif play.card_type in (STRAIGHT, TRIPLE_PAIR, STEEL_PLATE):
        nat_twos = _natural_twos_in_low_seq(play)
        if nat_twos > 0 and plan_after.num_turns >= 2:
            score -= 1.8 * nat_twos

    # Minimal cost bias: prefer using the smallest rank that beats target
    if play.tier == target.tier:
        overshoot = play.comp_key[0] - target.comp_key[0]
        score -= 0.10 * overshoot
        # Protect top controls (2, BJ, RJ) in opening/midgame unless target is high or enemy is dangerous
        if play.comp_key[0] >= 15 and min_enemy_rem > 7 and plan_after.num_turns > 3 and role != "STOPPER":
            if play.card_type in (SINGLE, PAIR):
                target_p = target.comp_key[0]
                if play.comp_key[0] == 17 and target_p <= 14:  # Don't burn Big Joker on <= A early!
                    score -= 4.2
                elif play.comp_key[0] == 17 and target_p == 15 and min_enemy_rem > 14 and plan_after.effective_turns > 6.5:
                    score -= 4.2  # Don't burn sole Big Joker on 2 with a scattered 20+ card hand early
                elif play.comp_key[0] == 16 and target_p <= 13:  # Don't burn Small Joker on <= K early!
                    score -= 3.2
                elif play.comp_key[0] == 15 and target_p <= 12:  # Don't burn 2 on <= Q early!
                    score -= 2.4
                elif (
                    play.card_type == PAIR
                    and play.comp_key[0] == 15
                    and target_p == 14
                    and min_enemy_rem > 14
                    and plan_after.effective_turns > 6.5
                    and not ctx.pass_gives_lead_to_enemy
                ):
                    score -= 2.8
                else:
                    score -= 1.2
        elif play.comp_key[0] >= 15:
            score -= 0.8

    if WILDCARD_CARD in play.cards and play.tier == 1:
        if play.card_type == SINGLE and len(play.cards) == 1 and len(hand) > 2:
            if state.next_seat in state.finished_seats or next_rem != 1:
                score -= 7.5
        else:
            score -= 2.2  # Don't casually waste H2 on regular follows

    # Positional urgency:
    if ctx.pass_gives_lead_to_enemy:
        # Passing hands the lead directly to enemy!
        if min_enemy_rem <= 7:
            score += 4.5
        elif ctx.partner_has_passed:
            score += 1.2
    elif ctx.partner_still_to_act:
        # Upper enemy led, partner hasn't acted yet -> be conservative about breaking plan
        if min_enemy_rem > 6 and not in_plan:
            score -= 1.8

    if role == "STOPPER":
        score += 2.2 if _structural_break_penalty(play, plan_before) == 0.0 else 1.4  # Urgency to take lead and finish 2nd/3rd

    return score


def _determine_role(plan: HandPlan, state: GameState) -> str:
    """Classify current tactical role."""
    enemy_finished = any(
        s in state.finished_seats for s in (state.next_seat, state.prev_seat)
    )
    if enemy_finished:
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


# --- Fast Endgame PIMC Rollout Engine ---

def _is_sub_bomb_split_rollout(m: EvaluatedPlay, nat_rank_cnt: Counter) -> bool:
    if m.card_type != BOMB:
        return False
    nat_ranks = [card_rank(c) for c in m.cards if c != WILDCARD_CARD]
    if not nat_ranks:
        return False
    mr = nat_ranks[0]
    return nat_rank_cnt[mr] >= 5 and len(nat_ranks) < nat_rank_cnt[mr]


def _fast_rollout_pick(
    hand: list[str],
    target: EvaluatedPlay | None,
    winning_seat: str | None,
    seat: str,
    rem_counts: dict[str, int],
    finished: list[str],
) -> EvaluatedPlay | None:
    """Ultra-fast heuristic policy used inside PIMC endgame rollouts."""
    moves = generate_legal_moves(hand, target=target, include_wildcard_combos=(len(hand) <= 10))
    nat_rank_cnt = Counter(card_rank(c) for c in hand if c != WILDCARD_CARD)
    if target is None:
        # Instant win check
        for m in moves:
            if len(m.cards) == len(hand):
                return m
        filtered = [
            m
            for m in moves
            if not _is_sub_bomb_split_rollout(m, nat_rank_cnt)
            and not (len(hand) > 2 and m.card_type == SINGLE and m.cards == (WILDCARD_CARD,))
        ]
        if filtered:
            moves = filtered
        # Prefer multi-card combos first, lowest rank, avoiding natural-2 in low sequences
        moves.sort(
            key=lambda m: (
                m.tier > 1,
                _natural_twos_in_low_seq(m) > 0,
                -len(m.cards),
                m.comp_key[0] if m.comp_key else 99,
            )
        )
        return moves[0]

    # Following
    for m in moves:
        if len(m.cards) == len(hand):
            return m

    partner = PARTNER_MAP[seat]
    if winning_seat == partner:
        return None  # Always pass to partner in fast rollout unless instant win

    if not moves:
        return None

    # Block 1-card next opponent with highest non-bomb single in rollouts
    next_s = NEXT_SEAT_MAP[seat]
    next_is_1card = next_s not in finished and rem_counts.get(next_s, 99) == 1
    if target.card_type == SINGLE and next_is_1card:
        nb_singles = [m for m in moves if m.tier == 1 and m.card_type == SINGLE]
        if nb_singles:
            return max(nb_singles, key=lambda m: m.comp_key)

    moves = [
        m
        for m in moves
        if not _is_sub_bomb_split_rollout(m, nat_rank_cnt)
        and not (
            len(hand) > 2
            and m.card_type == SINGLE
            and m.cards == (WILDCARD_CARD,)
            and not next_is_1card
        )
    ]
    if not moves:
        return None

    # Sort cheapest first; avoid bombs unless enemy is <= 5 cards or self nearly out
    moves.sort(key=lambda m: (m.tier, len(m.cards), m.comp_key))
    best = moves[0]
    if best.tier >= 2 and target.tier == 1:
        min_enemy = min(
            [rem_counts[s] for s in SEATS if s not in (seat, partner) and s not in finished],
            default=99,
        )
        if min_enemy > 5 and (len(hand) - len(best.cards)) > 2:
            return None
    return best


def _simulate_rollout(
    hands: dict[str, list[str]],
    start_seat: str,
    init_play: EvaluatedPlay | None,
    init_target: EvaluatedPlay | None,
    init_winning_seat: str | None,
    init_finished: list[str],
    our_team: set[str],
    rng: random.Random,
) -> float:
    """Simulate a determinized game to completion and return team score in [-3, +3]."""
    sim_hands = {s: list(cards) for s, cards in hands.items()}
    finished = list(init_finished)
    rem_counts = {s: len(sim_hands[s]) for s in SEATS}

    cur_seat = start_seat
    target = init_target
    winning_seat = init_winning_seat
    pass_streak = 0

    # Apply our candidate action at start_seat
    if init_play is not None:
        sim_hands[cur_seat] = _remaining_after(sim_hands[cur_seat], init_play)
        rem_counts[cur_seat] = len(sim_hands[cur_seat])
        target = init_play
        winning_seat = cur_seat
        pass_streak = 0
        if rem_counts[cur_seat] == 0:
            finished.append(cur_seat)
    else:
        pass_streak = 1

    # Check if game already ended (3 finished or 1 team all finished)
    if _is_game_over(finished, our_team):
        return _compute_team_utility(finished, our_team)

    steps = 0
    while steps < 180 and not _is_game_over(finished, our_team):
        steps += 1
        # Advance to next active seat
        cur_seat = NEXT_SEAT_MAP[cur_seat]
        while cur_seat in finished:
            # Check if trick ends (all other active seats passed or winning_seat passed back to itself/partner)
            if cur_seat == winning_seat:
                # 接风: winning_seat finished! Partner gets lead
                partner = PARTNER_MAP[winning_seat]
                target = None
                winning_seat = None
                pass_streak = 0
                cur_seat = partner
                if cur_seat in finished:
                    break
            else:
                cur_seat = NEXT_SEAT_MAP[cur_seat]

        if _is_game_over(finished, our_team):
            break

        # If turn returns to winning_seat, trick ends -> new lead
        if cur_seat == winning_seat:
            target = None
            winning_seat = None
            pass_streak = 0

        choice = _fast_rollout_pick(
            sim_hands[cur_seat], target, winning_seat, cur_seat, rem_counts, finished
        )
        if choice is None:
            pass_streak += 1
            active_count = 4 - len(finished)
            if winning_seat is not None and pass_streak >= active_count - (0 if winning_seat in finished else 1):
                # Trick won by winning_seat (or partner if winning_seat finished)
                next_leader = winning_seat if winning_seat not in finished else PARTNER_MAP[winning_seat]
                target = None
                winning_seat = None
                pass_streak = 0
                cur_seat = PREV_SEAT_MAP_LOOKUP[next_leader]
        else:
            sim_hands[cur_seat] = _remaining_after(sim_hands[cur_seat], choice)
            rem_counts[cur_seat] = len(sim_hands[cur_seat])
            target = choice
            winning_seat = cur_seat
            pass_streak = 0
            if rem_counts[cur_seat] == 0:
                finished.append(cur_seat)

    return _compute_team_utility(finished, our_team)


PREV_SEAT_MAP_LOOKUP = {"S": "W", "W": "N", "N": "E", "E": "S"}


def _is_game_over(finished: list[str], our_team: set[str]) -> bool:
    if len(finished) >= 3:
        return True
    if len(finished) == 2:
        # Both members of same team finished -> game ends immediately
        if (finished[0] in our_team) == (finished[1] in our_team):
            return True
    return False


def _compute_team_utility(finished: list[str], our_team: set[str]) -> float:
    """Exact competition scoring differential: +3/+2/+1 if we get 1st, -3/-2/-1 if enemy gets 1st."""
    if not finished:
        return 0.0
    first_is_ours = finished[0] in our_team
    if len(finished) >= 2 and (finished[1] in our_team) == first_is_ours:
        pts = 3.0
    elif len(finished) >= 3 and (finished[2] in our_team) == first_is_ours:
        pts = 2.0
    else:
        pts = 1.0
    return pts if first_is_ours else -pts


def _sample_determinization(
    hand: list[str], state: GameState, rng: random.Random
) -> dict[str, list[str]]:
    """Sample unknown cards into active seats matching rem_count and soft pass constraints."""
    pool: list[str] = []
    for c, cnt in state.unknown_pool.items():
        if cnt > 0:
            pool.extend([c] * cnt)
    rng.shuffle(pool)

    hands: dict[str, list[str]] = {state.seat: list(hand)}
    offset = 0
    for s in SEATS:
        if s == state.seat:
            continue
        if s in state.finished_seats or state.rem_count[s] == 0:
            hands[s] = []
        else:
            need = state.rem_count[s]
            hands[s] = pool[offset : offset + need]
            offset += need

    if state.passed_max_key:
        active_other = [
            s
            for s in SEATS
            if s != state.seat and s not in state.finished_seats and hands[s]
        ]
        if len(active_other) >= 2:
            for s in active_other:
                passed_single = state.passed_max_key.get((s, SINGLE))
                if passed_single is None:
                    continue
                p_cap = passed_single[0]
                unrestricted = [
                    o
                    for o in active_other
                    if o != s and (o, SINGLE) not in state.passed_max_key
                ]
                if not unrestricted:
                    continue
                for idx in range(len(hands[s])):
                    c_pow = card_power(hands[s][idx])
                    if c_pow > p_cap and rng.random() < 0.85:
                        swap_cands = [
                            (o, j)
                            for o in unrestricted
                            for j, c2 in enumerate(hands[o])
                            if card_power(c2) <= p_cap
                        ]
                        if not swap_cands:
                            break
                        o_pick, j_pick = rng.choice(swap_cands)
                        hands[s][idx], hands[o_pick][j_pick] = (
                            hands[o_pick][j_pick],
                            hands[s][idx],
                        )
    return hands


def evaluate_candidates_with_lookahead(
    hand: list[str],
    plan_before: HandPlan,
    state: GameState,
    ctx: TrickContext,
    cand_moves: list[EvaluatedPlay | None],
    role: str | None = None,
    max_nodes: int = 25,
) -> tuple[list[float], list[HandPlan | None]]:
    """Evaluate all candidates with a single decompose_hand lookahead per move."""
    if len(hand) >= 14:
        max_nodes = min(max_nodes, 15)
    if role is None:
        role = _determine_role(plan_before, state)
    scores: list[float] = []
    plans: list[HandPlan | None] = []
    for m in cand_moves:
        if m is None:
            scores.append(0.0)
            plans.append(plan_before)
            continue
        rem_hand = _remaining_after(hand, m)
        if not rem_hand:
            pa = HandPlan(
                groups=(),
                num_turns=0,
                effective_turns=0.0,
                bomb_count=0,
                control_count=0,
                score=20.0,
            )
            scores.append(1e6)
            plans.append(pa)
            continue
        pa = decompose_hand(rem_hand, max_nodes=max_nodes)
        if ctx.is_leading:
            sc = _score_lead_move(m, hand, plan_before, state, role, plan_after=pa)
        else:
            sc = _score_follow_move(m, hand, plan_before, ctx, state, role, plan_after=pa)
        scores.append(sc)
        plans.append(pa)
    return scores, plans


def _build_nn_features_for_candidates(
    hand: list[str],
    plan_before: HandPlan,
    state: GameState,
    ctx: TrickContext,
    legal_moves: list[EvaluatedPlay],
    role: str,
    seq: int,
    extra_move: EvaluatedPlay | None = None,
) -> tuple[list[EvaluatedPlay | None], list[float], list[list[float]], list[float]]:
    """Build pruned candidate list, state_vec, and lookahead action_vecs without duplication."""
    eval_nn = prune_candidates_for_nn(legal_moves, plan_before, max_cands=28)
    if extra_move is not None and not any(
        m.card_type == extra_move.card_type
        and m.comp_key == extra_move.comp_key
        and m.cards == extra_move.cards
        for m in eval_nn
    ):
        eval_nn.append(extra_move)
    cand_moves: list[EvaluatedPlay | None] = (
        list(eval_nn) if ctx.is_leading else [None] + list(eval_nn)
    )
    heur_scores, plan_afters = evaluate_candidates_with_lookahead(
        hand, plan_before, state, ctx, cand_moves, role=role, max_nodes=25
    )
    best_heur_score = max(heur_scores) if heur_scores else 0.0
    sorted_h_idx = sorted(range(len(heur_scores)), key=lambda i: heur_scores[i], reverse=True)
    heur_ranks = [0] * len(heur_scores)
    for rank_i, idx_i in enumerate(sorted_h_idx):
        heur_ranks[idx_i] = rank_i

    state_vec, state_cache = extract_state_features(
        hand, plan_before, state, ctx, legal_moves, seq=seq
    )
    action_vecs = [
        extract_action_features(
            m,
            hand,
            plan_before,
            state,
            ctx,
            state_cache,
            plan_after=pa,
            heur_score=hs,
            best_heur_score=best_heur_score,
            heur_rank=hr,
        )
        for m, pa, hs, hr in zip(cand_moves, plan_afters, heur_scores, heur_ranks)
    ]
    return cand_moves, state_vec, action_vecs, heur_scores


def _record_step_trace(
    trace_out: dict | None,
    cand_moves: list[EvaluatedPlay | None],
    state_vec: list[float],
    action_vecs: list[list[float]],
    chosen: EvaluatedPlay | None,
) -> None:
    """Write (state_vec, action_vecs, chosen_idx) into trace_out when collecting training data."""
    if trace_out is None or len(cand_moves) <= 1:
        return
    chosen_idx = 0
    for c_idx, mv in enumerate(cand_moves):
        if mv is chosen or (mv is None and chosen is None):
            chosen_idx = c_idx
            break
        if mv is not None and chosen is not None and mv.card_type == chosen.card_type and mv.comp_key == chosen.comp_key and mv.cards == chosen.cards:
            chosen_idx = c_idx
            break
    trace_out["state_vec"] = state_vec
    trace_out["action_vecs"] = action_vecs
    trace_out["chosen_idx"] = chosen_idx
    trace_out["action_vec"] = action_vecs[chosen_idx]


def choose_action(
    req: dict,
    state: GameState,
    ctx: TrickContext,
    time_budget_sec: float = 1.05,
    enable_pimc: bool = True,
    qnet: PurePythonQNet | None = None,
    nn_temperature: float = 0.0,
    nn_epsilon: float = 0.0,
    rng: random.Random | None = None,
    trace_out: dict | None = None,
) -> dict:
    """Main entry point: select a 100%-legal action for /act within time budget."""
    t_start = time.perf_counter()
    hand: list[str] = req["hand"]
    if not hand:
        return PASS_RESPONSE

    # Generate all legal moves beating ctx.target_play (or all plays if leading)
    legal_moves = generate_legal_moves(hand, target=ctx.target_play, include_wildcard_combos=True)

    # 0. Immediate win check: if any move empties our hand, play it!
    for m in legal_moves:
        if len(m.cards) == len(hand):
            return _safe_validate_and_return(m, hand, ctx)

    # If following and zero legal moves can beat target -> must pass
    if not ctx.is_leading and not legal_moves:
        return PASS_RESPONSE

    # Decompose hand
    plan_before = decompose_hand(hand, max_nodes=80)
    role = _determine_role(plan_before, state)

    # Neural Q-network path when qnet is provided
    if qnet is not None:
        cand_moves, state_vec, action_vecs, heur_scores = _build_nn_features_for_candidates(
            hand, plan_before, state, ctx, legal_moves, role, seq=int(req.get("seq", 0))
        )
        q_scores = qnet.score_batch(state_vec, action_vecs)

        # Safety guardrails against illegal/catastrophic misplays
        min_enemy_nn = min(
            [state.rem_count[s] for s in (state.next_seat, state.prev_seat) if s not in state.finished_seats],
            default=99,
        )
        next_is_1card = state.next_seat not in state.finished_seats and state.rem_count[state.next_seat] == 1
        partner_finished_nn = state.partner_seat in state.finished_seats
        enemy_finished_nn = any(
            s in state.finished_seats for s in (state.next_seat, state.prev_seat)
        )
        for i, (m, av, hs) in enumerate(zip(cand_moves, action_vecs, heur_scores)):
            if m is not None and ctx.partner_is_winning and m.tier >= 2:
                q_scores[i] -= 50.0  # Never bomb partner
            if m is not None and ctx.partner_is_winning and hs <= -10.0:
                q_scores[i] -= 12.0  # Do not overtake partner unless heuristic Case A/B/C sprint
            if ctx.is_leading and m is not None and m.tier >= 2 and hs <= -6.0:
                q_scores[i] -= 8.0  # Never lead a bomb/SF with >=2 turns remaining
            if (
                m is not None
                and m.tier >= 2
                and hs <= -25.0
                and plan_before.effective_turns > 5.0
                and min_enemy_nn >= 14
            ):
                q_scores[i] -= 3.5  # Block premature early bombs on scattered hands
            if (
                m is not None
                and m.card_type == SINGLE
                and len(m.cards) == 1
                and m.cards[0] == WILDCARD_CARD
                and len(hand) > 2
                and not (next_is_1card and av[55] > 0.5)
            ):
                q_scores[i] -= 5.5  # Protect H2 wildcard from casual single dumps
            if av[56] > 0.5:  # feeds_1card_next_small
                q_scores[i] -= 3.5
            elif av[55] > 0.5:  # blocks_1card_next_max
                q_scores[i] += 1.5
            if av[80] > 0.5:  # splits_larger_bomb
                q_scores[i] -= 6.0
            if av[85] > 0.5 and len(hand) >= 12:  # breaks_sf_for_tier1 early/midgame
                q_scores[i] -= 4.0
            if (
                m is not None
                and m.tier == 1
                and min_enemy_nn > 6
                and len(hand) - len(m.cards) > 1
                and not (next_is_1card and av[55] > 0.5)
                and _structural_break_penalty(m, plan_before) >= 4.5
            ):
                q_scores[i] -= 4.5  # Never break a natural bomb or SF into a Tier-1 play
            if (
                not ctx.is_leading
                and not ctx.partner_is_winning
                and m is not None
                and m.tier >= 2
                and ctx.winning_seat is not None
                and state.rem_count[ctx.winning_seat] <= 5
                and hs >= 5.0
            ):
                q_scores[i] += 2.5 + (1.5 if state.rem_count[ctx.winning_seat] <= 2 else 0.0)
            elif (
                not ctx.is_leading
                and not ctx.partner_is_winning
                and m is not None
                and m.tier >= 2
                and ctx.pass_gives_lead_to_enemy
                and min_enemy_nn <= 7
                and ctx.target_play is not None
                and len(ctx.target_play.cards) >= 5
                and hs >= 4.0
            ):
                q_scores[i] += 1.8
            if ctx.is_leading and next_is_1card and m is not None and m.tier == 1:
                if m.card_type != SINGLE:
                    q_scores[i] += 2.2
                elif (
                    (not state.is_highest_remaining(SINGLE, m.comp_key) or _structural_break_penalty(m, plan_before) > 0.0)
                    and any(c is not None and c.tier == 1 and c.card_type != SINGLE for c in cand_moves)
                ):
                    q_scores[i] -= 2.5
            if av[81] > 0.5:  # endgame_bomb_lockout
                q_scores[i] += 3.5
            if av[82] > 0.5:  # zombie_pass_risk
                q_scores[i] -= 2.2
            if (
                ctx.is_leading
                and plan_before.num_turns == 2
                and m is not None
                and m.tier == 1
                and min_enemy_nn <= 7
                and (
                    state.is_highest_remaining(m.card_type, m.comp_key)
                    or (m.card_type == PAIR and m.comp_key[0] >= 15)
                    or m.comp_key[0] == 17
                )
            ):
                q_scores[i] += 2.0
            if (
                not ctx.is_leading
                and m is not None
                and m.tier == 1
                and plan_before.num_turns <= 3
                and hs <= -1.5
                and not next_is_1card
                and (min_enemy_nn >= 5 or not ctx.pass_gives_lead_to_enemy)
                and _structural_break_penalty(m, plan_before) >= 2.2
            ):
                q_scores[i] -= 2.0
            if (
                m is not None
                and m.card_type == TRIPLET_WITH_PAIR
                and len(hand) > 5
                and _wing_pair_power(m) >= 15
            ):
                q_scores[i] -= 2.5
            if (
                partner_finished_nn
                and not ctx.is_leading
                and m is not None
                and ctx.pass_gives_lead_to_enemy
                and _structural_break_penalty(m, plan_before) == 0.0
                and hs >= 2.0
            ):
                q_scores[i] += 1.4  # 1v2 sprint for #2 to convert 3:0 double-up
            if (
                enemy_finished_nn
                and not ctx.is_leading
                and not ctx.partner_is_winning
                and m is not None
            ):
                if m.tier >= 2 and min_enemy_nn <= 8 and hs >= 4.0:
                    q_scores[i] += 1.8  # Anti-double-down bomb block
                elif (
                    m.tier == 1
                    and min_enemy_nn <= 8
                    and ctx.pass_gives_lead_to_enemy
                    and _structural_break_penalty(m, plan_before) == 0.0
                    and hs >= 1.5
                ):
                    q_scores[i] += 1.2  # Anti-double-down Tier-1 block

        scored_nn = sorted(
            zip(q_scores, cand_moves), key=lambda item: item[0], reverse=True
        )

        # Exploration mode (used during RL self-play data generation)
        if nn_epsilon > 0.0 or nn_temperature > 0.0:
            rgen = rng or random
            if nn_epsilon > 0.0 and rgen.random() < nn_epsilon:
                pool = cand_moves[: min(8, len(cand_moves))]
                chosen = rgen.choice(pool)
            elif nn_temperature > 0.0 and len(scored_nn) > 1:
                max_q = scored_nn[0][0]
                inv_t = 1.0 / nn_temperature
                weights = [math.exp(max(-20.0, (sc - max_q) * inv_t)) for sc, _ in scored_nn]
                tot_w = sum(weights)
                pick = rgen.random() * tot_w
                acc = 0.0
                chosen = scored_nn[0][1]
                for w, (_, mv) in zip(weights, scored_nn):
                    acc += w
                    if acc >= pick:
                        chosen = mv
                        break
            else:
                chosen = scored_nn[0][1]
            _record_step_trace(trace_out, cand_moves, state_vec, action_vecs, chosen)
            return _safe_validate_and_return(chosen, hand, ctx)

        # Optional close-tie or critical endgame PIMC refinement
        best_q, best_nn_move = scored_nn[0]
        chosen_final = best_nn_move
        if (
            enable_pimc
            and len(hand) <= 11
            and len(scored_nn) >= 2
            and ((best_q - scored_nn[1][0]) < 0.55 or min_enemy_nn <= 5)
            and (time.perf_counter() - t_start) < min(0.18, time_budget_sec * 0.35)
        ):
            top_k = [(sc, mv) for sc, mv in scored_nn[:4] if sc >= best_q - 0.9]
            if len(top_k) > 1:
                our_team = {state.seat, state.partner_seat}
                init_finished = [
                    f["seat"] for f in req.get("finished", []) if f.get("seat") in SEATS
                ]
                rgen = random.Random(int(req.get("seq", 0)) * 131 + int(req.get("game_no", 0)))
                totals = [0.0] * len(top_k)
                samples = 0
                deadline = min(t_start + 0.28, t_start + time_budget_sec * 0.45)
                while samples < 20 and time.perf_counter() < deadline:
                    det_hands = _sample_determinization(hand, state, rgen)
                    for idx, (_, cand_move) in enumerate(top_k):
                        if time.perf_counter() >= deadline:
                            break
                        totals[idx] += _simulate_rollout(
                            det_hands,
                            state.seat,
                            cand_move,
                            ctx.target_play,
                            ctx.winning_seat,
                            init_finished,
                            our_team,
                            rgen,
                        )
                    samples += 1
                if samples >= 4:
                    best_idx = max(
                        range(len(top_k)),
                        key=lambda idx: (totals[idx] / samples) + 0.35 * top_k[idx][0],
                    )
                    chosen_final = top_k[best_idx][1]
        _record_step_trace(trace_out, cand_moves, state_vec, action_vecs, chosen_final)
        return _safe_validate_and_return(chosen_final, hand, ctx)

    # Pre-prune candidate pool when opening with many wildcard combos so scoring stays < 150ms
    eval_moves = legal_moves
    if len(legal_moves) > 36:
        in_plan_moves = [m for m in legal_moves if _move_preserves_group(m, plan_before)]
        other_moves = [m for m in legal_moves if not _move_preserves_group(m, plan_before)]
        other_moves.sort(
            key=lambda m: (
                WILDCARD_CARD in m.cards,
                m.tier > 1,
                -len(m.cards),
                m.comp_key[0] if m.comp_key else 99,
            )
        )
        eval_moves = in_plan_moves + other_moves[: max(20, 36 - len(in_plan_moves))]

    # Score all candidates with fast heuristic
    heur_deadline = t_start + min(0.45, time_budget_sec * 0.5)
    scored_candidates: list[tuple[float, EvaluatedPlay | None]] = []
    if ctx.is_leading:
        for m in eval_moves:
            sc = _score_lead_move(m, hand, plan_before, state, role)
            scored_candidates.append((sc, m))
            if len(scored_candidates) >= 8 and time.perf_counter() >= heur_deadline:
                break
    else:
        scored_candidates.append((0.0, None))  # PASS baseline
        for m in eval_moves:
            sc = _score_follow_move(m, hand, plan_before, ctx, state, role)
            scored_candidates.append((sc, m))
            if len(scored_candidates) >= 8 and time.perf_counter() >= heur_deadline:
                break

    scored_candidates.sort(key=lambda item: item[0], reverse=True)
    best_heur_score, best_heur_move = scored_candidates[0]

    # Endgame PIMC search when hand is small or opponent is about to finish
    min_enemy_rem = min(
        [state.rem_count[s] for s in (state.next_seat, state.prev_seat) if s not in state.finished_seats],
        default=99,
    )
    # Never let PIMC resurrect strongly forbidden moves (e.g. beating partner Ace, suicide bomb lead, feeding 1-card enemy)
    pimc_pool = [
        item
        for item in scored_candidates
        if item[0] >= best_heur_score - 5.5 and (ctx.is_leading or item[0] > -4.0 or item[1] is None)
    ]
    if ctx.is_leading:
        pimc_pool = [item for item in pimc_pool if item[0] > -6.0 or item == scored_candidates[0]]

    decisive_lead = (
        len(scored_candidates) >= 2
        and (scored_candidates[0][0] - scored_candidates[1][0]) >= 4.5
    )

    use_pimc = (
        enable_pimc
        and len(pimc_pool) > 1
        and not decisive_lead
        and len(hand) <= 10
        and (time.perf_counter() - t_start) < time_budget_sec * 0.5
    )

    if use_pimc:
        top_k = pimc_pool[:7]
        # Only include PASS in PIMC if it was not decisively ruled out by heuristic
        if (
            not ctx.is_leading
            and all(m is not None for _, m in top_k)
            and best_heur_score <= 5.5
        ):
            top_k.append((0.0, None))

        our_team = {state.seat, state.partner_seat}
        init_finished = [f["seat"] for f in req.get("finished", []) if f.get("seat") in SEATS]
        rng = random.Random(int(req.get("seq", 0)) * 131 + int(req.get("game_no", 0)))

        totals = [0.0] * len(top_k)
        samples = 0
        max_samples = 22
        deadline = t_start + time_budget_sec

        while samples < max_samples and time.perf_counter() < deadline:
            det_hands = _sample_determinization(hand, state, rng)
            for idx, (_, cand_move) in enumerate(top_k):
                if time.perf_counter() >= deadline:
                    break
                totals[idx] += _simulate_rollout(
                    det_hands,
                    state.seat,
                    cand_move,
                    ctx.target_play,
                    ctx.winning_seat,
                    init_finished,
                    our_team,
                    rng,
                )
            samples += 1

        if samples >= 4:
            # Weight heuristic prior stronger when >= 8 cards remain to prevent noisy sample inversions
            heur_weight = 0.08 if len(hand) >= 8 else 0.02
            best_idx = max(
                range(len(top_k)),
                key=lambda i: (totals[i] / samples) + heur_weight * top_k[i][0],
            )
            chosen = top_k[best_idx][1]
            if trace_out is not None:
                cands_t, sv_t, avs_t, _ = _build_nn_features_for_candidates(
                    hand, plan_before, state, ctx, legal_moves, role, int(req.get("seq", 0)), extra_move=chosen
                )
                _record_step_trace(trace_out, cands_t, sv_t, avs_t, chosen)
            return _safe_validate_and_return(chosen, hand, ctx)

    if trace_out is not None:
        cands_t, sv_t, avs_t, _ = _build_nn_features_for_candidates(
            hand, plan_before, state, ctx, legal_moves, role, int(req.get("seq", 0)), extra_move=best_heur_move
        )
        _record_step_trace(trace_out, cands_t, sv_t, avs_t, best_heur_move)
    return _safe_validate_and_return(best_heur_move, hand, ctx)


def _safe_validate_and_return(
    move: EvaluatedPlay | None, hand: list[str], ctx: TrickContext
) -> dict:
    """Final referee pre-check: guarantee 0 illegal plays ever leave this service."""
    if move is None:
        if ctx.is_leading:
            # Should never pass when leading; fallback to smallest single card
            smallest = sort_cards_asc(hand)[0]
            return {"action": "play", "cards": [smallest]}
        return PASS_RESPONSE

    try:
        payload = move.to_payload()
        ev = evaluate_play(
            payload["cards"],
            payload.get("wildcard"),
            hand=hand,
            enforce_straight_order=True,
        )
        if not can_beat(ev, ctx.target_play):
            raise RuleViolation("CANNOT_BEAT", "failed final can_beat check")
        return payload
    except Exception:
        if ctx.is_leading:
            smallest = sort_cards_asc(hand)[0]
            return {"action": "play", "cards": [smallest]}
        return PASS_RESPONSE
