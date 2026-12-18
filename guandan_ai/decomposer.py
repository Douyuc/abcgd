"""Fast branch-and-bound dynamic hand decomposition and evaluation engine."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .cards import (
    JOKERS,
    RANK_POWER,
    SUITS,
    SUIT_STRENGTH,
    WILDCARD_CARD,
    card_power,
    card_rank,
    card_suit,
    format_sequence_cards,
    format_straight_cards,
    sort_hand,
)
from .rules import (
    BOMB,
    FOUR_JOKERS,
    PAIR,
    SINGLE,
    STEEL_PLATE,
    STEEL_PLATE_WINDOWS,
    STRAIGHT,
    STRAIGHT_FLUSH,
    STRAIGHT_WINDOWS,
    TRIPLE_PAIR,
    TRIPLE_PAIR_WINDOWS,
    TRIPLET,
    TRIPLET_WITH_PAIR,
    EvaluatedPlay,
)


@dataclass
class HandPlan:
    """A full decomposition of a hand into playable combinations plus evaluation metrics."""

    groups: tuple[EvaluatedPlay, ...]
    num_turns: int
    effective_turns: float
    bomb_count: int
    control_count: int
    score: float


def _score_plan(groups: list[EvaluatedPlay]) -> HandPlan:
    """Evaluate a complete hand decomposition."""
    num_turns = len(groups)
    bomb_count = 0
    control_count = 0
    bomb_bonus = 0.0
    weak_penalty = 0.0
    combo_bonus = 0.0

    for g in groups:
        if g.tier >= 2:
            bomb_count += 1
            control_count += 1
            # Tier 6 > Tier 5 > Tier 4 (SF) > Tier 3 > Tier 2
            if g.tier == 6:
                bomb_bonus += 5.5
            elif g.tier == 5:
                sz = g.comp_key[0]
                bomb_bonus += 4.2 + 0.4 * (sz - 6)
            elif g.tier == 4:
                bomb_bonus += 3.8 + 0.04 * g.comp_key[0]
            elif g.tier == 3:
                bomb_bonus += 3.0 + 0.03 * g.comp_key[0]
            else:
                bomb_bonus += 2.2 + 0.03 * g.comp_key[0]
            # Opportunity cost for consuming H2 inside a bomb or SF (penalize 2-wildcard SF/bomb extra)
            if g.wildcard:
                wc_targets = g.wildcard[0][1].split(",")
                wc_sub = sum(1 for t in wc_targets if t != WILDCARD_CARD)
                bomb_bonus -= 0.40 * wc_sub + (0.70 if wc_sub >= 2 else 0.0)
        else:
            p = g.comp_key[0]
            if g.card_type == SINGLE:
                if p >= 15:  # 2, BJ, RJ
                    control_count += 1
                    combo_bonus += 0.6 + 0.25 * (p - 15)
                elif p == 14:  # A
                    combo_bonus += 0.25
                elif p <= 9:
                    weak_penalty += 0.35 + 0.05 * (10 - p)
                else:
                    weak_penalty += 0.12
            elif g.card_type == PAIR:
                if p >= 15:
                    control_count += 1
                    combo_bonus += 0.8 + 0.25 * (p - 15)
                elif p >= 13:  # K, A
                    combo_bonus += 0.3
                elif p <= 8:
                    weak_penalty += 0.25 + 0.04 * (9 - p)
            elif g.card_type == TRIPLET:
                if p >= 14:
                    combo_bonus += 0.45
                elif p <= 7:
                    weak_penalty += 0.2
            elif g.card_type == TRIPLET_WITH_PAIR:
                combo_bonus += 0.35 + (0.25 if p >= 12 else 0.0)
            elif g.card_type in (STRAIGHT, TRIPLE_PAIR, STEEL_PLATE):
                # Sequence combos dump many cards in 1 turn
                combo_bonus += 0.5 + 0.04 * p
                # Penalize burying natural '2' (power 15) or low 'A' into tiny low sequences (A2345, 223344, etc.)
                wc_targets = g.wildcard[0][1].split(",") if g.wildcard else []
                wc_count = len(wc_targets)
                nat_twos = (
                    sum(1 for c in g.cards if card_rank(c) == "2")
                    - wc_count
                    + sum(1 for t in wc_targets if t == WILDCARD_CARD)
                )
                if nat_twos > 0:
                    weak_penalty += 1.45 * nat_twos
                if p <= 5:
                    nat_aces = sum(1 for c in g.cards if card_rank(c) == "A")
                    if nat_aces > 0:
                        weak_penalty += 0.65 * nat_aces
                if wc_count > 0:
                    weak_penalty += 0.75 * wc_count

    # Control cards let you win back lead and shed weak turns
    effective_turns = max(1.0, num_turns - 0.45 * min(control_count, num_turns - 1))
    # Main objective: fewer turns, strong bombs/controls, fewer weak orphans
    score = -2.0 * num_turns + bomb_bonus + combo_bonus - weak_penalty
    return HandPlan(
        groups=tuple(groups),
        num_turns=num_turns,
        effective_turns=effective_turns,
        bomb_count=bomb_count,
        control_count=control_count,
        score=score,
    )


def _solve_residual(counts: Counter[str]) -> list[EvaluatedPlay]:
    """Deterministically decompose remaining cards (no sequence combos left) into bombs, triplets+pairs, pairs, singles."""
    by_rank: dict[str, list[str]] = {}
    for card, cnt in counts.items():
        if cnt > 0:
            r = card_rank(card)
            by_rank.setdefault(r, []).extend([card] * cnt)

    # Sort each rank's cards in platform order
    for r in by_rank:
        by_rank[r] = sort_hand(by_rank[r])

    groups: list[EvaluatedPlay] = []

    # Four jokers
    if len(by_rank.get("BJ", [])) == 2 and len(by_rank.get("RJ", [])) == 2:
        groups.append(EvaluatedPlay(FOUR_JOKERS, 6, (), ("BJ", "BJ", "RJ", "RJ"), ()))
        by_rank.pop("BJ", None)
        by_rank.pop("RJ", None)

    triplets: list[tuple[str, tuple[str, ...]]] = []
    pairs: list[tuple[str, tuple[str, ...]]] = []
    singles: list[tuple[str, tuple[str, ...]]] = []

    for r, r_cards in by_rank.items():
        n = len(r_cards)
        if n >= 4 and r not in JOKERS:
            tier = 2 if n == 4 else (3 if n == 5 else 5)
            key = (RANK_POWER[r],) if n <= 5 else (n, RANK_POWER[r])
            groups.append(EvaluatedPlay(BOMB, tier, key, tuple(r_cards), ()))
        elif n == 3 and r not in JOKERS:
            triplets.append((r, tuple(r_cards)))
        elif n == 2:
            pairs.append((r, tuple(r_cards)))
        elif n == 1:
            singles.append((r, (r_cards[0],)))
        elif n == 3 and r in JOKERS:
            # Should not happen in valid 2-deck game, but keep safe
            pairs.append((r, tuple(r_cards[:2])))
            singles.append((r, (r_cards[2],)))

    # Attach smallest non-2/non-joker pairs to triplets to form TRIPLET_WITH_PAIR
    triplets.sort(key=lambda x: RANK_POWER[x[0]])
    pairs.sort(key=lambda x: RANK_POWER[x[0]])

    pair_idx = 0
    for tr_r, tr_cards in triplets:
        # Don't waste a high pair (>=2 or Joker) as a wing if avoidable, though still reduces turns by 1
        if pair_idx < len(pairs) and RANK_POWER[pairs[pair_idx][0]] <= 14:
            _, pr_cards = pairs[pair_idx]
            pair_idx += 1
            groups.append(
                EvaluatedPlay(
                    TRIPLET_WITH_PAIR, 1, (RANK_POWER[tr_r],), tr_cards + pr_cards, ()
                )
            )
        elif pair_idx < len(pairs) and len(triplets) - triplets.index((tr_r, tr_cards)) <= 1 and len(pairs) - pair_idx >= 2:
            _, pr_cards = pairs[pair_idx]
            pair_idx += 1
            groups.append(
                EvaluatedPlay(
                    TRIPLET_WITH_PAIR, 1, (RANK_POWER[tr_r],), tr_cards + pr_cards, ()
                )
            )
        else:
            groups.append(EvaluatedPlay(TRIPLET, 1, (RANK_POWER[tr_r],), tr_cards, ()))

    for i in range(pair_idx, len(pairs)):
        pr_r, pr_cards = pairs[i]
        groups.append(EvaluatedPlay(PAIR, 1, (RANK_POWER[pr_r],), pr_cards, ()))

    for sr_r, sr_cards in singles:
        groups.append(EvaluatedPlay(SINGLE, 1, (RANK_POWER[sr_r],), sr_cards, ()))

    return groups


def _extract_candidate_combos(counts: Counter[str], allow_wildcard: bool = True) -> list[EvaluatedPlay]:
    """Extract high-value sequence / wildcard combos to branch on during decomposition."""
    candidates: list[EvaluatedPlay] = []
    h2_cnt = counts.get(WILDCARD_CARD, 0) if allow_wildcard else 0

    # Map non-H2 cards by rank & (rank, suit)
    non_h2_by_rank: dict[str, list[str]] = {}
    all_by_rank: dict[str, list[str]] = {}
    for c, cnt in counts.items():
        if cnt <= 0:
            continue
        r = card_rank(c)
        all_by_rank.setdefault(r, []).extend([c] * cnt)
        if c != WILDCARD_CARD:
            non_h2_by_rank.setdefault(r, []).extend([c] * cnt)

    for r in all_by_rank:
        all_by_rank[r] = sort_hand(all_by_rank[r])
    for r in non_h2_by_rank:
        non_h2_by_rank[r] = sort_hand(non_h2_by_rank[r])

    # 1. Wildcard Bomb upgrades (e.g. 3 -> 4 bomb, 5 -> 6 bomb; skip 4 -> 5 unless 5+ -> 6)
    if h2_cnt > 0:
        for r, r_cards in non_h2_by_rank.items():
            if r in JOKERS or r == "2":
                continue
            nat = len(r_cards)
            for use_w in range(1, h2_cnt + 1):
                sz = nat + use_w
                if sz == 4 or sz >= 6 or (sz == 5 and nat == 4):
                    chosen = tuple(r_cards) + (WILDCARD_CARD,) * use_w
                    tier = 2 if sz == 4 else (3 if sz == 5 else 5)
                    key = (RANK_POWER[r],) if sz <= 5 else (sz, RANK_POWER[r])
                    wc = ((WILDCARD_CARD, ",".join([f"S{r}"] * use_w)),)
                    candidates.append(EvaluatedPlay(BOMB, tier, key, chosen, wc))

    # 2. Straight Flushes (natural and up to 2 H2)
    for high_pos, win in STRAIGHT_WINDOWS:
        for suit in SUITS:
            present: list[str] = []
            missing: list[str] = []
            for r in win:
                tc = f"{suit}{r}"
                if tc == WILDCARD_CARD:
                    if counts.get(WILDCARD_CARD, 0) > 0:
                        present.append(WILDCARD_CARD)
                    else:
                        missing.append(tc)
                elif counts.get(tc, 0) > 0:
                    present.append(tc)
                else:
                    missing.append(tc)
            used_nat_h2 = 1 if WILDCARD_CARD in present else 0
            avail_h2 = h2_cnt - used_nat_h2
            if len(missing) == 0:
                ordered_list, _ = format_straight_cards(present)
                candidates.append(
                    EvaluatedPlay(STRAIGHT_FLUSH, 4, (high_pos, SUIT_STRENGTH[suit]), tuple(ordered_list), ())
                )
            elif 0 < len(missing) <= avail_h2:
                raw = present + [WILDCARD_CARD] * len(missing)
                if used_nat_h2 == 1:
                    all_t = ["H2"] + missing
                    ordered_list, ordered_t = format_straight_cards(raw, all_t)
                else:
                    ordered_list, ordered_t = format_straight_cards(raw, missing)
                wc = ((WILDCARD_CARD, ",".join(ordered_t)),)
                candidates.append(
                    EvaluatedPlay(STRAIGHT_FLUSH, 4, (high_pos, SUIT_STRENGTH[suit]), tuple(ordered_list), wc)
                )

    # 3. Steel Plates (natural & 1-wildcard)
    for high_pos, win in STEEL_PLATE_WINDOWS:
        # Don't usually break a 4+ bomb to make a steel plate unless desperate, allow natural <=3
        if all(len(all_by_rank.get(r, [])) >= 3 for r in win):
            chosen = []
            for r in win:
                chosen.extend(all_by_rank[r][-3:])
            candidates.append(EvaluatedPlay(STEEL_PLATE, 1, (high_pos,), tuple(chosen), ()))
        elif h2_cnt > 0:
            # Try filling 1 missing card
            non_h2_cards = []
            targets = []
            need = 0
            for r in win:
                avail = non_h2_by_rank.get(r, [])
                take = min(3, len(avail))
                non_h2_cards.extend(avail[-take:] if take > 0 else [])
                deficit = 3 - take
                if deficit > 0:
                    need += deficit
                    targets.extend(["H2" if r == "2" else f"C{r}"] * deficit)
            if 0 < need <= h2_cnt and any(t != "H2" for t in targets):
                raw = non_h2_cards + [WILDCARD_CARD] * need
                ordered_cards, ordered_t = format_sequence_cards(raw, targets)
                candidates.append(
                    EvaluatedPlay(
                        STEEL_PLATE,
                        1,
                        (high_pos,),
                        tuple(ordered_cards),
                        ((WILDCARD_CARD, ",".join(ordered_t)),),
                    )
                )

    # 4. Triple Pairs (natural & 1-wildcard)
    for high_pos, win in TRIPLE_PAIR_WINDOWS:
        if all(len(all_by_rank.get(r, [])) >= 2 for r in win):
            chosen = []
            for r in win:
                chosen.extend(all_by_rank[r][-2:])
            candidates.append(EvaluatedPlay(TRIPLE_PAIR, 1, (high_pos,), tuple(chosen), ()))
        elif h2_cnt > 0:
            non_h2_cards = []
            targets = []
            need = 0
            for r in win:
                avail = non_h2_by_rank.get(r, [])
                take = min(2, len(avail))
                non_h2_cards.extend(avail[-take:] if take > 0 else [])
                deficit = 2 - take
                if deficit > 0:
                    need += deficit
                    targets.extend(["H2" if r == "2" else f"C{r}"] * deficit)
            if need == 1 and need <= h2_cnt and any(t != "H2" for t in targets):
                raw = non_h2_cards + [WILDCARD_CARD]
                ordered_cards, ordered_t = format_sequence_cards(raw, targets)
                candidates.append(
                    EvaluatedPlay(
                        TRIPLE_PAIR,
                        1,
                        (high_pos,),
                        tuple(ordered_cards),
                        ((WILDCARD_CARD, ",".join(ordered_t)),),
                    )
                )

    # 5. Straights (natural & up to 1 H2; 2 H2s in normal straight rarely beats bombs/pairs)
    for high_pos, win in STRAIGHT_WINDOWS:
        if all(len(all_by_rank.get(r, [])) >= 1 for r in win):
            chosen = [all_by_rank[r][-1] for r in win]
            suits = {card_suit(c) for c in chosen}
            if len(suits) > 1:
                ordered_list, _ = format_straight_cards(chosen)
                candidates.append(EvaluatedPlay(STRAIGHT, 1, (high_pos,), tuple(ordered_list), ()))
        elif h2_cnt > 0:
            # 1 missing rank
            present_r = [r for r in win if len(non_h2_by_rank.get(r, [])) >= 1]
            if len(present_r) == 4:
                missing_r = [r for r in win if r not in present_r][0]
                if missing_r != "2":
                    chosen = [non_h2_by_rank[r][-1] for r in present_r]
                    present_suits = {card_suit(c) for c in chosen}
                    t_suit = "C" if "C" not in present_suits else "D"
                    target = f"{t_suit}{missing_r}"
                    raw = chosen + [WILDCARD_CARD]
                    ordered_list, ordered_t = format_straight_cards(raw, [target])
                    if len({card_suit(c) for c in chosen} | {t_suit}) > 1:
                        candidates.append(
                            EvaluatedPlay(
                                STRAIGHT, 1, (high_pos,), tuple(ordered_list), ((WILDCARD_CARD, ",".join(ordered_t)),)
                            )
                        )

    return candidates


def decompose_hand(hand: list[str], max_nodes: int = 80) -> HandPlan:
    """Find a near-optimal hand decomposition fast via bounded backtracking."""
    if not hand:
        return HandPlan(groups=(), num_turns=0, effective_turns=0.0, bomb_count=0, control_count=0, score=0.0)

    init_counts = Counter(hand)
    best_plan = _score_plan(_solve_residual(init_counts))
    nodes = 0

    def dfs(counts: Counter[str], chosen_groups: list[EvaluatedPlay], start_idx: int, cands: list[EvaluatedPlay]) -> None:
        nonlocal best_plan, nodes
        nodes += 1
        if nodes > max_nodes:
            return

        # Evaluate residual from current state
        residual = _solve_residual(counts)
        plan = _score_plan(chosen_groups + residual)
        if plan.score > best_plan.score:
            best_plan = plan

        for idx in range(start_idx, len(cands)):
            if nodes > max_nodes:
                break
            cand = cands[idx]
            # Check availability
            need = Counter(cand.cards)
            if any(counts[c] < n for c, n in need.items()):
                continue

            # Heuristic pruning: don't break a 4+ natural bomb for a Tier 1 straight/triple_pair unless needed
            breaks_bomb = False
            if cand.tier == 1:
                for c in need:
                    if c != WILDCARD_CARD:
                        r = card_rank(c)
                        r_total = sum(cnt for card, cnt in counts.items() if card_rank(card) == r and cnt > 0)
                        if r_total >= 4:
                            breaks_bomb = True
                            break
            if breaks_bomb:
                continue

            for c, n in need.items():
                counts[c] -= n
            chosen_groups.append(cand)
            dfs(counts, chosen_groups, idx + 1, cands)
            chosen_groups.pop()
            for c, n in need.items():
                counts[c] += n

    cands = _extract_candidate_combos(init_counts, allow_wildcard=True)
    # Sort candidates: higher tier / more cards / natural (0-wildcard) first
    cands.sort(key=lambda g: (g.tier, len(g.cards), not bool(g.wildcard), g.comp_key), reverse=True)
    # Limit candidate pool slightly if unusually huge
    cands = cands[:28]
    if cands:
        dfs(init_counts, [], 0, cands)

    return best_plan
