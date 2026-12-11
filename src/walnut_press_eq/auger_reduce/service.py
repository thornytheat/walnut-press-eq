from __future__ import annotations

import math
from dataclasses import replace
from typing import Sequence

from ..expeller_guard.contracts import GuardVerdict
from ..oil_standard.contracts import ScaledChamberVector
from .contracts import CompPair, ReducedPressSummary, ScalarSeriesSummary, ShardMomentPack


def error_free_sum(a: float, b: float) -> tuple[float, float]:
    total = a + b
    virtual = total - a
    return total, (a - (total - virtual)) + (b - virtual)


def add_pairs(left: CompPair, right: CompPair) -> CompPair:
    s1, e1 = error_free_sum(left.hi, right.hi)
    s2, e2 = error_free_sum(left.lo, right.lo)
    hi, carry = error_free_sum(s1, e1 + s2)
    return CompPair(hi, carry + e2)


def scale_pair(pair: CompPair, factor: float) -> CompPair:
    hi, lo = error_free_sum(pair.hi * factor, pair.lo * factor)
    return CompPair(hi, lo)


def exact_pair_from_terms(terms: Sequence[float]) -> CompPair:
    if not terms:
        return CompPair(0.0, 0.0)
    hi = math.fsum(terms)
    out_hi, out_lo = error_free_sum(hi, math.fsum((*terms, -hi)))
    return CompPair(out_hi, out_lo)


class AugerReduceService:
    def empty_pack(self, shard_id: str, recipe_ver: str, dim: int = 6) -> ShardMomentPack:
        zeros = tuple(CompPair(0.0, 0.0) for _ in range(dim))
        return ShardMomentPack(
            shard_id, recipe_ver, dim, 0, 0, 0, CompPair(0.0, 0.0),
            tuple(0.0 for _ in range(dim)), zeros, zeros, 0.0, CompPair(0.0, 0.0), CompPair(0.0, 0.0), zeros,
        )

    def reduce_vectors(
        self,
        vectors: Sequence[ScaledChamberVector],
        verdicts: Sequence[GuardVerdict],
        shard_id: str,
        recipe_ver: str,
        use_raw_features: bool = False,
    ) -> ShardMomentPack:
        if len(vectors) != len(verdicts):
            raise ValueError("vectors and verdicts length mismatch")
        dim = len(vectors[0].scaled_features) if vectors else 6
        masked = isolated = 0
        valid: list[tuple[tuple[float, ...], float, float]] = []
        for vec, verdict in sorted(zip(vectors, verdicts), key=lambda item: item[0].canonical_key):
            if not vec.active_press or verdict.status == "masked":
                masked += 1
            elif verdict.weight <= 0.0 or verdict.status == "isolated":
                isolated += 1
            else:
                valid.append((vec.raw_features if use_raw_features else vec.scaled_features, float(vec.residual_oil_pct), float(verdict.weight)))

        if not valid:
            return replace(self.empty_pack(shard_id, recipe_ver, dim), masked_count=masked, isolated_count=isolated)

        x_anchor = tuple(min(e[0][d] for e in valid) for d in range(dim))
        y_anchor = min(e[1] for e in valid)
        w_pair = exact_pair_from_terms([e[2] for e in valid])
        y_diffs = [e[1] - y_anchor for e in valid]
        y_mom1 = exact_pair_from_terms([e[2] * dy for e, dy in zip(valid, y_diffs)])
        y_mom2 = exact_pair_from_terms([e[2] * dy * dy for e, dy in zip(valid, y_diffs)])

        x_mom1, x_mom2, xy_cross = [], [], []
        for d in range(dim):
            ad = x_anchor[d]
            dxs = [e[0][d] - ad for e in valid]
            x_mom1.append(exact_pair_from_terms([e[2] * dx for e, dx in zip(valid, dxs)]))
            x_mom2.append(exact_pair_from_terms([e[2] * dx * dx for e, dx in zip(valid, dxs)]))
            xy_cross.append(exact_pair_from_terms([e[2] * dx * dy for e, dx, dy in zip(valid, dxs, y_diffs)]))

        return ShardMomentPack(
            shard_id, recipe_ver, dim, len(valid), masked, isolated, w_pair,
            x_anchor, tuple(x_mom1), tuple(x_mom2), y_anchor, y_mom1, y_mom2, tuple(xy_cross),
        )

    def _shift_moment_pair(
        self, first_mom: CompPair, second_mom: CompPair, weight: CompPair, delta: float
    ) -> tuple[CompPair, CompPair]:
        if delta == 0.0:
            return first_mom, second_mom
        wd = scale_pair(weight, delta)
        return add_pairs(first_mom, wd), add_pairs(add_pairs(second_mom, scale_pair(first_mom, 2.0 * delta)), scale_pair(wd, delta))

    def _shift_cross_pair(
        self, xy: CompPair, x_first: CompPair, y_first: CompPair, weight: CompPair, dx: float, dy: float
    ) -> CompPair:
        out = xy
        if dx != 0.0:
            out = add_pairs(out, scale_pair(y_first, dx))
        if dy != 0.0:
            out = add_pairs(out, scale_pair(x_first, dy))
        if dx != 0.0 and dy != 0.0:
            out = add_pairs(out, scale_pair(weight, dx * dy))
        return out

    def merge_packs(self, left: ShardMomentPack, right: ShardMomentPack, merged_shard_id: str = "MERGED") -> ShardMomentPack:
        if left.recipe_ver != right.recipe_ver:
            raise ValueError(f"recipe mismatch: {left.recipe_ver} vs {right.recipe_ver}")
        if left.dim != right.dim:
            raise ValueError(f"feature dimension mismatch: {left.dim} vs {right.dim}")

        masked_total, isolated_total = left.masked_count + right.masked_count, left.isolated_count + right.isolated_count
        if left.is_empty() and right.is_empty():
            return replace(self.empty_pack(merged_shard_id, left.recipe_ver, left.dim), masked_count=masked_total, isolated_count=isolated_total)
        if left.is_empty():
            return replace(right, shard_id=merged_shard_id, masked_count=masked_total, isolated_count=isolated_total)
        if right.is_empty():
            return replace(left, shard_id=merged_shard_id, masked_count=masked_total, isolated_count=isolated_total)

        new_x_anchor = tuple(min(left.x_anchor[d], right.x_anchor[d]) for d in range(left.dim))
        new_y_anchor = min(left.y_anchor, right.y_anchor)
        dy_l, dy_r = left.y_anchor - new_y_anchor, right.y_anchor - new_y_anchor
        ly1, ly2 = self._shift_moment_pair(left.y_m1, left.y_m2, left.weight_sum, dy_l)
        ry1, ry2 = self._shift_moment_pair(right.y_m1, right.y_m2, right.weight_sum, dy_r)

        merged_x1, merged_x2, merged_xy = [], [], []
        for d in range(left.dim):
            dx_l, dx_r = left.x_anchor[d] - new_x_anchor[d], right.x_anchor[d] - new_x_anchor[d]
            lx1, lx2 = self._shift_moment_pair(left.x_m1[d], left.x_m2[d], left.weight_sum, dx_l)
            rx1, rx2 = self._shift_moment_pair(right.x_m1[d], right.x_m2[d], right.weight_sum, dx_r)
            merged_x1.append(add_pairs(lx1, rx1))
            merged_x2.append(add_pairs(lx2, rx2))
            lxy = self._shift_cross_pair(left.xy_cross[d], left.x_m1[d], left.y_m1, left.weight_sum, dx_l, dy_l)
            rxy = self._shift_cross_pair(right.xy_cross[d], right.x_m1[d], right.y_m1, right.weight_sum, dx_r, dy_r)
            merged_xy.append(add_pairs(lxy, rxy))

        return ShardMomentPack(
            merged_shard_id, left.recipe_ver, left.dim, left.active_count + right.active_count,
            masked_total, isolated_total, add_pairs(left.weight_sum, right.weight_sum),
            new_x_anchor, tuple(merged_x1), tuple(merged_x2),
            new_y_anchor, add_pairs(ly1, ry1), add_pairs(ly2, ry2), tuple(merged_xy),
        )

    def merge_many(
        self, packs: Sequence[ShardMomentPack], recipe_ver: str, merged_shard_id: str = "MERGED", dim: int = 6
    ) -> ShardMomentPack:
        if not packs:
            return self.empty_pack(merged_shard_id, recipe_ver, dim)
        ordered = sorted(packs, key=lambda p: (p.shard_id, p.y_anchor, p.active_count, p.weight_sum.value()))
        acc = ordered[0]
        for nxt in ordered[1:]:
            acc = self.merge_packs(acc, nxt, merged_shard_id)
        return acc if acc.shard_id == merged_shard_id else replace(acc, shard_id=merged_shard_id)

    def finalize_summary(self, pack: ShardMomentPack) -> ReducedPressSummary:
        if pack.is_empty():
            zeros = tuple(0.0 for _ in range(pack.dim))
            return ReducedPressSummary(pack.shard_id, pack.recipe_ver, 0, pack.masked_count, pack.isolated_count, 0.0, zeros, zeros, 0.0, 0.0, zeros)
        total_w = pack.weight_sum.value()
        y_first = pack.y_m1.value()
        y_delta = y_first / total_w
        y_var = max(0.0, (pack.y_m2.value() - y_first * y_delta) / total_w)

        f_means, f_vars, f_covs = [], [], []
        for d in range(pack.dim):
            x_first = pack.x_m1[d].value()
            x_delta = x_first / total_w
            f_means.append(pack.x_anchor[d] + x_delta)
            f_vars.append(max(0.0, (pack.x_m2[d].value() - x_first * x_delta) / total_w))
            f_covs.append((pack.xy_cross[d].value() - x_first * y_delta) / total_w)
        return ReducedPressSummary(
            pack.shard_id, pack.recipe_ver, pack.active_count, pack.masked_count, pack.isolated_count,
            total_w, tuple(f_means), tuple(f_vars), pack.y_anchor + y_delta, y_var, tuple(f_covs),
        )

    def reduce_scalar_series(self, values: Sequence[float], weights: Sequence[float] | None = None) -> ScalarSeriesSummary:
        if not values:
            return ScalarSeriesSummary(0, 0.0, 0.0, 0.0, 0.0, 0.0)
        w_list = [1.0] * len(values) if weights is None else [float(w) for w in weights]
        if len(w_list) != len(values):
            raise ValueError("values and weights must have identical length")
        pairs = sorted(((float(v), w) for v, w in zip(values, w_list) if w > 0.0 and math.isfinite(v)), key=lambda x: x[0])
        if not pairs:
            return ScalarSeriesSummary(0, 0.0, 0.0, 0.0, 0.0, 0.0)
        anchor = pairs[0][0]
        w_sum = exact_pair_from_terms([w for _, w in pairs]).value()
        first_mom = exact_pair_from_terms([w * (v - anchor) for v, w in pairs]).value()
        second_mom = exact_pair_from_terms([w * (v - anchor) ** 2 for v, w in pairs]).value()
        delta = first_mom / w_sum
        variance = max(0.0, (second_mom - first_mom * delta) / w_sum)
        return ScalarSeriesSummary(len(pairs), w_sum, anchor, anchor + delta, variance, math.sqrt(variance))
