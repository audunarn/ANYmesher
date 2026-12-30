#pragma once

#include <anymesher/ieee.hpp>
#include <stddef.h>
#include <stdint.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif

namespace anymesher_fhs {

#if defined(__clang__)
#define ANYMESHER_FHS_NO_CONTRACT _Pragma("clang fp contract(off)")
#else
#define ANYMESHER_FHS_NO_CONTRACT
#endif

constexpr double kEps = 2.220446049250313e-16;  // np.finfo(np.float64).eps == 2**-52
inline const double kOrientCap = std::ldexp(1.0, 400);
inline const double kOrientFloor = std::ldexp(1.0, -800);
inline const double kIncircleCap = std::ldexp(1.0, 200);
inline const double kIncircleFloor = std::ldexp(1.0, -500);

// ---------------------------------------------------------------------------------------
// Fixed-capacity signed integers (exact fallback).  Every finite binary64 is m * 2**e with
// |m| < 2**53 and -1126 <= e <= 971, so over the common denominator 2**min(e) a coordinate
// has at most 2150 bits, a difference 2151, and the degree-four incircle determinant at most
// 4 * 2151 + 4 bits: 270 32-bit limbs.
constexpr int kLimbs = 288;

struct Big {
    int sign = 0;  // -1, 0, +1
    int n = 0;     // used limbs of the magnitude (n == 0 <=> zero)
    uint32_t d[kLimbs];
};

inline void big_trim(Big& r) {
    while (r.n > 0 && r.d[r.n - 1] == 0) --r.n;
    if (r.n == 0) r.sign = 0;
}

inline bool big_from_shifted(Big& r, uint64_t magnitude, int negative, int shift) {
    r.sign = 0;
    r.n = 0;
    if (magnitude == 0) return true;
    const int word = shift / 32, bit = shift % 32;
    if (word + 3 > kLimbs) return false;
    for (int i = 0; i < word; ++i) r.d[i] = 0;
    const uint64_t low = magnitude << bit;
    const uint64_t high = bit == 0 ? 0 : (magnitude >> (64 - bit));
    r.d[word] = static_cast<uint32_t>(low);
    r.d[word + 1] = static_cast<uint32_t>(low >> 32);
    r.d[word + 2] = static_cast<uint32_t>(high);
    r.n = word + 3;
    r.sign = negative ? -1 : 1;
    big_trim(r);
    return true;
}

inline int big_cmp_mag(const Big& a, const Big& b) {
    if (a.n != b.n) return a.n < b.n ? -1 : 1;
    for (int i = a.n - 1; i >= 0; --i) {
        if (a.d[i] != b.d[i]) return a.d[i] < b.d[i] ? -1 : 1;
    }
    return 0;
}

// r = |a| + |b|
inline bool big_add_mag(Big& r, const Big& a, const Big& b) {
    const int n = std::max(a.n, b.n);
    if (n + 1 > kLimbs) return false;
    uint64_t carry = 0;
    for (int i = 0; i < n; ++i) {
        const uint64_t s = static_cast<uint64_t>(i < a.n ? a.d[i] : 0) + (i < b.n ? b.d[i] : 0) + carry;
        r.d[i] = static_cast<uint32_t>(s);
        carry = s >> 32;
    }
    r.d[n] = static_cast<uint32_t>(carry);
    r.n = n + 1;
    return true;
}

// r = |a| - |b|, requires |a| >= |b|
inline void big_sub_mag(Big& r, const Big& a, const Big& b) {
    int64_t borrow = 0;
    for (int i = 0; i < a.n; ++i) {
        int64_t s = static_cast<int64_t>(a.d[i]) - (i < b.n ? b.d[i] : 0) - borrow;
        borrow = s < 0 ? 1 : 0;
        if (s < 0) s += (static_cast<int64_t>(1) << 32);
        r.d[i] = static_cast<uint32_t>(s);
    }
    r.n = a.n;
}

// r = a + sb * b (sb = +1 or -1); r must not alias a or b
inline bool big_add(Big& r, const Big& a, const Big& b, int sb) {
    const int bs = b.sign * sb;
    if (b.sign == 0) {
        r.sign = a.sign; r.n = a.n; std::memcpy(r.d, a.d, sizeof(uint32_t) * a.n);
        return true;
    }
    if (a.sign == 0) {
        r.sign = bs; r.n = b.n; std::memcpy(r.d, b.d, sizeof(uint32_t) * b.n);
        return true;
    }
    if (a.sign == bs) {
        if (!big_add_mag(r, a, b)) return false;
        r.sign = a.sign;
    } else {
        const int c = big_cmp_mag(a, b);
        if (c == 0) { r.sign = 0; r.n = 0; return true; }
        if (c > 0) { big_sub_mag(r, a, b); r.sign = a.sign; }
        else { big_sub_mag(r, b, a); r.sign = bs; }
    }
    big_trim(r);
    return true;
}

// r = a * b; r must not alias a or b
inline bool big_mul(Big& r, const Big& a, const Big& b) {
    if (a.sign == 0 || b.sign == 0) { r.sign = 0; r.n = 0; return true; }
    const int n = a.n + b.n;
    if (n > kLimbs) return false;
    for (int i = 0; i < n; ++i) r.d[i] = 0;
    for (int i = 0; i < a.n; ++i) {
        uint64_t carry = 0;
        const uint64_t ai = a.d[i];
        for (int j = 0; j < b.n; ++j) {
            const uint64_t t = ai * b.d[j] + r.d[i + j] + carry;
            r.d[i + j] = static_cast<uint32_t>(t);
            carry = t >> 32;
        }
        int k = i + b.n;
        while (carry != 0) {
            const uint64_t t = static_cast<uint64_t>(r.d[k]) + carry;
            r.d[k] = static_cast<uint32_t>(t);
            carry = t >> 32;
            ++k;
        }
    }
    r.n = n;
    r.sign = a.sign * b.sign;
    big_trim(r);
    return true;
}

struct Decomposed {
    uint64_t m = 0;
    int negative = 0;
    int e = 0;
};

inline Decomposed decompose(double v) {
    Decomposed out;
    if (v == 0.0) return out;
    int k = 0;
    const double f = std::frexp(v, &k);
    const double scaled = std::ldexp(std::fabs(f), 53);
    out.m = static_cast<uint64_t>(scaled);
    out.negative = v < 0.0;
    out.e = k - 53;
    return out;
}

// Integers over the common denominator 2**min(e); false only on an (impossible) capacity overflow.
template <size_t N>
inline bool to_common(const std::array<double, N>& values, std::array<Big, N>& out) {
    std::array<Decomposed, N> parts;
    bool any = false;
    int emin = 0;
    for (size_t i = 0; i < N; ++i) {
        parts[i] = decompose(values[i]);
        if (parts[i].m != 0) {
            emin = any ? std::min(emin, parts[i].e) : parts[i].e;
            any = true;
        }
    }
    for (size_t i = 0; i < N; ++i) {
        if (!big_from_shifted(out[i], parts[i].m, parts[i].negative, parts[i].m ? parts[i].e - emin : 0)) {
            return false;
        }
    }
    return true;
}

struct CapacityError {};

inline void need(bool ok) {
    if (!ok) throw CapacityError();
}

// Exact sign of (fx - tx) * (sy - ty) - (fy - ty) * (sx - tx).
inline int exact_orient_sign(double fx, double fy, double sx, double sy, double tx, double ty) {
    std::array<double, 6> values{fx, fy, sx, sy, tx, ty};
    std::array<Big, 6> v;
    need(to_common(values, v));
    Big ax, ay, bx, by, left, right, det;
    need(big_add(ax, v[0], v[4], -1));
    need(big_add(ay, v[1], v[5], -1));
    need(big_add(bx, v[2], v[4], -1));
    need(big_add(by, v[3], v[5], -1));
    need(big_mul(left, ax, by));
    need(big_mul(right, ay, bx));
    need(big_add(det, left, right, -1));
    return det.sign;
}

// The sign anymesher.triangulation.orient2d returns, for finite operands.
inline int orient_sign(double fx, double fy, double sx, double sy, double tx, double ty) {
    ANYMESHER_FHS_NO_CONTRACT
    const double ax = fx - tx;
    const double ay = fy - ty;
    const double bx = sx - tx;
    const double by = sy - ty;
    const double left = ax * by;
    const double right = ay * bx;
    const double determinant = left - right;
    const double magnitude = std::fabs(left) + std::fabs(right);
    const double error = 8.0 * kEps * magnitude;
    double largest = std::fabs(ax);
    if (std::fabs(ay) > largest) largest = std::fabs(ay);
    if (std::fabs(bx) > largest) largest = std::fabs(bx);
    if (std::fabs(by) > largest) largest = std::fabs(by);
    if (std::fabs(determinant) > error && magnitude >= kOrientFloor && largest <= kOrientCap) {
        return determinant > 0.0 ? 1 : (determinant < 0.0 ? -1 : 0);
    }
    return exact_orient_sign(fx, fy, sx, sy, tx, ty);
}

// CPython's math.fsum for finite terms whose partial sums stay finite (the caller's terms are
// bounded by 2**803).  Correctly rounded; the same algorithm and operations as mathmodule.c.
inline double fsum_finite(const double* terms, int count) {
    ANYMESHER_FHS_NO_CONTRACT
    double p[8];
    int n = 0;
    for (int k = 0; k < count; ++k) {
        double x = terms[k];
        int i = 0;
        for (int j = 0; j < n; ++j) {
            double y = p[j];
            if (std::fabs(x) < std::fabs(y)) {
                const double t = x; x = y; y = t;
            }
            const double hi = x + y;
            const double lo = y - (hi - x);
            if (lo != 0.0) p[i++] = lo;
            x = hi;
        }
        n = i;
        if (x != 0.0) p[n++] = x;
    }
    double hi = 0.0;
    if (n > 0) {
        double lo = 0.0;
        hi = p[--n];
        while (n > 0) {
            const double x = hi;
            const double y = p[--n];
            hi = x + y;
            const double yr = hi - x;
            lo = y - yr;
            if (lo != 0.0) break;
        }
        if (n > 0 && ((lo < 0.0 && p[n - 1] < 0.0) || (lo > 0.0 && p[n - 1] > 0.0))) {
            const double y = lo * 2.0;
            const double x = hi + y;
            const double yr = x - hi;
            if (y == yr) hi = x;
        }
    }
    return hi;
}

inline int exact_incircle_sign(const std::array<double, 8>& values) {
    std::array<Big, 8> v;
    need(to_common(values, v));
    Big dax, day, dbx, dby, dcx, dcy;
    need(big_add(dax, v[0], v[6], -1));
    need(big_add(day, v[1], v[7], -1));
    need(big_add(dbx, v[2], v[6], -1));
    need(big_add(dby, v[3], v[7], -1));
    need(big_add(dcx, v[4], v[6], -1));
    need(big_add(dcy, v[5], v[7], -1));
    Big s1, s2, da, db, dc, c1, c2, cross_a, cross_b, cross_c, ta, tb, tc, sum1, total;
    need(big_mul(s1, dax, dax)); need(big_mul(s2, day, day)); need(big_add(da, s1, s2, 1));
    need(big_mul(s1, dbx, dbx)); need(big_mul(s2, dby, dby)); need(big_add(db, s1, s2, 1));
    need(big_mul(s1, dcx, dcx)); need(big_mul(s2, dcy, dcy)); need(big_add(dc, s1, s2, 1));
    need(big_mul(c1, dbx, dcy)); need(big_mul(c2, dby, dcx)); need(big_add(cross_a, c1, c2, -1));
    need(big_mul(c1, dax, dcy)); need(big_mul(c2, day, dcx)); need(big_add(cross_b, c1, c2, -1));
    need(big_mul(c1, dax, dby)); need(big_mul(c2, day, dbx)); need(big_add(cross_c, c1, c2, -1));
    need(big_mul(ta, da, cross_a));
    need(big_mul(tb, db, cross_b));
    need(big_mul(tc, dc, cross_c));
    need(big_add(sum1, ta, tb, -1));
    need(big_add(total, sum1, tc, 1));
    return total.sign;
}

// The sign anymesher.triangulation.incircle(first, second, third, point) returns, for finite
// operands (positive for a point inside the circle of a counter-clockwise triangle).
inline int incircle_sign(double fx, double fy, double sx, double sy, double tx, double ty, double px, double py) {
    ANYMESHER_FHS_NO_CONTRACT
    const double ax = fx - px, ay = fy - py;
    const double bx = sx - px, by = sy - py;
    const double cx = tx - px, cy = ty - py;
    double largest = std::fabs(ax);
    for (double value : {ay, bx, by, cx, cy}) {
        if (std::fabs(value) > largest) largest = std::fabs(value);
    }
    if (largest <= kIncircleCap) {
        const double alift = ax * ax + ay * ay;
        const double blift = bx * bx + by * by;
        const double clift = cx * cx + cy * cy;
        const double terms[3] = {
            alift * (bx * cy - by * cx),
            -blift * (ax * cy - ay * cx),
            clift * (ax * by - ay * bx),
        };
        const double determinant = fsum_finite(terms, 3);
        const double scale = alift * (std::fabs(bx * cy) + std::fabs(by * cx))
                             + blift * (std::fabs(ax * cy) + std::fabs(ay * cx))
                             + clift * (std::fabs(ax * by) + std::fabs(ay * bx));
        if (scale >= kIncircleFloor && std::fabs(determinant) > 32.0 * kEps * scale) {
            const int s = determinant > 0.0 ? 1 : (determinant < 0.0 ? -1 : 0);
            return orient_sign(fx, fy, sx, sy, tx, ty) < 0 ? -s : s;
        }
    }
    const int s = exact_incircle_sign({fx, fy, sx, sy, tx, ty, px, py});
    return orient_sign(fx, fy, sx, sy, tx, ty) < 0 ? -s : s;
}

#undef ANYMESHER_FHS_NO_CONTRACT
}  // namespace anymesher_fhs

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
