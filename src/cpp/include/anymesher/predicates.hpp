#pragma once

#include <anymesher/ieee.hpp>

namespace anymesher {

inline long double orient2d_value(
    long double ax,
    long double ay,
    long double bx,
    long double by,
    long double cx,
    long double cy) {
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

inline long double incircle_value(
    long double ax,
    long double ay,
    long double bx,
    long double by,
    long double cx,
    long double cy,
    long double dx,
    long double dy) {
    const long double adx = ax - dx;
    const long double ady = ay - dy;
    const long double bdx = bx - dx;
    const long double bdy = by - dy;
    const long double cdx = cx - dx;
    const long double cdy = cy - dy;
    const long double abdet = adx * bdy - bdx * ady;
    const long double bcdet = bdx * cdy - cdx * bdy;
    const long double cadet = cdx * ady - adx * cdy;
    const long double alift = adx * adx + ady * ady;
    const long double blift = bdx * bdx + bdy * bdy;
    const long double clift = cdx * cdx + cdy * cdy;
    return alift * bcdet + blift * cadet + clift * abdet;
}

}  // namespace anymesher
