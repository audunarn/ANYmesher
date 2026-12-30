// Self-check of the error-free transforms behind the exact predicates.
//
// two_sum / two_diff / two_product / split are exact only with separately
// rounded IEEE operations.  Contraction across statements (GCC's default
// -ffp-contract=fast on FMA targets) breaks split; value-unsafe modes
// (-ffast-math, -fassociative-math, MSVC /fp:fast) can rewrite two_sum.
// setup.py builds with -ffp-contract=off (GCC/Clang) and /fp:precise (MSVC);
// the guards below refuse to compile under an inherited unsafe mode, and
// tests plus the release wheel smoke check the probe's results against exact
// rational arithmetic.  Within-statement contraction (Clang's default "on",
// MSVC /fp:contract) is not detected by the probe: it keeps split exact.
#pragma once

#include <cfloat>

// Supported: the default GCC, Clang and MSVC floating-point semantics.
// setup.py resets the value-unsafe options after inherited flags; what it
// cannot reset is refused here, and run-time damage (for example
// flush-to-zero from a fast-math startup object) is caught by
// anymesher._exact_arithmetic_check.  Unsupported (owner decision
// 2026-11-25): inherited options that are neither reset nor detectable, for
// example Clang's -fdenormal-fp-math=positive-zero.
#if defined(__FAST_MATH__) || defined(__ASSOCIATIVE_MATH__)
#error "anymesher._native needs IEEE arithmetic: build without -ffast-math / -fassociative-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "anymesher._native needs IEEE arithmetic: build without -ffinite-math-only"
#endif
#if defined(FLT_EVAL_METHOD) && FLT_EVAL_METHOD != 0
#error "anymesher._native needs binary64 evaluation (FLT_EVAL_METHOD 0), not x87 excess precision"
#endif
#if defined(_M_FP_FAST)
#error "anymesher._native needs IEEE arithmetic: build without /fp:fast"
#endif
