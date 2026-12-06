#pragma once

#include <cmath>
#include <cstddef>
#include <immintrin.h>
#include <omp.h>

namespace optforge::detail {

inline void adam_step_avx2(
    float* x,
    const float* grad,
    float* m,
    float* v,
    std::size_t n,
    float beta1,
    float beta2,
    float step_size,
    float inv_v_corr,
    float epsilon
) noexcept {
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;

    const __m256 v_b1 = _mm256_set1_ps(beta1);
    const __m256 v_b2 = _mm256_set1_ps(beta2);
    const __m256 v_one_minus_b1 = _mm256_set1_ps(one_minus_b1);
    const __m256 v_one_minus_b2 = _mm256_set1_ps(one_minus_b2);
    const __m256 v_step = _mm256_set1_ps(step_size);
    const __m256 v_inv_v_corr = _mm256_set1_ps(inv_v_corr);
    const __m256 v_eps = _mm256_set1_ps(epsilon);

    const std::ptrdiff_t vec_end = static_cast<std::ptrdiff_t>(n - (n % 8));

    #pragma omp parallel for
    for (std::ptrdiff_t i = 0; i < vec_end; i += 8) {
        const __m256 g = _mm256_loadu_ps(grad + i);
        __m256 mi = _mm256_loadu_ps(m + i);
        __m256 vi = _mm256_loadu_ps(v + i);
        __m256 xi = _mm256_loadu_ps(x + i);

        mi = _mm256_fmadd_ps(v_b1, mi, _mm256_mul_ps(v_one_minus_b1, g));
        __m256 g2 = _mm256_mul_ps(g, g);
        vi = _mm256_fmadd_ps(v_b2, vi, _mm256_mul_ps(v_one_minus_b2, g2));
        __m256 denom = _mm256_add_ps(_mm256_sqrt_ps(_mm256_mul_ps(vi, v_inv_v_corr)), v_eps);
        xi = _mm256_sub_ps(xi, _mm256_div_ps(_mm256_mul_ps(v_step, mi), denom));

        _mm256_storeu_ps(m + i, mi);
        _mm256_storeu_ps(v + i, vi);
        _mm256_storeu_ps(x + i, xi);
}

    for (std::size_t i = static_cast<std::size_t>(vec_end); i < n; ++i) {
        v[i] = beta2 * v[i] + (1 - beta2) * grad[i] * grad[i];
        m[i] = beta1 * m[i] + (1 - beta1) * grad[i];
        x[i] -= step_size * m[i] / (std::sqrt(v[i] * inv_v_corr) + epsilon);
    }
}

} // namespace optforge::detail