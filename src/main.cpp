#include <stddef.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include <stdexcept>
#include <chrono>
#include <random>
#include <vector>
#include <algorithm>
#include <numeric>
#include <limits>
#include <immintrin.h>
#include <dnnl.h>
using namespace std;

template<typename T>
T max_abs(const T *data, size_t n) {
    if (n == 0) {
        return T(0); // En cas de tableau vide, retourner 0.
    }
    T max = fabs(data[0]);
    for (size_t i = 1; i < n; ++i) {
        T abs_value = fabs(data[i]);
        if (abs_value > max) {
            max = abs_value;
        }
    }
    return max;
}

template<typename Q, typename T>
T quant_scale(const T *data, size_t n) {
    T max_value = max_abs(data, n);
    if (max_value == T(0)) {
        return T(1);
    }
    return max_value / static_cast<T>(std::numeric_limits<Q>::max()); // Échelle pour quantification
}

template<typename Q, typename T>
Q quantize_scalar(T x, T scale) {
    T bound = static_cast<T>(std::numeric_limits<Q>::max());
    T q = round(x / scale);
    q = std::clamp(q, -bound, bound);
    return static_cast<Q>(q);
}

template<typename Q, typename T>
void quantize_array(
    const T *input,
    Q *output,
    size_t n,
    T scale
){
    for (size_t i = 0; i < n; i++) {
        output[i] = quantize_scalar<Q>(input[i], scale);
    }
}

template<typename Q, typename T>
void dequantize_array(
    const Q *input,
    T *output,
    size_t n,
    T scale
){
    for (size_t i = 0; i < n; i++) {
        output[i] = static_cast<T>(input[i]) * scale;
    }
}

typedef struct {
    long double max_error;
    long double mse;
    long double relative_error;
} ErrorMetrics;

template<typename T, typename U>
ErrorMetrics compute_errors(
    const T *original,
    const U *reconstructed,
    size_t n
){
    ErrorMetrics metrics = {0.0f, 0.0, 0.0};
    if (n == 0) {
        return metrics;
    }
    long double diff = (long double)original[0] - reconstructed[0];
    long double mse_error = diff * diff;
    long double norme = (long double)original[0] * original[0];
    long double max_error = fabsl(diff);
    for (size_t i = 1; i < n; ++i) {
        long double diff = (long double)original[i] - reconstructed[i];
        mse_error += diff * diff;
        norme += (long double)original[i] * original[i];
        if (fabsl(diff) > max_error) {
            max_error = fabsl(diff);
        }
    }
    metrics.max_error = max_error;
    metrics.mse = mse_error / n;
    if (norme == 0.0) {
        metrics.relative_error = (mse_error == 0.0) ? 0.0 : INFINITY;
    } else {
        metrics.relative_error = sqrt(mse_error / norme);
    }
    return metrics;
}

template <typename T>
struct Matrix {
    size_t rows;
    size_t cols;
    T *data;

    Matrix(size_t rows, size_t cols) : rows(rows), cols(cols), data(nullptr) {
        data = new T[rows * cols]{};
    }
    ~Matrix() {
        delete[] data;
    }
    Matrix(const Matrix&) = delete;
    Matrix& operator=(const Matrix&) = delete;
    Matrix(Matrix&& other) noexcept
        : rows(other.rows), cols(other.cols), data(other.data) {
        other.rows = 0;
        other.cols = 0;
        other.data = nullptr;
    }
    T& operator()(size_t i, size_t j) {
        return data[i * cols + j];
    }
    const T& operator()(size_t i, size_t j) const {
        return data[i * cols + j];
    }
    void print() const {
        for (size_t i = 0; i < rows; ++i) {
            printf("[ ");
            for (size_t j = 0; j < cols; ++j) {
                printf("%.20Lf ", static_cast<long double>(data[i * cols + j]));
            }
            printf("]\n");
        }
    }
};

Matrix<float> create_vandermonde_matrix(vector<float> &vec) {
    size_t n = vec.size();
    Matrix<float> mat(n, n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            mat(i, j) = powf(vec[i], (float)j);
        }
    }
    return mat;
}

template<typename T, typename Q>
struct QMatrix {
    Matrix<Q> mat;
    T scale;
    QMatrix(size_t rows, size_t cols, T scale)
        : mat(rows, cols), scale(scale) {}
};

template<typename Q, typename T>
QMatrix<T, Q> quantize_matrix(const Matrix<T> &input) {
    size_t rows = input.rows;
    size_t cols = input.cols;
    T scale = quant_scale<Q>(input.data, rows * cols);
    QMatrix<T, Q> qmat(rows, cols, scale);
    quantize_array(input.data, qmat.mat.data, rows * cols, scale);
    return qmat;
}

template<typename T, typename Q>
Matrix<T> dequantize_matrix(const QMatrix<T, Q> &qmat) {
    size_t rows = qmat.mat.rows;
    size_t cols = qmat.mat.cols;
    Matrix<T> mat(rows, cols);
    dequantize_array(qmat.mat.data, mat.data, rows * cols, qmat.scale);
    return mat;
}

template<typename T, typename Acc>
Matrix<Acc> matmul(
    const Matrix<T>& A,
    const Matrix<T>& B
) {
    if (A.cols != B.rows) {
        throw invalid_argument("⛔ Matrix dimensions do not match for multiplication.");
    }
    Matrix<Acc> C(A.rows, B.cols);
    for (size_t i = 0; i < A.rows; ++i) {
        for (size_t j = 0; j < B.cols; ++j) {
            Acc sum = 0;
            for (size_t k = 0; k < A.cols; ++k) {
                sum += static_cast<Acc>(A(i, k)) * static_cast<Acc>(B(k, j));
            }
            C(i, j) = sum;
        }
    }
    return C;
}

template<typename T, typename Acc>
Matrix<Acc> matmul_ikj(
    const Matrix<T>& A,
    const Matrix<T>& B
) {
    if (A.cols != B.rows) {
        throw invalid_argument("⛔ Matrix dimensions do not match for multiplication.");
    }
    Matrix<Acc> C(A.rows, B.cols);
    for (size_t i = 0; i < A.rows; ++i) {
        for (size_t k = 0; k < A.cols; ++k) {
            Acc a_ik = static_cast<Acc>(A(i, k));
            for (size_t j = 0; j < B.cols; ++j) {
                C(i, j) += a_ik * static_cast<Acc>(B(k, j));
            }
        }
    }
    return C;
}

Matrix<float> matmul_gemm(
    const Matrix<float>& A,
    const Matrix<float>& B
) {
    if (A.cols != B.rows) {
        throw invalid_argument("Invalid dimensions.");
    }

    Matrix<float> C(A.rows, B.cols);

    // Calcul le produit uAB + vC avec u=1.0 et v=0.0
    auto status = dnnl_sgemm(
        'N', 'N', // Pas de transposition pour A et B
        A.rows, B.cols, A.cols,
        1.0f,
        A.data, A.cols,
        B.data, B.cols,
        0.0f,
        C.data, C.cols
    );

    if (status != dnnl_success) {
        throw runtime_error("GEMM failed.");
    }

    return C;
}

Matrix<int32_t> matmul_gemm_int8(
    const Matrix<int8_t>& A,
    const Matrix<int8_t>& B
) {
    if (A.cols != B.rows) {
        throw invalid_argument("Invalid dimensions.");
    }

    Matrix<int32_t> C(A.rows, B.cols);

    const int32_t offset = 0;

    // Calcul le produit uAB + vC avec u=1.0 et v=0.0
    auto status = dnnl_gemm_s8s8s32(
        'N', 'N', 'F',
        A.rows, B.cols, A.cols,
        1.0f,
        A.data, A.cols, 0,
        B.data, B.cols, 0,
        0.0f,
        C.data, C.cols, &offset
    );

    if (status != dnnl_success) {
        throw runtime_error("INT8 GEMM failed.");
    }

    return C;
}

/* Remarque : INT8 vaut 127 au max et 2^31-1 pour un INT32, le coef maximal d'un produit de matrice quantifiée est n*127^2.
    On peut donc multiplier des matrices de taille n < 2^31/(127^2) = 133169. On est donc très loin d'avoir un overflow sur un int32_t.
*/
template<typename Acc, typename T, typename Q, typename Mul>
Matrix<T> quantized_matmul(
    const QMatrix<T, Q>& QA,
    const QMatrix<T, Q>& QB,
    Mul mul
) {
    Matrix<Acc> S = mul(QA.mat, QB.mat); // Cette matrice n'est PAS la quantifiée du produit !
    Matrix<T> C(S.rows, S.cols);
    T scale = QA.scale * QB.scale;
    for (size_t i = 0; i < S.rows; ++i) {
        for (size_t j = 0; j < S.cols; ++j) {
            C(i, j) = S(i, j) * scale;
        }
    }
    return C;
}

template<typename T>
Matrix<T> unif_random_matrix(
    size_t rows,
    size_t cols,
    T min,
    T max,
    std::mt19937& rng
) {
    Matrix<T> mat(rows, cols);
    std::uniform_real_distribution<T> dist(min, max);
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            mat(i, j) = dist(rng);
        }
    }
    return mat;
}

template<typename T>
Matrix<T> gaussian_random_matrix(
    size_t rows,
    size_t cols,
    T mean,
    T stddev,
    std::mt19937& rng
) {
    Matrix<T> mat(rows, cols);
    std::normal_distribution<T> dist(mean, stddev);
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            mat(i, j) = dist(rng);
        }
    }
    return mat;
}

template<typename To, typename From>
Matrix<To> cast_matrix(const Matrix<From>& input) {
    Matrix<To> output(input.rows, input.cols);
    for (size_t i = 0; i < input.rows; ++i) {
        for (size_t j = 0; j < input.cols; ++j) {
            output(i, j) = static_cast<To>(input(i, j));
        }
    }
    return output;
}

struct BenchmarkResult {
    double min_ms;
    double max_ms;
    double mean_ms;
    double median_ms;
    double stddev_ms;
    long double checksum;
    void print() const {
        printf("Benchmark Results:\n");
        printf("  Min Time: %.6f ms\n", min_ms);
        printf("  Max Time: %.6f ms\n", max_ms);
        printf("  Mean Time: %.6f ms\n", mean_ms);
        printf("  Median Time: %.6f ms\n", median_ms);
        printf("  Stddev Time: %.6f ms\n", stddev_ms);
        printf("  Checksum: %.6Lf\n", checksum);
    }
};

struct QuantBenchmarkResult {
    BenchmarkResult kernel;
    BenchmarkResult full;
};

template<typename Func>
BenchmarkResult benchmark(
    Func operation,
    size_t repeats = 11,
    size_t warmup = 1
) {
    std::vector<double> times;
    long double checksum = 0.0;
    if (repeats < 1) {
        throw std::invalid_argument("Number of repeats must be at least 1.");
    }
    times.reserve(repeats);
    for (size_t i = 0; i < repeats + warmup; ++i) {
        auto start = std::chrono::steady_clock::now();
        auto result = operation();
        auto end = std::chrono::steady_clock::now();
        if (i >= warmup) {
            std::chrono::duration<double, std::milli> elapsed = end - start;
            times.push_back(elapsed.count());
            checksum += std::accumulate(result.data, result.data + result.rows * result.cols, 0.0L);
        }
    }
    std::sort(times.begin(), times.end());
    BenchmarkResult result;
    result.min_ms = times.front();
    result.max_ms = times.back();
    result.mean_ms = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
    result.median_ms = (times.size() % 2 == 0)
        ? (times[times.size() / 2 - 1] + times[times.size() / 2]) / 2.0
        : times[times.size() / 2];
    double sum_sq_diff = 0.0;
    for (double t : times) {
        sum_sq_diff += (t - result.mean_ms) * (t - result.mean_ms);
    }
    result.stddev_ms = std::sqrt(sum_sq_diff / times.size());
    result.checksum = checksum;
    return result;
}

template<typename Q, typename Acc, typename T, typename Mul>
QuantBenchmarkResult benchmark_quantization(
    const Matrix<T>& A,
    const Matrix<T>& B,
    const Matrix<T>& AB,
    Mul mul
) {
    auto QA = quantize_matrix<Q>(A);
    auto QB = quantize_matrix<Q>(B);
    auto QAB = quantized_matmul<Acc>(QA, QB, mul);
    auto err = compute_errors(AB.data, QAB.data, AB.rows * AB.cols);
    printf("Error metrics for quantized matrix multiplication:\n");
    printf("  Max Error: %.15Lf\n", err.max_error);
    printf("  MSE: %.15Lf\n", err.mse);
    printf("  Relative Error: %.15Lf\n", err.relative_error);

    // === BENCHMARKS ===
    printf("\nQuantization de A\n");
    benchmark([&]() {
        return quantize_matrix<Q>(A).mat;
    }).print();

    printf("\nQuantization de B\n");
    benchmark([&]() {
        return quantize_matrix<Q>(B).mat;
    }).print();

    printf("\nInter GEMM only:\n");
    auto stats_kernel = benchmark([&]() {
        return mul(QA.mat, QB.mat);
    });
    stats_kernel.print();

    auto S = mul(QA.mat, QB.mat);
    T scale = QA.scale * QB.scale;
    printf("\nDequantization:\n");
    benchmark([&]() {
        Matrix<T> C(S.rows, S.cols);
        dequantize_array(S.data, C.data, S.rows * S.cols, scale);
        return C;
    }).print();

    // === ANCIEN BENCHMARK ===

    auto stats = benchmark([&]() {
        auto QA = quantize_matrix<Q>(A);
        auto QB = quantize_matrix<Q>(B);
        return quantized_matmul<Acc>(QA, QB, mul);
    });
    stats.print();
    return {stats_kernel, stats};
}

template<typename T, typename Mul, typename Mul8, typename Mul16>
void benchmark_precision(
    const Matrix<T>& A,
    const Matrix<T>& B,
    const char* name,
    Mul mul,
    Mul8 mul8,
    Mul16 mul16
) {
    auto AB = matmul_ikj<T, T>(A, B);
    printf("\n=== %s ===\n", name);
    printf("\nDirect multiplication:\n");
    auto stats_direct = benchmark([&]() {
        return mul(A, B);
    });
    stats_direct.print();
    printf("\nINT8 / INT32 Quantized multiplication:\n");
    auto stats_q8 = benchmark_quantization<int8_t, int32_t>(A, B, AB, mul8);
    printf("\nINT16 / INT64 Quantized multiplication:\n");
    auto stats_q16 = benchmark_quantization<int16_t, int64_t>(A, B, AB, mul16);
    printf("INT8 Kernel Speedup: %.2fx\n", stats_direct.median_ms / stats_q8.kernel.median_ms);
    printf("INT8 Full Speedup: %.2fx\n", stats_direct.median_ms / stats_q8.full.median_ms);
    printf("INT16 Kernel Speedup: %.2fx\n", stats_direct.median_ms / stats_q16.kernel.median_ms);
    printf("INT16 Full Speedup: %.2fx\n", stats_direct.median_ms / stats_q16.full.median_ms);
}

int main(void) {
    //std::random_device rd;
    //auto seed = rd();
    auto seed = 42; // Graine fixe pour la reproductibilité
    std::mt19937 rng(42);
    printf("Random seed: %u\n", seed);
    constexpr size_t rows = 512;
    constexpr size_t cols = 512;
    auto A80 = gaussian_random_matrix<long double>(rows, cols, 0.0f, 1.0f, rng);
    auto B80 = gaussian_random_matrix<long double>(cols, rows, 0.0f, 1.0f, rng);
    auto A64 = cast_matrix<double>(A80);
    auto B64 = cast_matrix<double>(B80);
    auto A32 = cast_matrix<float>(A80);
    auto B32 = cast_matrix<float>(B80);

    // Precision benchmarking
    benchmark_precision(
        A32, B32, "FP32 - Simple",
        matmul_ikj<float, float>,
        matmul_ikj<int8_t, int32_t>,
        matmul_ikj<int16_t, int64_t>
    );
    benchmark_precision(
        A64, B64, "FP64 - Simple",
        matmul_ikj<double, double>,
        matmul_ikj<int8_t, int32_t>,
        matmul_ikj<int16_t, int64_t>
    );
    benchmark_precision(
        A80, B80, "FP80 - Simple",
        matmul_ikj<long double, long double>,
        matmul_ikj<int8_t, int32_t>,
        matmul_ikj<int16_t, int64_t>
    );
    benchmark_precision(
        A32, B32, "FP32 - oneDNN",
        matmul_gemm,
        matmul_gemm_int8,
        matmul_ikj<int16_t, int64_t>
    );

    // Multiplication comparison
    auto AB80 = matmul_ikj<long double, long double>(A80, B80);
    auto AB64 = matmul_ikj<double, double>(A64, B64);
    auto AB32 = matmul_ikj<float, float>(A32, B32);
    auto err32 = compute_errors(AB80.data, AB32.data, AB80.rows * AB80.cols);
    auto err64 = compute_errors(AB80.data, AB64.data, AB80.rows * AB80.cols);
    printf("\n=== Precision Comparison ===\n");
    printf("FP32 relative error: %.20Lf\n", err32.relative_error);
    printf("FP64 relative error: %.20Lf\n", err64.relative_error);

    return 0;
}