#include "num.hpp"

namespace oq {
namespace {
constexpr i64 V = 4;
using v4 = double __attribute__((vector_size(32), aligned(8), may_alias));
inline v4 load(const double* p) { return *reinterpret_cast<const v4*>(p); }
inline double hsum(v4 a) { return (a[0] + a[1]) + (a[2] + a[3]); }

// c[0 .. 3][0 .. 2] += a[i] . b[j] over n values
void dots(const double* const* a, const double* const* b, i64 n, double c[4][3]) {
    v4 s[4][3] = {};
    i64 k = 0;
    for (; k + V <= n; k += V)
        for (int i = 0; i < 4; i++) {
            const v4 x = load(a[i] + k);
            for (int j = 0; j < 3; j++) s[i][j] += x * load(b[j] + k);
        }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 3; j++) {
            c[i][j] += hsum(s[i][j]);
            for (i64 q = k; q < n; q++) c[i][j] += a[i][q] * b[j][q];
        }
}

// C[i, j] += sign * rows A[i] . rows B[j], i in [i0, i1), j in [0, nb(i)); tri: only j <= i
void rowdots(const double* A, i64 la, i64 ra, const double* B, i64 lb, i64 rb, i64 n, double* C, i64 lc, double sign, bool tri) {
    constexpr i64 N = 512;
#pragma omp parallel for schedule(dynamic, 1)
    for (i64 i0 = 0; i0 < ra; i0 += 32)
        for (i64 k = 0; k < n; k += N) {
            const i64 m = std::min(N, n - k), i1 = std::min(i0 + 32, ra);
            for (i64 j0 = 0; j0 < rb; j0 += 48)
                for (i64 i = i0; i < i1; i += 4)
                    for (i64 j = j0; j < std::min(j0 + 48, rb); j += 3) {
                        if (tri && j > i + 3) break;
                        const double *a[4], *b[3];
                        for (i64 u = 0; u < 4; u++) a[u] = A + std::min(i + u, i1 - 1) * la + k;
                        for (i64 u = 0; u < 3; u++) b[u] = B + std::min(j + u, rb - 1) * lb + k;
                        double c[4][3] = {};
                        dots(a, b, m, c);
                        for (i64 u = 0; u < std::min<i64>(4, i1 - i); u++)
                            for (i64 v = 0; v < std::min<i64>(3, rb - j); v++) C[(i + u) * lc + j + v] += sign * c[u][v];
                    }
        }
}

Mat turn(const Mat& A) {
    Mat B(A.c, A.r);
#pragma omp parallel for schedule(static)
    for (i64 j0 = 0; j0 < A.c; j0 += 32)
        for (i64 i = 0; i < A.r; i++)
            for (i64 j = j0; j < std::min(j0 + 32, A.c); j++) B[j][i] = A[i][j];
    return B;
}
}  // namespace

double psum(const double* v, i64 n) {
    if (n < 8) { double s = 0; for (i64 i = 0; i < n; i++) s += v[i]; return s; }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++) r[j] = v[j];
        i64 i = 8;
        for (; i + 8 <= n; i += 8) for (int j = 0; j < 8; j++) r[j] += v[i + j];
        double s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) s += v[i];
        return s;
    }
    i64 h = n / 2;
    h -= h % 8;
    return psum(v, h) + psum(v + h, n - h);
}

Vec linspace(double a, double b, i64 n) {
    Vec o(static_cast<size_t>(n));
    const double st = (b - a) / double(n - 1);
    for (i64 i = 0; i < n; i++) o[size_t(i)] = double(i) * st + a;
    o.back() = b;
    return o;
}

double interp(double x, const Vec& X, const Vec& Y) {
    if (x >= X.back()) return Y.back();
    if (x < X.front()) return Y.front();
    const size_t j = size_t(std::upper_bound(X.begin(), X.end(), x) - X.begin()) - 1;
    return (Y[j + 1] - Y[j]) / (X[j + 1] - X[j]) * (x - X[j]) + Y[j];
}

i64 lower(const Vec& v, double x) { return std::lower_bound(v.begin(), v.end(), x) - v.begin(); }

Mat tmul(const Mat& A, const Mat& B, bool same) {
    const Mat a = turn(A), b = same ? Mat() : turn(B);
    const Mat& q = same ? a : b;
    Mat C(A.c, B.c);
    rowdots(a.v.data(), a.c, a.r, q.v.data(), q.c, q.r, A.r, C.v.data(), C.c, 1, same);
    if (same) for (i64 i = 0; i < C.r; i++) for (i64 j = 0; j < i; j++) C[j][i] = C[i][j];
    return C;
}

Mat mul(const Mat& A, const Mat& B) {
    const Mat b = turn(B);
    Mat C(A.r, B.c);
    rowdots(A.v.data(), A.c, A.r, b.v.data(), b.c, b.r, A.c, C.v.data(), C.c, 1, false);
    return C;
}

void cholesky(Mat& A) {
    const i64 n = A.r, B = 48;
    for (i64 k = 0; k < n; k += B) {
        const i64 e = std::min(k + B, n);
        // block column k .. e minus what the columns before give
        if (k) {
            Mat C(n - k, e - k);
            rowdots(A[k], n, n - k, A[k], n, e - k, k, C.v.data(), C.c, 1, false);
#pragma omp parallel for schedule(static)
            for (i64 i = k; i < n; i++) for (i64 j = k; j < e; j++) A[i][j] -= C[i - k][j - k];
        }
        for (i64 j = k; j < e; j++) {
            double s = A[j][j];
            for (i64 q = k; q < j; q++) s -= A[j][q] * A[j][q];
            if (!(s > 0)) throw std::runtime_error("matrix is not positive definite");
            A[j][j] = std::sqrt(s);
            for (i64 i = j + 1; i < e; i++) {
                double t = A[i][j];
                for (i64 q = k; q < j; q++) t -= A[i][q] * A[j][q];
                A[i][j] = t / A[j][j];
            }
        }
#pragma omp parallel for schedule(static)
        for (i64 i = e; i < n; i++)
            for (i64 j = k; j < e; j++) {
                double t = A[i][j];
                for (i64 q = k; q < j; q++) t -= A[i][q] * A[j][q];
                A[i][j] = t / A[j][j];
            }
    }
}

void solve(Mat A, Mat& B) {
    cholesky(A);
    const i64 n = A.r;
    Mat X = turn(B);  // right sides as rows
    const Mat U = turn(A);
#pragma omp parallel for schedule(static)
    for (i64 r = 0; r < X.r; r++) {
        double* x = X[r];
        for (i64 i = 0; i < n; i++) {
            const double* a = A[i];
            double t = x[i];
#pragma omp simd reduction(- : t)
            for (i64 j = 0; j < i; j++) t -= a[j] * x[j];
            x[i] = t / a[i];
        }
        for (i64 i = n - 1; i >= 0; i--) {
            const double* a = U[i];
            double t = x[i];
#pragma omp simd reduction(- : t)
            for (i64 j = i + 1; j < n; j++) t -= a[j] * x[j];
            x[i] = t / a[i];
        }
    }
    B = turn(X);
}

// error of the sums = d^T H d with d = rounded - real weights.  H = U U^T (U upper): the error is a sum of squares, one per input, in which input i meets only the inputs rounded before it;
// each weight is rounded so that its own square is smallest.  The same result as the usual update with the inverse of H, without the inverse
Mat refine(const Mat& W, const Mat& C, double top, double damp) {
    const i64 d = W.r, o = W.c;
    Vec v(static_cast<size_t>(d));
    for (i64 i = 0; i < d; i++) v[size_t(i)] = C[i][i];
    const double m = std::max(mean(v), 1e-12);
    Ints order(static_cast<size_t>(d));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](i64 a, i64 b) { return v[size_t(a)] > v[size_t(b)]; });
    Mat H(d, d);  // in reversed order
#pragma omp parallel for schedule(static)
    for (i64 i = 0; i < d; i++) {
        const double* c = C[order[size_t(d - 1 - i)]];
        for (i64 j = 0; j < d; j++) H[i][j] = c[order[size_t(d - 1 - j)]];
        H[i][i] += damp * m;
    }
    cholesky(H);
    Mat F(d, d), out(d, o);  // F[i] = weights of the earlier differences for input i
#pragma omp parallel for schedule(static)
    for (i64 i = 0; i < d; i++)
        for (i64 j = 0; j < i; j++) F[i][j] = H[d - 1 - j][d - 1 - i] / H[d - 1 - i][d - 1 - i];
#pragma omp parallel for schedule(static)
    for (i64 a = 0; a < o; a += 8) {
        const i64 b = std::min(a + 8, o);
        Mat E(d, 8);
        for (i64 i = 0; i < d; i++) {
            double t[8] = {};
            const double* f = F[i];
            for (i64 j = 0; j < i; j++) { const double* e = E[j]; for (int q = 0; q < 8; q++) t[q] += f[j] * e[q]; }
            for (i64 q = a; q < b; q++) {
                const double w = W[order[size_t(i)]][q], r = clip(rint2(w - t[q - a]), -top, top);
                out[order[size_t(i)]][q] = r;
                E[i][q - a] = r - w;
            }
        }
    }
    return out;
}

}  // namespace oq
