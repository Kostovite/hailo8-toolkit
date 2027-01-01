// num.hpp: the numerical tools the fits need (products, Cholesky, interpolation, sums); same results as NumPy up to the last bits
#pragma once
#include "common.hpp"

namespace oq {

double psum(const double* v, i64 n);                       // pairwise sum
inline double psum(const Vec& v) { return psum(v.data(), i64(v.size())); }
inline double mean(const Vec& v) { return psum(v) / double(v.size()); }
Vec linspace(double a, double b, i64 n);
double interp(double x, const Vec& X, const Vec& Y);        // X rising; constant outside
i64 lower(const Vec& v, double x);                          // number of values below x
Mat tmul(const Mat& A, const Mat& B, bool same = false);    // A^T B; same: A is B
Mat mul(const Mat& A, const Mat& B);                        // A B
void cholesky(Mat& A);                                      // A = L L^T, the lower half becomes L
void solve(Mat A, Mat& B);                                  // B := A^-1 B, A positive definite
Mat refine(const Mat& W, const Mat& C, double top, double damp);  // second-order rounding, see rounding.py

}  // namespace oq
