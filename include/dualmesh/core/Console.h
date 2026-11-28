// SPDX-License-Identifier: LGPL-2.1-or-later
//
// The lines that the solvers print while they run, in the format of the reports of
// python/dualmesh/console.py: a section title on a line of its own, its lines indented by two
// spaces, units in the column headers, 2 significant digits for a reduction or a change and 6
// for a physical value, and notes as sentences on stdout, in the order they happen.  An input
// whose result would be wrong is refused with an InputError that gives the reason.
//
//   Newton, continuation step 2: the data at 0.5 of their values
//     iteration   residual reduction   step change   linear iterations
//             1              1.0e+00       8.9e-01                   2
//             2              5.6e-16     converged
//
//   Time steps
//     step   time [s]   step [s]   Newton   linear   residual reduction
//        1          4          4        1        1              1.1e-15
#pragma once

#include <cstdio>
#include <string>

namespace dualmesh
{
namespace console
{

/// A reduction or a change with 2 significant digits and its exponent, and an exact zero as 0,
/// as tables.printed_number writes them.
inline std::string
reduction(double value)
{
  if (value == 0.0)
    return "0";
  char text[32];
  std::snprintf(text, sizeof(text), "%.1e", value);
  return text;
}

/// A note: what the solver chose or did, on stdout.
inline void
note(const std::string & text)
{
  std::printf("note: %s\n", text.c_str());
  std::fflush(stdout);
}

/// The title and the column headers of a nonlinear solve, or of one step of its continuation
/// (step 2 on).
inline void
nonlinearHeader(const std::string & method, int step, double data_fraction)
{
  if (step == 1)
    std::printf("%s\n", method.c_str());
  else
    std::printf("%s, continuation step %d: the data at %.6g of their values\n",
                method.c_str(),
                step,
                data_fraction);
  std::printf("  iteration   residual reduction   step change   linear iterations\n");
  std::printf("  ---------   ------------------   -----------   -----------------\n");
}

/// One row of the table: the reduction of the residual before the step, |R| / |R_0|, and the
/// step taken, |dU| / |U|, or "converged" when none was needed.
inline void
nonlinearIteration(int iteration,
                   double residual,
                   double initial_residual,
                   bool converged,
                   double step = 0.0,
                   int linear_iterations = 0)
{
  const std::string reduced = reduction(initial_residual > 0 ? residual / initial_residual : 0.0);
  if (converged)
    std::printf("  %9d   %18s   %11s\n", iteration, reduced.c_str(), "converged");
  else
    std::printf("  %9d   %18s   %11s   %17d\n",
                iteration,
                reduced.c_str(),
                reduction(step).c_str(),
                linear_iterations);
  std::fflush(stdout);
}

/// The title and the column headers of the time steps of a transient run.
inline void
stepHeader()
{
  std::printf("Time steps\n");
  std::printf("  step   time [s]   step [s]   Newton   linear   residual reduction\n");
  std::printf("  ----   --------   --------   ------   ------   ------------------\n");
  std::fflush(stdout);
}

/// One accepted step: its number, the time it reached and its size in s, its Newton and linear
/// iterations, and the reduction of the residual of its last Newton iteration.
inline void
stepRow(int step, double time, double size, int newton, int linear, double reduced)
{
  std::printf("  %4d   %8.6g   %8.6g   %6d   %6d   %18s\n",
              step,
              time,
              size,
              newton,
              linear,
              reduction(reduced).c_str());
  std::fflush(stdout);
}

} // namespace console
} // namespace dualmesh
