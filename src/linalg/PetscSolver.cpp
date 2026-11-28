// SPDX-License-Identifier: LGPL-2.1-or-later
#include "dualmesh/linalg/PetscSolver.h"

#include "dualmesh/core/InputParameters.h"
#include "dualmesh/linalg/Communicator.h"

#include <petscsnes.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace dualmesh
{
namespace petsc
{

SchurBlocks
globalSchurBlocks(const SaddlePointBlocks & blocks,
                  const std::vector<Index> & global_dof,
                  const std::vector<char> & owned)
{
  SchurBlocks g;
  g.approximation = blocks.approximation;
  g.sign = blocks.sign;
  for (Index d : blocks.other_dofs)
    if (owned[d])
      g.other_rows.push_back(global_dof[d]);
  for (Index d : blocks.pressure_dofs)
    if (owned[d])
    {
      g.pressure_rows.push_back(global_dof[d]);
      if (blocks.constrained[d])
        g.constrained_pressure_rows.push_back(global_dof[d]);
    }
  for (auto * rows : {&g.other_rows, &g.pressure_rows, &g.constrained_pressure_rows})
  {
    std::sort(rows->begin(), rows->end());
    rows->erase(std::unique(rows->begin(), rows->end()), rows->end());
  }
  const auto global = [&](const std::vector<Eigen::Triplet<double>> & local)
  {
    std::vector<GlobalEntry> entries;
    entries.reserve(local.size());
    for (const auto & e : local)
      entries.push_back({global_dof[e.row()], global_dof[e.col()], e.value()});
    return entries;
  };
  g.mass = global(blocks.mass);
  g.stabilization = global(blocks.stabilization);
  g.commutator_stabilization = global(blocks.commutator_stabilization);
  g.convection_diffusion = global(blocks.convection_diffusion);
  for (Index d = 0; d < blocks.lumped_mass.size(); ++d)
    if (blocks.lumped_mass[d] != 0.0)
      g.lumped_mass.push_back({global_dof[d], global_dof[d], blocks.lumped_mass[d]});
  return g;
}

void
check(int code, const char * what)
{
  if (code != 0)
  {
    const char * text = nullptr;
    PetscErrorMessage(code, &text, nullptr);
    throw std::runtime_error(std::string("dualmesh: PETSc failed in ") + what + ": " +
                             (text ? text : "unknown error"));
  }
}

namespace
{
bool g_we_initialized = false;

#define DM_PETSC(call) check((call), #call)

/// The orthogonalization of the GMRES methods that the code chooses: classical Gram-Schmidt with a
/// second pass wherever the first loses orthogonality.  A single pass loses it as the residual
/// nears the tolerance 1e-12, and the iteration then stalls on rounding errors.  PETSc 3.26 gave
/// the option its present name.
#if PETSC_VERSION_GE(3, 26, 0)
constexpr const char * gmresOrthogonalization =
    "-ksp_orthogonalization_cgs_refinement_type refine_ifneeded";
#else
constexpr const char * gmresOrthogonalization = "-ksp_gmres_cgs_refinement_type refine_ifneeded";
#endif

/// The names of the options that a database left unread.
std::set<std::string>
unreadNames(PetscOptions options)
{
  PetscInt count = 0;
  char ** left = nullptr;
  char ** values = nullptr;
  if (PetscOptionsLeftGet(options, &count, &left, &values) != 0)
    return {};
  std::set<std::string> names(left, left + count);
  PetscOptionsLeftRestore(options, &count, &left, &values);
  return names;
}

/// The options that the user gave the solvers since the last report, and those of them that a
/// solver read (unreadOptions).  One solve of a problem may build several solvers from
/// the same options, such as the Stokes start of a flow and its Newton solve, and each reads its
/// part of them, so an option is unread when no solver of the solve read it.
std::set<std::string> g_given_options, g_read_options;
/// Whether a solver of the record spans the processes, whose record the processes then agree on.
/// A serial problem may solve on one process alone, and its record is that process's.
bool g_distributed_options = false;

/// The names of the options of @p text, without their leading dash.
std::set<std::string>
optionNames(const std::string & text)
{
  if (text.empty())
    return {};
  PetscOptions options = nullptr;
  DM_PETSC(PetscOptionsCreate(&options));
  DM_PETSC(PetscOptionsInsertString(options, text.c_str()));
  // A database that no one read leaves every name.
  std::set<std::string> names = unreadNames(options);
  PetscOptionsDestroy(&options);
  return names;
}

/// The options of one solve, in a private database made the default while the
/// solver is set up, so that they apply to this solve only.  When it ends, the scope records which
/// of the options of the user @p given it read, and gives the record the options @p introduced,
/// those that the scope sets the solver up from.  A scope that only solves introduces none: it
/// reads no option of the setup, which the record would take as unread.
class ScopedOptions
{
public:
  explicit ScopedOptions(const std::string & text,
                         const std::set<std::string> * given = nullptr,
                         const std::set<std::string> * introduced = nullptr,
                         bool distributed = false)
      : _given(given), _introduced(introduced), _distributed(distributed)
  {
    DM_PETSC(PetscOptionsCreate(&_options));
    if (!text.empty())
      DM_PETSC(PetscOptionsInsertString(_options, text.c_str()));
#ifdef PETSC_HAVE_MUMPS
    // MUMPS shares the subtrees of its elimination tree among OpenMP threads (ICNTL(48) = 1), and
    // then sums in an order that changes from one factorisation to the next: two solves of one
    // system differ by round-off, and so do two runs of one problem.  A factorisation that keeps
    // the subtrees on one thread still uses every thread inside each front, and gives the same
    // result to the last bit for a given number of threads.  The options of the user decide when
    // they name it.  A block of a field split reads the name of its own prefix, so every prefix
    // whose options choose a preconditioner (a factorisation of MUMPS among them) takes it too.
    // The names come from the text, so that asking leaves no option of the user marked as read.
    const std::set<std::string> names = optionNames(text);
    std::set<std::string> prefixes{""};
    for (const std::string & name : names)
      for (const std::string ending : {"pc_type", "pc_factor_mat_solver_type"})
        if (name.size() >= ending.size() &&
            name.compare(name.size() - ending.size(), ending.size(), ending) == 0)
          prefixes.insert(name.substr(0, name.size() - ending.size()));
    for (const std::string & prefix : prefixes)
      if (!names.count(prefix + "mat_mumps_icntl_48"))
        DM_PETSC(
            PetscOptionsSetValue(_options, ("-" + prefix + "mat_mumps_icntl_48").c_str(), "0"));
#endif
    DM_PETSC(PetscOptionsPush(_options));
  }
  ~ScopedOptions()
  {
    PetscOptionsPop();
    if (_introduced)
    {
      g_given_options.insert(_introduced->begin(), _introduced->end());
      g_distributed_options = g_distributed_options || _distributed;
    }
    if (_given && !_given->empty())
    {
      const std::set<std::string> unread = unreadNames(_options);
      for (const std::string & name : *_given)
        if (!unread.count(name))
          g_read_options.insert(name);
    }
    PetscOptionsDestroy(&_options);
  }
  ScopedOptions(const ScopedOptions &) = delete;
  ScopedOptions & operator=(const ScopedOptions &) = delete;

private:
  PetscOptions _options = nullptr;
  const std::set<std::string> * _given = nullptr;
  const std::set<std::string> * _introduced = nullptr;
  bool _distributed = false;
};

/// The options of the default solve: GMRES with a direct factorisation, which takes MUMPS when
/// PETSc has it (LinearSolver).
std::string
defaultOptions()
{
  return "-ksp_type gmres -pc_type lu";
}

/// Check a solve that PETSc reports converged by its true residual |b - A x|.  PETSc measures
/// the preconditioned residual by default, which a preconditioner that fails without an error
/// (algebraic multigrid on rows whose diagonal is zero) makes zero.  A true residual above
/// sqrt(rtol) |b| marks the solve as failed, so that the caller falls back or stops.
void
checkTrueResidual(Mat A, Vec b, Vec x, double relative_tolerance, Result & result)
{
  if (!result.converged)
    return;
  Vec r;
  DM_PETSC(VecDuplicate(b, &r));
  DM_PETSC(MatMult(A, x, r));
  DM_PETSC(VecAYPX(r, -1.0, b));
  PetscReal r_norm = 0, b_norm = 0;
  DM_PETSC(VecNorm(r, NORM_2, &r_norm));
  DM_PETSC(VecNorm(b, NORM_2, &b_norm));
  VecDestroy(&r);
  const double limit = std::sqrt(std::max(relative_tolerance, 1e-16)) * b_norm;
  if (b_norm > 0 && !(r_norm <= limit))
  {
    std::ostringstream os;
    os << "a true residual of " << r_norm / b_norm << " times the right-hand side, although "
       << "PETSc reported " << result.reason;
    result.converged = false;
    result.reason = os.str();
  }
}

/// The options of one V-cycle of algebraic multigrid on the solver with options prefix
/// @p prefix: hypre BoomerAMG with the coarsening and interpolation that keep the cost of a cycle
/// low in three dimensions (HMIS coarsening, De Sterck, Yang and Heys 2006, aggressive on the
/// first level, and extended+i interpolation with at most four entries per row, De Sterck,
/// Falgout, Nolting and Yang 2008), or PETSc's own GAMG when PETSc has no hypre.
std::string
amgOptions(const std::string & prefix)
{
#ifdef PETSC_HAVE_HYPRE
  return " -" + prefix + "pc_type hypre -" + prefix + "pc_hypre_boomeramg_coarsen_type HMIS -" +
         prefix + "pc_hypre_boomeramg_interp_type ext+i -" + prefix +
         "pc_hypre_boomeramg_P_max 4 -" + prefix + "pc_hypre_boomeramg_agg_nl 1";
#else
  return " -" + prefix + "pc_type gamg";
#endif
}

/// The default options of a Schur complement field split; the user's options follow them and win.
std::string
schurOptions(SchurApproximation approximation)
{
  std::string o =
      "-ksp_type fgmres -ksp_gmres_restart 200 " + std::string(gmresOrthogonalization) +
      " -pc_type fieldsplit -pc_fieldsplit_type schur -pc_fieldsplit_schur_fact_type upper "
      "-fieldsplit_0_ksp_type preonly" +
      amgOptions("fieldsplit_0_") + " -fieldsplit_1_ksp_type preonly";
  if (approximation == SchurApproximation::PressureMass)
    return o + " -pc_fieldsplit_schur_precondition user" + amgOptions("fieldsplit_1_");
  return o + " -pc_fieldsplit_schur_precondition self -fieldsplit_1_laplacian_ksp_type preonly" +
         amgOptions("fieldsplit_1_laplacian_");
}

/// The default options of a field split by physics, block "0", "1", ... one after the other.
std::string
physicsBlockOptions(std::size_t blocks)
{
  std::string o = "-ksp_type fgmres -ksp_gmres_restart 200 " + std::string(gmresOrthogonalization) +
                  " -pc_type fieldsplit -pc_fieldsplit_type multiplicative";
  for (std::size_t b = 0; b < blocks; ++b)
    o += " -fieldsplit_" + std::to_string(b) + "_ksp_type preonly -fieldsplit_" +
         std::to_string(b) + "_pc_type gamg";
  return o;
}

/// An index set of the given global rows of this process.
IS
indexSet(MPI_Comm comm, const std::vector<Index> & rows)
{
  std::vector<PetscInt> indices(rows.begin(), rows.end());
  IS set;
  DM_PETSC(ISCreateGeneral(
      comm, static_cast<PetscInt>(indices.size()), indices.data(), PETSC_COPY_VALUES, &set));
  return set;
}

/// A matrix of the layout of @p like from entries in the global numbering, summed, with an
/// explicit diagonal on every owned row: zero, or one on the rows of @p ones.
Mat
assembledMatrix(Mat like, const std::vector<GlobalEntry> & entries, const std::vector<Index> & ones)
{
  MPI_Comm comm;
  DM_PETSC(PetscObjectGetComm(reinterpret_cast<PetscObject>(like), &comm));
  PetscInt lo = 0, hi = 0, size = 0;
  DM_PETSC(MatGetOwnershipRange(like, &lo, &hi));
  DM_PETSC(MatGetSize(like, &size, nullptr));
  std::vector<PetscInt> rows, cols;
  std::vector<PetscScalar> values;
  const auto add = [&](PetscInt r, PetscInt c, double v)
  {
    rows.push_back(r);
    cols.push_back(c);
    values.push_back(v);
  };
  for (const auto & e : entries)
    add(static_cast<PetscInt>(e.row), static_cast<PetscInt>(e.col), e.value);
  for (PetscInt i = lo; i < hi; ++i)
    add(i, i, 0.0);
  for (Index r : ones)
    add(static_cast<PetscInt>(r), static_cast<PetscInt>(r), 1.0);
  Mat M;
  DM_PETSC(MatCreate(comm, &M));
  DM_PETSC(MatSetSizes(M, hi - lo, hi - lo, size, size));
  DM_PETSC(MatSetType(M, MATAIJ));
  DM_PETSC(
      MatSetPreallocationCOO(M, static_cast<PetscCount>(rows.size()), rows.data(), cols.data()));
  DM_PETSC(MatSetValuesCOO(M, values.data(), ADD_VALUES));
  return M;
}

/// The submatrix of @p full on the rows and columns of @p set; @p full is destroyed.
Mat
restricted(Mat full, IS set)
{
  Mat part;
  DM_PETSC(MatCreateSubMatrix(full, set, set, MAT_INITIAL_MATRIX, &part));
  MatDestroy(&full);
  return part;
}

/// The vector of the layout of @p like whose entries are the sums of the values of @p entries at their rows.
Vec
assembledVector(Mat like, const std::vector<GlobalEntry> & entries)
{
  Vec v;
  DM_PETSC(MatCreateVecs(like, nullptr, &v));
  DM_PETSC(VecSet(v, 0.0));
  for (const auto & e : entries)
    DM_PETSC(VecSetValue(v, static_cast<PetscInt>(e.row), e.value, ADD_VALUES));
  DM_PETSC(VecAssemblyBegin(v));
  DM_PETSC(VecAssemblyEnd(v));
  return v;
}

/// The vector of the layout of @p like whose owned entries are @p values, in the order of the rows.
Vec
ownedVector(Mat like, const Vector & values)
{
  Vec v;
  DM_PETSC(MatCreateVecs(like, nullptr, &v));
  PetscInt n = 0;
  DM_PETSC(VecGetLocalSize(v, &n));
  if (values.size() != static_cast<Index>(n))
    throw std::logic_error("dualmesh: a vector of the owned rows has the wrong size.");
  PetscScalar * a = nullptr;
  DM_PETSC(VecGetArray(v, &a));
  std::copy(values.data(), values.data() + n, a);
  DM_PETSC(VecRestoreArray(v, &a));
  return v;
}

/// The part of @p v on the rows of @p set, as a vector of its own.
Vec
subvector(Vec v, IS set)
{
  Vec part, copy;
  DM_PETSC(VecGetSubVector(v, set, &part));
  DM_PETSC(VecDuplicate(part, &copy));
  DM_PETSC(VecCopy(part, copy));
  DM_PETSC(VecRestoreSubVector(v, set, &part));
  return copy;
}

/// Replace every positive entry of @p v by its reciprocal and every other by @p otherwise.
void
invert(Vec v, double otherwise)
{
  PetscScalar * a = nullptr;
  PetscInt n = 0;
  DM_PETSC(VecGetLocalSize(v, &n));
  DM_PETSC(VecGetArray(v, &a));
  for (PetscInt i = 0; i < n; ++i)
    a[i] = a[i] > 0.0 ? 1.0 / a[i] : otherwise;
  DM_PETSC(VecRestoreArray(v, &a));
}

/// The columns of @p modes (one row per owned row of @p like) as vectors, orthonormalised by the
/// modified Gram-Schmidt process; a column that depends on the earlier ones is dropped.
/// With @p set, the vectors are restricted to its rows first.
std::vector<Vec>
orthonormalModes(Mat like, const Eigen::MatrixXd & modes, IS set = nullptr)
{
  std::vector<Vec> basis;
  for (Index c = 0; c < modes.cols(); ++c)
  {
    Vec v;
    DM_PETSC(MatCreateVecs(like, nullptr, &v));
    PetscScalar * a = nullptr;
    DM_PETSC(VecGetArray(v, &a));
    for (Index i = 0; i < modes.rows(); ++i)
      a[i] = modes(i, c);
    DM_PETSC(VecRestoreArray(v, &a));
    if (set)
    {
      Vec part = subvector(v, set);
      VecDestroy(&v);
      v = part;
    }
    PetscReal before = 0;
    DM_PETSC(VecNorm(v, NORM_2, &before));
    for (Vec u : basis)
    {
      PetscScalar d = 0;
      DM_PETSC(VecDot(v, u, &d));
      DM_PETSC(VecAXPY(v, -d, u));
    }
    PetscReal after = 0;
    DM_PETSC(VecNorm(v, NORM_2, &after));
    if (!(after > 1e-10 * before) || before == 0.0)
    {
      VecDestroy(&v);
      continue;
    }
    DM_PETSC(VecScale(v, 1.0 / after));
    basis.push_back(v);
  }
  return basis;
}

/// The near null space spanned by @p modes, restricted to @p set when it is given.
MatNullSpace
nearNullSpace(Mat like, const Eigen::MatrixXd & modes, IS set = nullptr)
{
  MPI_Comm comm;
  DM_PETSC(PetscObjectGetComm(reinterpret_cast<PetscObject>(like), &comm));
  std::vector<Vec> basis = orthonormalModes(like, modes, set);
  MatNullSpace space;
  DM_PETSC(MatNullSpaceCreate(
      comm, PETSC_FALSE, static_cast<PetscInt>(basis.size()), basis.data(), &space));
  for (Vec & v : basis)
    VecDestroy(&v);
  return space;
}

/// The Schur complement preconditioner of pcd and lsc (SaddlePointBlocks.h), applied by a shell.
struct SchurShell
{
  SchurApproximation approximation = SchurApproximation::ConvectionDiffusion;
  double sign = 1.0;
  Mat gradient = nullptr, momentum = nullptr, laplacian = nullptr;
  Mat convection_diffusion = nullptr, commutator_stabilization = nullptr;
  KSP laplacian_solver = nullptr;
  Vec inverse_velocity_mass = nullptr, inverse_pressure_mass = nullptr;
  /// One over the factor of each pressure row of the matrix (SchurBlocks::row_scale).
  Vec inverse_pressure_scale = nullptr;
  Vec prescribed = nullptr, free = nullptr;
  Vec unscaled = nullptr, p1 = nullptr, p2 = nullptr, u1 = nullptr, u2 = nullptr;

  ~SchurShell()
  {
    if (!PetscInitializeCalled || PetscFinalizeCalled)
      return;
    KSPDestroy(&laplacian_solver);
    for (Mat * m :
         {&gradient, &momentum, &laplacian, &convection_diffusion, &commutator_stabilization})
      MatDestroy(m);
    for (Vec * v : {&inverse_velocity_mass,
                    &inverse_pressure_mass,
                    &inverse_pressure_scale,
                    &prescribed,
                    &free,
                    &unscaled,
                    &p1,
                    &p2,
                    &u1,
                    &u2})
      VecDestroy(v);
  }
};

PetscErrorCode
applySchurShell(PC pc, Vec r, Vec z)
{
  SchurShell * s = nullptr;
  PetscFunctionBeginUser;
  PetscCall(PCShellGetContext(pc, &s));
  // The operators approximate the Schur complement S of the unscaled equations.  That of the
  // matrix, whose pressure rows are multiplied by D_p, is D_p S, so its inverse takes D_p^{-1} r.
  PetscCall(VecPointwiseMult(s->unscaled, s->inverse_pressure_scale, r));
  if (s->approximation == SchurApproximation::ConvectionDiffusion)
  {
    // z = A_p^{-1} F_p Q_p^{-1} r
    PetscCall(VecPointwiseMult(s->p1, s->inverse_pressure_mass, s->unscaled));
    PetscCall(MatMult(s->convection_diffusion, s->p1, s->p2));
    PetscCall(KSPSolve(s->laplacian_solver, s->p2, z));
  }
  else
  {
    // z = A_p^{-1} (G^T Q_v^{-1} F Q_v^{-1} G + C_2) A_p^{-1} r
    PetscCall(KSPSolve(s->laplacian_solver, s->unscaled, s->p1));
    PetscCall(MatMult(s->gradient, s->p1, s->u1));
    PetscCall(VecPointwiseMult(s->u1, s->u1, s->inverse_velocity_mass));
    PetscCall(MatMult(s->momentum, s->u1, s->u2));
    PetscCall(VecPointwiseMult(s->u2, s->u2, s->inverse_velocity_mass));
    PetscCall(MatMultTranspose(s->gradient, s->u2, s->p2));
    PetscCall(MatMultAdd(s->commutator_stabilization, s->p1, s->p2, s->p2));
    PetscCall(KSPSolve(s->laplacian_solver, s->p2, z));
  }
  PetscCall(VecScale(z, s->sign));
  // A prescribed pressure is a row of the diagonal, whose Schur complement is its entry, in the
  // scaled matrix.
  PetscCall(VecPointwiseMult(z, z, s->free));
  PetscCall(VecPointwiseMult(s->p1, s->prescribed, r));
  PetscCall(VecAXPY(z, 1.0, s->p1));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/// Build the shell of pcd or lsc for the Schur split of @p ksp, set up, whose matrix is @p A.  The
/// rows of @p A are those of the equations times the factors of SchurBlocks::row_scale, and the
/// shell divides the blocks it takes from @p A by them, so that every operator belongs to the
/// unscaled equations.
std::unique_ptr<SchurShell>
makeSchurShell(KSP ksp, Mat A, IS other_set, IS pressure_set, const SchurBlocks & blocks)
{
  auto s = std::make_unique<SchurShell>();
  s->approximation = blocks.approximation;
  s->sign = blocks.sign;
  MPI_Comm comm;
  DM_PETSC(PetscObjectGetComm(reinterpret_cast<PetscObject>(A), &comm));
  Vec inverse_scale = ownedVector(A, blocks.row_scale);
  invert(inverse_scale, 1.0);
  Vec inverse_other_scale = subvector(inverse_scale, other_set);
  s->inverse_pressure_scale = subvector(inverse_scale, pressure_set);
  VecDestroy(&inverse_scale);
  DM_PETSC(MatCreateSubMatrix(A, other_set, pressure_set, MAT_INITIAL_MATRIX, &s->gradient));
  DM_PETSC(MatDiagonalScale(s->gradient, inverse_other_scale, nullptr));
  Vec lumped = assembledVector(A, blocks.lumped_mass);
  s->inverse_velocity_mass = subvector(lumped, other_set);
  invert(s->inverse_velocity_mass, 0.0);
  s->inverse_pressure_mass = subvector(lumped, pressure_set);
  invert(s->inverse_pressure_mass, 1.0);
  VecDestroy(&lumped);
  // A_p = G^T Q_v^{-1} G + C_1, with ones at the prescribed pressures.
  Mat scaled;
  DM_PETSC(MatDuplicate(s->gradient, MAT_COPY_VALUES, &scaled));
  DM_PETSC(MatDiagonalScale(scaled, s->inverse_velocity_mass, nullptr));
  DM_PETSC(
      MatTransposeMatMult(s->gradient, scaled, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &s->laplacian));
  MatDestroy(&scaled);
  Mat stabilization = restricted(
      assembledMatrix(A, blocks.stabilization, blocks.constrained_pressure_rows), pressure_set);
  DM_PETSC(MatAXPY(s->laplacian, 1.0, stabilization, DIFFERENT_NONZERO_PATTERN));
  MatDestroy(&stabilization);
  if (blocks.approximation == SchurApproximation::ConvectionDiffusion)
    s->convection_diffusion = restricted(
        assembledMatrix(A, blocks.convection_diffusion, blocks.constrained_pressure_rows),
        pressure_set);
  else
  {
    DM_PETSC(MatCreateSubMatrix(A, other_set, other_set, MAT_INITIAL_MATRIX, &s->momentum));
    DM_PETSC(MatDiagonalScale(s->momentum, inverse_other_scale, nullptr));
    s->commutator_stabilization =
        restricted(assembledMatrix(A, blocks.commutator_stabilization, {}), pressure_set);
  }
  std::vector<GlobalEntry> ones;
  for (Index r : blocks.constrained_pressure_rows)
    ones.push_back({r, r, 1.0});
  Vec prescribed = assembledVector(A, ones);
  s->prescribed = subvector(prescribed, pressure_set);
  VecDestroy(&prescribed);
  DM_PETSC(VecDuplicate(s->prescribed, &s->free));
  DM_PETSC(VecSet(s->free, 1.0));
  DM_PETSC(VecAXPY(s->free, -1.0, s->prescribed));
  // A prescribed pressure is a row of the diagonal (Problem::dirichletRows): prescribed holds one
  // over its entry there, and zero at the free pressures.
  {
    Vec diagonal, pressure_diagonal;
    DM_PETSC(MatCreateVecs(A, nullptr, &diagonal));
    DM_PETSC(MatGetDiagonal(A, diagonal));
    pressure_diagonal = subvector(diagonal, pressure_set);
    VecDestroy(&diagonal);
    DM_PETSC(VecPointwiseMult(pressure_diagonal, pressure_diagonal, s->prescribed));
    DM_PETSC(VecAXPY(pressure_diagonal, 1.0, s->free));
    DM_PETSC(VecPointwiseDivide(s->prescribed, s->prescribed, pressure_diagonal));
    VecDestroy(&pressure_diagonal);
  }
  VecDestroy(&inverse_other_scale);
  DM_PETSC(MatCreateVecs(s->gradient, &s->p1, &s->u1));
  DM_PETSC(VecDuplicate(s->p1, &s->p2));
  DM_PETSC(VecDuplicate(s->p1, &s->unscaled));
  DM_PETSC(VecDuplicate(s->u1, &s->u2));

  DM_PETSC(KSPCreate(comm, &s->laplacian_solver));
  DM_PETSC(KSPSetOptionsPrefix(s->laplacian_solver, "fieldsplit_1_laplacian_"));
  DM_PETSC(KSPSetOperators(s->laplacian_solver, s->laplacian, s->laplacian));
  DM_PETSC(KSPSetFromOptions(s->laplacian_solver));
  DM_PETSC(KSPSetUp(s->laplacian_solver));

  PC pc;
  DM_PETSC(KSPGetPC(ksp, &pc));
  PetscInt count = 0;
  KSP * sub = nullptr;
  DM_PETSC(PCFieldSplitSchurGetSubKSP(pc, &count, &sub));
  KSP schur_solver = sub[1];
  DM_PETSC(PetscFree(sub));
  PC shell;
  DM_PETSC(KSPGetPC(schur_solver, &shell));
  DM_PETSC(PCSetType(shell, PCSHELL));
  DM_PETSC(PCShellSetContext(shell, s.get()));
  DM_PETSC(PCShellSetApply(shell, applySchurShell));
  DM_PETSC(PCShellSetName(shell,
                          blocks.approximation == SchurApproximation::ConvectionDiffusion
                              ? "dualmesh pressure convection-diffusion"
                              : "dualmesh least squares commutator"));
  return s;
}

/// Whether the preconditioner of @p ksp is a field split of the Schur complement type.
bool
isSchurSplit(KSP ksp)
{
  PC pc;
  DM_PETSC(KSPGetPC(ksp, &pc));
  PetscBool fieldsplit = PETSC_FALSE;
  DM_PETSC(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(pc), PCFIELDSPLIT, &fieldsplit));
  if (!fieldsplit)
    return false;
  PCCompositeType type;
  DM_PETSC(PCFieldSplitGetType(pc, &type));
  return type == PC_COMPOSITE_SCHUR;
}

} // namespace

std::string
multigridOptions(bool smoothed_aggregation)
{
  return "-ksp_type gmres -ksp_gmres_restart 100 " + std::string(gmresOrthogonalization) +
         " -ksp_pc_side right" + (smoothed_aggregation ? " -pc_type gamg" : amgOptions(""));
}

std::string
version()
{
  std::ostringstream s;
  s << PETSC_VERSION_MAJOR << "." << PETSC_VERSION_MINOR << "." << PETSC_VERSION_SUBMINOR;
  return s.str();
}

bool
haveMumps()
{
#ifdef PETSC_HAVE_MUMPS
  return true;
#else
  return false;
#endif
}

void
initialize()
{
  PetscBool done = PETSC_FALSE;
  PetscInitialized(&done);
  if (done)
    return;
  // Start MPI the way the rest of the library does, so that PETSc finds it
  // running and leaves its finalization to us.
  (void) Communicator::world();
  DM_PETSC(PetscInitializeNoArguments());
  g_we_initialized = true;
  // atexit handlers run in the reverse order of registration, and the
  // Communicator registered the finalization of MPI earlier, so PETSc is
  // finalized first, as it must be.
  std::atexit(finalize);
}

void
finalize()
{
  PetscBool done = PETSC_FALSE;
  PetscFinalized(&done);
  if (g_we_initialized && !done)
    PetscFinalize();
}

struct LinearSolver::Impl
{
  MPI_Comm comm = PETSC_COMM_SELF;
  Index first_row = 0;
  Index n_local = 0;
  Mat matrix = nullptr;
  KSP ksp = nullptr;
  Vec b = nullptr, x = nullptr, r = nullptr, w = nullptr;
  double relative_tolerance = 1e-12;
  /// The largest number of earlier solutions kept for the projection.
  int capacity = 0;
  /// Whether the matrix is symmetric positive definite, so that the projection uses its energy norm.
  bool symmetric = true;
  /// The positions of the num_entries entries of the matrix, followed by the diagonal of every
  /// owned row.
  std::vector<PetscInt> coo_rows, coo_cols;
  std::size_t num_entries = 0;
  /// The projected earlier solutions and their products with the matrix.  The solutions are
  /// orthonormal in the energy norm of a symmetric matrix, and the products are orthonormal
  /// otherwise.
  std::vector<Vec> basis, images;
  /// The splits of a field split preconditioner, the Schur complement
  /// preconditioner of pressure_mass, and the shell of pcd and lsc.
  std::vector<IS> splits;
  bool schur_split = false;
  SchurApproximation schur_approximation = SchurApproximation::PressureMass;
  Mat schur_preconditioner = nullptr;
  std::unique_ptr<SchurShell> shell;
  /// The options of this solver, made the default database again for every solve: the
  /// preconditioners of the blocks are set up at the first solve, and again after setValues, and
  /// read their options then.
  std::string options;
  /// The options that the user gave this solver, without their leading dash, which its scopes
  /// record as read or left (ScopedOptions).
  std::set<std::string> given;

  ~Impl()
  {
    // A solver may outlive PETSc at the exit of a program.  There is then nothing left to free.
    if (!PetscInitializeCalled || PetscFinalizeCalled)
    {
      (void) shell.release();
      return;
    }
    for (auto * list : {&basis, &images})
      for (Vec & v : *list)
        VecDestroy(&v);
    VecDestroy(&b);
    VecDestroy(&x);
    VecDestroy(&r);
    VecDestroy(&w);
    KSPDestroy(&ksp);
    shell.reset();
    MatDestroy(&schur_preconditioner);
    for (IS & set : splits)
      ISDestroy(&set);
    MatDestroy(&matrix);
  }

  /// Give the matrix the structure of @p entries.  Coordinate (COO) assembly: every process lists
  /// the entries it computed, wherever their rows live, and PETSc sends them to the owners and sums
  /// repeated positions, which is the element-by-element sum of the partitioned assembly.  An
  /// explicit zero on the diagonal of every owned row is added, which PETSc's factorisations and
  /// field splits need in the sparsity pattern.
  void setPattern(const std::vector<GlobalEntry> & entries)
  {
    num_entries = entries.size();
    coo_rows.resize(num_entries + static_cast<std::size_t>(n_local));
    coo_cols.resize(coo_rows.size());
    for (std::size_t k = 0; k < num_entries; ++k)
    {
      coo_rows[k] = static_cast<PetscInt>(entries[k].row);
      coo_cols[k] = static_cast<PetscInt>(entries[k].col);
    }
    for (Index i = 0; i < n_local; ++i)
      coo_rows[num_entries + static_cast<std::size_t>(i)] =
          coo_cols[num_entries + static_cast<std::size_t>(i)] =
              static_cast<PetscInt>(first_row + i);
    DM_PETSC(MatSetPreallocationCOO(
        matrix, static_cast<PetscCount>(coo_rows.size()), coo_rows.data(), coo_cols.data()));
  }

  /// Set the values of the entries, in the order of the pattern; the diagonal zeros follow.
  void setValues(const std::vector<PetscScalar> & values)
  {
    std::vector<PetscScalar> all(values);
    all.resize(coo_rows.size(), 0.0);
    DM_PETSC(MatSetValuesCOO(matrix, all.data(), INSERT_VALUES));
    // The projected solutions belong to the old matrix.
    for (auto * list : {&basis, &images})
      for (Vec & u : *list)
        VecDestroy(&u);
    basis.clear();
    images.clear();
  }

  /// Set the preconditioner up on the current matrix, with the operators of the Schur split built
  /// from it and from @p blocks.
  void refresh(const SchurBlocks * blocks)
  {
    if (schur_split && !blocks)
      throw std::logic_error("dualmesh: the Schur complement split needs its blocks.");
    const ScopedOptions scope(options, &given);
    PC pc;
    DM_PETSC(KSPGetPC(ksp, &pc));
    if (schur_split && schur_approximation == SchurApproximation::PressureMass)
    {
      // sign (1/mu) M_p plus the symmetric part of the pressure block of the matrix, whose
      // prescribed rows are rows of the diagonal already.  The mass belongs to the unscaled
      // equations and takes the factor of the pressure rows of the matrix
      // (SchurBlocks::row_scale), which the Schur complement of the matrix carries.
      MatDestroy(&schur_preconditioner);
      Mat block;
      DM_PETSC(MatCreateSubMatrix(matrix, splits[1], splits[1], MAT_INITIAL_MATRIX, &block));
      DM_PETSC(MatTranspose(block, MAT_INITIAL_MATRIX, &schur_preconditioner));
      DM_PETSC(MatAXPY(schur_preconditioner, 1.0, block, DIFFERENT_NONZERO_PATTERN));
      DM_PETSC(MatScale(schur_preconditioner, 0.5));
      MatDestroy(&block);
      Mat mass = restricted(assembledMatrix(matrix, blocks->mass, {}), splits[1]);
      Vec scale = ownedVector(matrix, blocks->row_scale);
      Vec pressure_scale = subvector(scale, splits[1]);
      DM_PETSC(MatDiagonalScale(mass, pressure_scale, nullptr));
      VecDestroy(&scale);
      VecDestroy(&pressure_scale);
      DM_PETSC(MatAXPY(schur_preconditioner, blocks->sign, mass, DIFFERENT_NONZERO_PATTERN));
      MatDestroy(&mass);
      DM_PETSC(PCFieldSplitSetSchurPre(pc, PC_FIELDSPLIT_SCHUR_PRE_USER, schur_preconditioner));
    }
    DM_PETSC(KSPSetOperators(ksp, matrix, matrix));
    DM_PETSC(KSPSetUp(ksp));
    // The new shell is the context of the preconditioner before the old one is freed.
    if (schur_split && schur_approximation != SchurApproximation::PressureMass)
      shell = makeSchurShell(ksp, matrix, splits[0], splits[1], *blocks);
  }

  /// Add the direction @p v (with its product @p av with the matrix) to the basis, orthogonalized against it and normalized in the energy norm.  A full basis starts again from @p restart.
  void remember(Vec v, Vec av, Vec restart)
  {
    if (static_cast<int>(basis.size()) == capacity)
    {
      for (auto * list : {&basis, &images})
        for (Vec & u : *list)
          VecDestroy(&u);
      basis.clear();
      images.clear();
      v = restart;
      DM_PETSC(MatMult(matrix, restart, w));
      av = w;
    }
    Vec direction, image;
    DM_PETSC(VecDuplicate(v, &direction));
    DM_PETSC(VecDuplicate(v, &image));
    DM_PETSC(VecCopy(v, direction));
    DM_PETSC(VecCopy(av, image));
    // A symmetric matrix keeps the directions orthonormal in its energy norm, any other keeps their images orthonormal, so that the start minimizes the residual.
    for (std::size_t i = 0; i < basis.size(); ++i)
    {
      PetscScalar c = 0;
      DM_PETSC(VecDot(images[i], symmetric ? direction : image, &c));
      DM_PETSC(VecAXPY(direction, -c, basis[i]));
      DM_PETSC(VecAXPY(image, -c, images[i]));
    }
    PetscScalar energy = 0;
    DM_PETSC(VecDot(symmetric ? direction : image, image, &energy));
    if (!(energy > 1e-300))
    {
      VecDestroy(&direction);
      VecDestroy(&image);
      return;
    }
    DM_PETSC(VecScale(direction, 1.0 / std::sqrt(energy)));
    DM_PETSC(VecScale(image, 1.0 / std::sqrt(energy)));
    basis.push_back(direction);
    images.push_back(image);
  }
};

LinearSolver::LinearSolver(bool distributed,
                           Index global_size,
                           Index first_row,
                           Index num_owned,
                           const std::vector<GlobalEntry> & entries,
                           const Settings & settings)
    : _impl(std::make_unique<Impl>())
{
  initialize();
  Impl & s = *_impl;
  s.comm = distributed ? PETSC_COMM_WORLD : PETSC_COMM_SELF;
  s.first_row = first_row;
  s.n_local = num_owned;

  DM_PETSC(MatCreate(s.comm, &s.matrix));
  DM_PETSC(MatSetSizes(s.matrix, num_owned, num_owned, global_size, global_size));
  DM_PETSC(MatSetType(s.matrix, MATAIJ));
  if (settings.block_size > 1)
    DM_PETSC(MatSetBlockSize(s.matrix, settings.block_size));
  s.setPattern(entries);
  std::vector<PetscScalar> values(entries.size());
  for (std::size_t k = 0; k < entries.size(); ++k)
    values[k] = entries[k].value;
  s.setValues(values);
  DM_PETSC(MatCreateVecs(s.matrix, &s.x, &s.b));
  DM_PETSC(VecDuplicate(s.b, &s.r));
  DM_PETSC(VecDuplicate(s.b, &s.w));
  s.relative_tolerance = settings.relative_tolerance;
  s.capacity = std::max(0, settings.projection_vectors);
  s.symmetric = settings.symmetric;
  PetscInt lo = 0, hi = 0;
  DM_PETSC(VecGetOwnershipRange(s.b, &lo, &hi));
  if (static_cast<Index>(lo) != first_row || static_cast<Index>(hi - lo) != num_owned)
    throw std::logic_error("dualmesh: PETSc chose a different row distribution.");

  if (settings.schur && !settings.physics_blocks.empty())
    throw std::logic_error("dualmesh: a Schur complement split and a split by physics at once.");
  if (settings.near_nullspace.cols() > 0)
  {
    if (settings.near_nullspace.rows() != num_owned)
      throw std::invalid_argument("dualmesh: the near null space needs one row per owned row.");
    MatNullSpace space = nearNullSpace(s.matrix, settings.near_nullspace);
    DM_PETSC(MatSetNearNullSpace(s.matrix, space));
    MatNullSpaceDestroy(&space);
  }

  // The options are read, and the preconditioner is built, while this solver's options are the
  // default database.  The options of a block preconditioner refine its defaults (the later
  // value of an option wins); otherwise they replace the default.
  std::string text;
  if (settings.schur)
    text = schurOptions(settings.schur->approximation) + " " + settings.options;
  else if (!settings.physics_blocks.empty())
    text = physicsBlockOptions(settings.physics_blocks.size()) + " " + settings.options;
  else
    text = settings.options.empty() ? defaultOptions() : settings.options;
  s.options = text;
  s.given = optionNames(settings.options);
  const ScopedOptions scope(text, &s.given, &s.given, distributed);
  DM_PETSC(KSPCreate(s.comm, &s.ksp));
  DM_PETSC(KSPSetOperators(s.ksp, s.matrix, s.matrix));
  // The absolute tolerance is zero, so that the Krylov solve stops on the relative tolerance
  // alone.  A Newton correction has the units and the size of the solution, and a fixed absolute
  // tolerance would end the solve of a small correction at its first iteration.
  DM_PETSC(KSPSetTolerances(s.ksp,
                            settings.relative_tolerance,
                            0.0,
                            PETSC_DEFAULT,
                            static_cast<PetscInt>(settings.maximum_iterations)));
  PC pc;
  DM_PETSC(KSPGetPC(s.ksp, &pc));
  if (settings.schur)
  {
    DM_PETSC(PCSetType(pc, PCFIELDSPLIT));
    s.splits = {indexSet(s.comm, settings.schur->other_rows),
                indexSet(s.comm, settings.schur->pressure_rows)};
    // Every node holds all the unknowns, so the first block has the other unknowns of each node
    // together.  With that block size, multigrid on the block judges the strength of a connection
    // between entries of one unknown only (the unknown approach of systems AMG): entries of
    // unknowns in other units (the velocities and the temperature) then change neither its
    // coarsening nor, with it, the iterations when the units change.
    const int others = settings.block_size - 1;
    if (others > 1)
    {
      int divisible =
          settings.schur->other_rows.size() % static_cast<std::size_t>(others) == 0 ? 1 : 0;
      if (MPI_Allreduce(MPI_IN_PLACE, &divisible, 1, MPI_INT, MPI_MIN, s.comm) != MPI_SUCCESS)
        throw std::runtime_error("dualmesh: MPI_Allreduce failed in LinearSolver.");
      if (divisible)
        DM_PETSC(ISSetBlockSize(s.splits[0], others));
    }
    DM_PETSC(PCFieldSplitSetIS(pc, "0", s.splits[0]));
    DM_PETSC(PCFieldSplitSetIS(pc, "1", s.splits[1]));
  }
  for (std::size_t k = 0; k < settings.physics_blocks.size(); ++k)
  {
    if (k == 0)
      DM_PETSC(PCSetType(pc, PCFIELDSPLIT));
    IS set = indexSet(s.comm, settings.physics_blocks[k]);
    s.splits.push_back(set);
    // The field split gives the near null space composed with a block's rows to its matrix.
    if (settings.near_nullspace.cols() > 0)
    {
      MatNullSpace space = nearNullSpace(s.matrix, settings.near_nullspace, set);
      DM_PETSC(PetscObjectCompose(reinterpret_cast<PetscObject>(set),
                                  "nearnullspace",
                                  reinterpret_cast<PetscObject>(space)));
      MatNullSpaceDestroy(&space);
    }
    DM_PETSC(PCFieldSplitSetIS(pc, std::to_string(k).c_str(), set));
  }
  DM_PETSC(KSPSetFromOptions(s.ksp));
#ifdef PETSC_HAVE_MUMPS
  // A direct solve that names no package takes MUMPS, which pivots.  PETSc's own LU does not
  // pivot and stops at the first zero pivot, which the saddle point system of the Taylor-Hood
  // element has on its pressure rows.  MUMPS then takes its own ordering, unless the options
  // name one: the nested dissection ordering that PETSc chose for its own LU reaches MUMPS as a
  // given permutation, which MUMPS refuses for a matrix of several unknowns per node.
  {
    PetscBool lu = PETSC_FALSE;
    DM_PETSC(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(pc), PCLU, &lu));
    MatSolverType package = nullptr;
    if (lu)
      DM_PETSC(PCFactorGetMatSolverType(pc, &package));
    if (lu && !package)
    {
      DM_PETSC(PCFactorSetMatSolverType(pc, MATSOLVERMUMPS));
      const char * prefix = nullptr;
      DM_PETSC(PCGetOptionsPrefix(pc, &prefix));
      // The names of the text, so that asking marks no option as read.
      const bool ordering = optionNames(s.options).count(std::string(prefix ? prefix : "") +
                                                         "pc_factor_mat_ordering_type") > 0;
      if (!ordering)
        DM_PETSC(PCFactorSetMatOrderingType(pc, MATORDERINGEXTERNAL));
    }
  }
#endif
  s.schur_split = settings.schur && isSchurSplit(s.ksp);
  if (settings.schur)
    s.schur_approximation = settings.schur->approximation;
  s.refresh(settings.schur);
}

LinearSolver::~LinearSolver() = default;

void
clearUnreadOptions()
{
  g_given_options.clear();
  g_read_options.clear();
  g_distributed_options = false;
}

std::vector<std::string>
unreadOptions()
{
  std::vector<std::string> names(g_given_options.begin(), g_given_options.end());
  std::vector<int> read(names.size(), 0);
  for (std::size_t i = 0; i < names.size(); ++i)
    read[i] = g_read_options.count(names[i]) ? 1 : 0;
  const bool distributed = g_distributed_options;
  clearUnreadOptions();
  // An option of a distributed solver is read when a solver of any process read it, so that every
  // process refuses the same options.  Those processes gave their solvers the same options, so they
  // hold the same names.
  if (distributed)
  {
    int count = static_cast<int>(names.size()), fewest = count, most = count;
    MPI_Allreduce(&count, &fewest, 1, MPI_INT, MPI_MIN, PETSC_COMM_WORLD);
    MPI_Allreduce(&count, &most, 1, MPI_INT, MPI_MAX, PETSC_COMM_WORLD);
    if (fewest != most)
      throw std::logic_error("dualmesh: internal error: the processes gave their solvers "
                             "different PETSc options.");
    MPI_Allreduce(MPI_IN_PLACE, read.data(), count, MPI_INT, MPI_MAX, PETSC_COMM_WORLD);
  }
  std::vector<std::string> unread;
  for (std::size_t i = 0; i < names.size(); ++i)
    if (!read[i])
      unread.push_back(names[i]);
  return unread;
}

void
refuseUnreadOptions()
{
  const std::vector<std::string> names = unreadOptions();
  if (names.empty())
    return;
  std::string listed;
  for (const std::string & name : names)
    listed += (listed.empty() ? "-" : ", -") + name;
  throw InputError("PETSc_options: no solver read " + listed +
                   ", so the solve took none of it. Check the name of each, and the prefix of the "
                   "block it is meant for.");
}

void
LinearSolver::setValues(const std::vector<double> & values)
{
  Impl & s = *_impl;
  if (values.size() != s.num_entries)
    throw std::invalid_argument("dualmesh: new values for a different number of entries.");
  if (s.schur_split)
    throw std::logic_error("dualmesh: the operators of a Schur complement split are built from "
                           "the blocks of the matrix; give them with setEntries and refresh.");
  s.setValues(std::vector<PetscScalar>(values.begin(), values.end()));
  // The same operator object with new values: the preconditioner is rebuilt at the next solve.
  DM_PETSC(KSPSetOperators(s.ksp, s.matrix, s.matrix));
}

void
LinearSolver::setEntries(const std::vector<GlobalEntry> & entries)
{
  Impl & s = *_impl;
  bool same = entries.size() == s.num_entries;
  for (std::size_t k = 0; same && k < entries.size(); ++k)
    same = s.coo_rows[k] == static_cast<PetscInt>(entries[k].row) &&
           s.coo_cols[k] == static_cast<PetscInt>(entries[k].col);
  // Setting a pattern is collective, so every process sets one when the pattern of any changed.
  int changed = same ? 0 : 1;
  if (MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_INT, MPI_MAX, s.comm) != MPI_SUCCESS)
    throw std::runtime_error("dualmesh: MPI_Allreduce failed in LinearSolver::setEntries.");
  if (changed)
    s.setPattern(entries);
  std::vector<PetscScalar> values(entries.size());
  for (std::size_t k = 0; k < entries.size(); ++k)
    values[k] = entries[k].value;
  s.setValues(values);
}

void
LinearSolver::refresh(const SchurBlocks * schur)
{
  _impl->refresh(schur);
}

Vector
LinearSolver::solve(const Vector & b_owned, const Vector * guess, Result & result) const
{
  Impl & s = *_impl;
  if (b_owned.size() != s.n_local || (guess && guess->size() != s.n_local))
    throw std::invalid_argument("dualmesh: a right-hand side of the wrong size.");
  const ScopedOptions scope(s.options, &s.given);
  PetscScalar * data = nullptr;
  DM_PETSC(VecGetArray(s.b, &data));
  std::copy(b_owned.data(), b_owned.data() + s.n_local, data);
  DM_PETSC(VecRestoreArray(s.b, &data));
  bool solved = true;
  if (s.capacity > 0)
  {
    // Start from the combination of the earlier solutions closest to the solution, xbar = sum_i c_i q_i, in the energy norm of a symmetric matrix (c_i = q_i . b) or with the smallest residual (c_i = A q_i . b), and solve A dx = b - A xbar to the accuracy asked of the whole solve.
    PetscReal b_norm = 0;
    DM_PETSC(VecNorm(s.b, NORM_2, &b_norm));
    Vec start;
    DM_PETSC(VecDuplicate(s.b, &start));
    DM_PETSC(VecSet(start, 0.0));
    DM_PETSC(VecCopy(s.b, s.r));
    for (std::size_t i = 0; i < s.basis.size(); ++i)
    {
      PetscScalar c = 0;
      DM_PETSC(VecDot(s.symmetric ? s.basis[i] : s.images[i], s.b, &c));
      DM_PETSC(VecAXPY(start, c, s.basis[i]));
      DM_PETSC(VecAXPY(s.r, -c, s.images[i]));
    }
    PetscReal r_norm = 0;
    DM_PETSC(VecNorm(s.r, NORM_2, &r_norm));
    const double tolerance =
        r_norm > 0 ? std::min(0.5, s.relative_tolerance * b_norm / r_norm) : 0.5;
    DM_PETSC(KSPSetTolerances(s.ksp, tolerance, 0.0, PETSC_DEFAULT, PETSC_DEFAULT));
    DM_PETSC(VecSet(s.x, 0.0));
    DM_PETSC(KSPSetInitialGuessNonzero(s.ksp, PETSC_FALSE));
    solved = r_norm > 0;
    if (solved)
      DM_PETSC(KSPSolve(s.ksp, s.r, s.x));
    // x holds the remainder dx: remember it, and form the solution.
    Vec image;
    DM_PETSC(VecDuplicate(s.b, &image));
    DM_PETSC(MatMult(s.matrix, s.x, image));
    DM_PETSC(VecAXPY(start, 1.0, s.x));
    if (r_norm > 0)
      s.remember(s.x, image, start);
    DM_PETSC(VecCopy(start, s.x));
    VecDestroy(&image);
    VecDestroy(&start);
  }
  else
  {
    DM_PETSC(VecGetArray(s.x, &data));
    if (guess)
      std::copy(guess->data(), guess->data() + s.n_local, data);
    else
      std::fill(data, data + s.n_local, 0.0);
    DM_PETSC(VecRestoreArray(s.x, &data));
    DM_PETSC(KSPSetInitialGuessNonzero(s.ksp, guess ? PETSC_TRUE : PETSC_FALSE));
    DM_PETSC(KSPSolve(s.ksp, s.b, s.x));
  }
  PetscInt its = 0;
  KSPConvergedReason reason;
  DM_PETSC(KSPGetIterationNumber(s.ksp, &its));
  DM_PETSC(KSPGetConvergedReason(s.ksp, &reason));
  const char * text = nullptr;
  DM_PETSC(KSPGetConvergedReasonString(s.ksp, &text));
  result.iterations = solved ? static_cast<int>(its) : 0;
  result.converged = !solved || reason > 0;
  result.reason = solved ? (text ? text : "") : "the projection of the earlier solutions is exact";
  checkTrueResidual(s.matrix, s.b, s.x, s.relative_tolerance, result);
  Vector x(s.n_local);
  const PetscScalar * xs = nullptr;
  DM_PETSC(VecGetArrayRead(s.x, &xs));
  std::copy(xs, xs + s.n_local, x.data());
  DM_PETSC(VecRestoreArrayRead(s.x, &xs));
  return x;
}

namespace
{
/// What the callbacks of one SNES share.
struct NonlinearContext
{
  const NonlinearProblem & problem;
  LinearSolver & solver;
  const NonlinearSettings & settings;
  /// The scaled norm of the residual at the current iterate, which the line search lowers.
  double norm = 0.0;
  bool line_search_failed = false;
  bool domain_error = false;
};

Vector
toVector(Vec v)
{
  PetscInt n = 0;
  DM_PETSC(VecGetLocalSize(v, &n));
  Vector out(n);
  const PetscScalar * a = nullptr;
  DM_PETSC(VecGetArrayRead(v, &a));
  std::copy(a, a + n, out.data());
  DM_PETSC(VecRestoreArrayRead(v, &a));
  return out;
}

void
fromVector(const Vector & in, Vec v)
{
  PetscScalar * a = nullptr;
  DM_PETSC(VecGetArray(v, &a));
  std::copy(in.data(), in.data() + in.size(), a);
  DM_PETSC(VecRestoreArray(v, &a));
}

/// Run @p body, turning a C++ exception into a PETSc error that carries its message, so that it
/// does not cross the C frames of PETSc.  The message is kept and thrown again after the solve.
template <class Body>
PetscErrorCode
guarded(std::string & error, Body && body)
{
  try
  {
    body();
  }
  catch (const std::exception & e)
  {
    error = e.what();
    return PETSC_ERR_USER;
  }
  return PETSC_SUCCESS;
}

/// The error thrown by a callback during the current SNES solve.
thread_local std::string g_callback_error;

PetscErrorCode
formFunction(SNES snes, Vec x, Vec f, void * pointer)
{
  auto & c = *static_cast<NonlinearContext *>(pointer);
  return guarded(g_callback_error,
                 [&]
                 {
                   Vector r;
                   double norm = 0.0;
                   if (!c.problem.residual(toVector(x), r, norm))
                   {
                     c.domain_error = true;
                     DM_PETSC(SNESSetFunctionDomainError(snes));
                     return;
                   }
                   fromVector(r, f);
                 });
}

PetscErrorCode
formJacobian(SNES snes, Vec x, Mat, Mat, void * pointer)
{
  auto & c = *static_cast<NonlinearContext *>(pointer);
  return guarded(g_callback_error,
                 [&]
                 {
                   if (!c.problem.jacobian(toVector(x), c.solver))
                   {
                     c.domain_error = true;
                     DM_PETSC(SNESSetJacobianDomainError(snes));
                   }
                 });
}

PetscErrorCode
convergenceTest(SNES snes,
                PetscInt iteration,
                PetscReal,
                PetscReal,
                PetscReal,
                SNESConvergedReason * reason,
                void * pointer)
{
  auto & c = *static_cast<NonlinearContext *>(pointer);
  return guarded(g_callback_error,
                 [&]
                 {
                   Vec x;
                   DM_PETSC(SNESGetSolution(snes, &x));
                   PetscInt linear = 0;
                   DM_PETSC(SNESGetLinearSolveIterations(snes, &linear));
                   const IterationStatus status = c.problem.test(
                       static_cast<int>(iteration), toVector(x), static_cast<int>(linear), c.norm);
                   *reason = status == IterationStatus::converged  ? SNES_CONVERGED_USER
                             : status == IterationStatus::diverged ? SNES_DIVERGED_USER
                                                                   : SNES_CONVERGED_ITERATING;
                 });
}

/// Backtracking on the scaled norm of the residual, which measures each equation against the size
/// of its own terms.  The 2-norm that PETSc's own backtracking lowers adds equations in different
/// units.  The new state is X - a Y, with Y the Newton direction of PETSc.  The first trial a is 1
/// on the first step and 1 - gamma on the later ones, with gamma the relaxation.
PetscErrorCode
backtrack(SNESLineSearch line_search, void * pointer)
{
  auto & c = *static_cast<NonlinearContext *>(pointer);
  return guarded(g_callback_error,
                 [&]
                 {
                   Vec X, F, Y, W, G;
                   DM_PETSC(SNESLineSearchGetVecs(line_search, &X, &F, &Y, &W, &G));
                   SNES snes;
                   PetscInt step = 0;
                   DM_PETSC(SNESLineSearchGetSNES(line_search, &snes));
                   DM_PETSC(SNESGetIterationNumber(snes, &step));
                   double alpha = step == 0 ? 1.0 : 1.0 - c.settings.relaxation;
                   for (int k = 0; k <= c.settings.maximum_line_search_steps; ++k)
                   {
                     DM_PETSC(VecWAXPY(W, -alpha, Y, X));
                     Vector r;
                     double norm = std::numeric_limits<double>::infinity();
                     const bool admissible = c.problem.residual(toVector(W), r, norm);
                     if (admissible && std::isfinite(norm) && norm <= (1.0 - 1e-4 * alpha) * c.norm)
                     {
                       DM_PETSC(VecCopy(W, X));
                       fromVector(r, F);
                       PetscReal x_norm = 0, f_norm = 0, y_norm = 0;
                       DM_PETSC(VecNorm(X, NORM_2, &x_norm));
                       DM_PETSC(VecNorm(F, NORM_2, &f_norm));
                       DM_PETSC(VecNorm(Y, NORM_2, &y_norm));
                       DM_PETSC(
                           SNESLineSearchSetNorms(line_search, x_norm, f_norm, alpha * y_norm));
                       DM_PETSC(SNESLineSearchSetLambda(line_search, alpha));
                       DM_PETSC(SNESLineSearchSetReason(line_search, SNES_LINESEARCH_SUCCEEDED));
                       c.norm = norm;
                       return;
                     }
                     alpha *= 0.5;
                   }
                   c.line_search_failed = true;
                   DM_PETSC(SNESLineSearchSetReason(line_search, SNES_LINESEARCH_FAILED_REDUCT));
                 });
}

/// Relax every step but the first: the full step 1 - gamma of the Newton direction.
PetscErrorCode
relax(SNES snes, PetscInt step)
{
  void * pointer = nullptr;
  PetscFunctionBeginUser;
  PetscCall(SNESGetApplicationContext(snes, &pointer));
  const auto & c = *static_cast<NonlinearContext *>(pointer);
  SNESLineSearch line_search;
  PetscCall(SNESGetLineSearch(snes, &line_search));
  PetscCall(SNESLineSearchSetDamping(line_search, step == 0 ? 1.0 : 1.0 - c.settings.relaxation));
  PetscFunctionReturn(PETSC_SUCCESS);
}

} // namespace

NonlinearResult
solveNonlinear(const NonlinearProblem & problem,
               LinearSolver & solver,
               Vector & x,
               const NonlinearSettings & settings)
{
  initialize();
  LinearSolver::Impl & s = *solver._impl;
  NonlinearContext context{problem, solver, settings};
  g_callback_error.clear();
  // One database holds the options of the linear solver and those of the nonlinear solver, whose
  // prefixes differ: the blocks of a field split read theirs when they are set up, inside the solve.
  // The options of the nonlinear solver are the user's too, and are checked with the others.
  // They are introduced here, where the nonlinear solver is set up from them.
  const std::set<std::string> nonlinear = optionNames(settings.options);
  std::set<std::string> given = s.given;
  given.insert(nonlinear.begin(), nonlinear.end());
  const ScopedOptions scope(
      s.options + " " + settings.options, &given, &nonlinear, s.comm != PETSC_COMM_SELF);
  SNES snes;
  DM_PETSC(SNESCreate(s.comm, &snes));
  Vec state, residual;
  DM_PETSC(MatCreateVecs(s.matrix, &state, &residual));
  fromVector(x, state);
  DM_PETSC(SNESSetFunction(snes, residual, formFunction, &context));
  DM_PETSC(SNESSetJacobian(snes, s.matrix, s.matrix, formJacobian, &context));
  DM_PETSC(SNESSetKSP(snes, s.ksp));
  DM_PETSC(SNESSetType(snes, SNESNEWTONLS));
  // The test of the problem decides; the tolerances of PETSc's own test are not used.
  DM_PETSC(SNESSetTolerances(snes, 0.0, 0.0, 0.0, settings.maximum_iterations, 1000000000));
  DM_PETSC(SNESSetConvergenceTest(snes, convergenceTest, &context, nullptr));
  SNESLineSearch line_search;
  DM_PETSC(SNESGetLineSearch(snes, &line_search));
  if (settings.line_search)
  {
    DM_PETSC(SNESLineSearchSetType(line_search, SNESLINESEARCHSHELL));
    DM_PETSC(SNESLineSearchShellSetApply(line_search, backtrack, &context));
  }
  else
  {
    // The full step: PETSc 3.26 renamed the line search "basic" to "none".
#if PETSC_VERSION_GE(3, 26, 0)
    DM_PETSC(SNESLineSearchSetType(line_search, SNESLINESEARCHNONE));
#else
    DM_PETSC(SNESLineSearchSetType(line_search, SNESLINESEARCHBASIC));
#endif
  }
  if (!settings.line_search && settings.relaxation != 0.0)
  {
    DM_PETSC(SNESSetApplicationContext(snes, &context));
    DM_PETSC(SNESSetUpdate(snes, relax));
  }
  DM_PETSC(SNESKSPSetUseEW(snes, settings.eisenstat_walker ? PETSC_TRUE : PETSC_FALSE));
  // The user's options of the nonlinear solver come last and win.  Without them the solver keeps
  // the settings above, and the Krylov solver, set up already, is not configured again.
  if (!settings.options.empty())
    DM_PETSC(SNESSetFromOptions(snes));
  // A failure returns its code without PETSc's trace on the standard error: the message of the
  // exception, or PETSc's own, is thrown below.
  DM_PETSC(PetscPushErrorHandler(PetscReturnErrorHandler, nullptr));
  const PetscErrorCode code = SNESSolve(snes, nullptr, state);
  PetscPopErrorHandler();
  if (code != PETSC_SUCCESS)
  {
    const std::string error = g_callback_error;
    VecDestroy(&state);
    VecDestroy(&residual);
    // The KSP belongs to the LinearSolver: the SNES gives up its reference only.
    SNESDestroy(&snes);
    if (!error.empty())
      throw std::runtime_error(error);
    check(code, "SNESSolve");
  }
  NonlinearResult result;
  SNESConvergedReason reason;
  DM_PETSC(SNESGetConvergedReason(snes, &reason));
  const char * text = nullptr;
  DM_PETSC(SNESGetConvergedReasonString(snes, &text));
  PetscInt iterations = 0, linear = 0;
  DM_PETSC(SNESGetIterationNumber(snes, &iterations));
  DM_PETSC(SNESGetLinearSolveIterations(snes, &linear));
  result.converged = reason > 0;
  result.reason = text ? text : "";
  result.iterations = static_cast<int>(iterations);
  result.linear_iterations = static_cast<int>(linear);
  result.linear_solve_failed = reason == SNES_DIVERGED_LINEAR_SOLVE;
  if (result.linear_solve_failed)
  {
    // The reason of the Krylov solver, which says how the linear solve failed.
    const char * linear_text = nullptr;
    DM_PETSC(KSPGetConvergedReasonString(s.ksp, &linear_text));
    PetscInt linear_iterations = 0;
    DM_PETSC(KSPGetIterationNumber(s.ksp, &linear_iterations));
    result.reason = std::string(linear_text ? linear_text : "") + ", " +
                    std::to_string(linear_iterations) + " iterations";
  }
  result.line_search_failed = context.line_search_failed || reason == SNES_DIVERGED_LINE_SEARCH;
  result.domain_error = context.domain_error || reason == SNES_DIVERGED_FUNCTION_DOMAIN ||
                        reason == SNES_DIVERGED_JACOBIAN_DOMAIN;
  x = toVector(state);
  VecDestroy(&state);
  VecDestroy(&residual);
  SNESDestroy(&snes);
  return result;
}

} // namespace petsc
} // namespace dualmesh
