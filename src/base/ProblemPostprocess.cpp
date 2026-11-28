// SPDX-License-Identifier: LGPL-2.1-or-later
//
// Post-processing: reactions (secondary variables), sampling, centroid
// quantities, integrals, and VTK output.
#include "dualmesh/base/Problem.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>

namespace dualmesh
{

std::vector<double>
Problem::localValues(const Element & el) const
{
  const int nv = numVariables();
  std::vector<double> loc(numLocalDofs(el));
  for (int k = 0; k < el.numNodes(); ++k)
    for (int v = 0; v < nv; ++v)
    {
      const int i = localDofIndex(el, k, v);
      if (i >= 0)
        loc[i] = _U[dof(el.nodes[k], v)];
    }
  return loc;
}

void
Problem::evaluateAt(QpContext & ctx,
                    Index e,
                    MappedPoint & mp,
                    const std::vector<double> & local) const
{
  const auto & el = _mesh->element(e);
  if (_mixed_order)
    mapCornerShape(el, mp);
  fillContext(ctx, el, mp, local, nullptr, nullptr, 0);
  ctx.x = mp.x;
  ctx.element = e;
  ctx.block = el.block;
  evaluateProperties(ctx);
}

std::vector<std::pair<Index, double>>
Problem::boundaryOutflow(const std::string & var,
                         const std::string & boundary,
                         const std::vector<char> * owned) const
{
  const int v = variableIndex(var);
  if (_last_folded_residual.size() != numDofs())
    throw InputError("The flow through a boundary is available after a solve.");
  // Where the boundary prescribes the value the flow is the reaction: the residual of the
  // equation there, which is what the condition supplies, less what the integrated conditions
  // add there.  Everywhere it has what the integrated conditions of the boundary add.  Both are
  // taken out of the body.  A node that the condition of another boundary holds (a corner) has
  // the reaction of that boundary only.
  const auto on = [&](const std::vector<std::string> & names)
  { return std::find(names.begin(), names.end(), boundary) != names.end(); };
  bool held = false;
  for (const auto & bc : _nbcs)
    held = held || (bc->variable() == v && on(bc->boundaries()));
  std::map<Index, double> out;
  const std::vector<char> fixed = constrainedDofs();
  // The equations of periodic copies and hanging nodes belong to their primaries, as in the solve,
  // so a held primary carries their share of the reaction.
  const Vector & residual = _last_folded_residual;
  for (Index n : _mesh->boundaryNodes(boundary))
  {
    const Index d = dof(n, v);
    out[n] = held && fixed[d] && !isDependent(d) && (!owned || (*owned)[n]) ? -residual[d] : 0.0;
  }
  // The flux of each integrated condition of the boundary, as the assembly adds it to the
  // residual.
  const int nv = numVariables();
  const AssemblyOptions steady;
  ThreadScratch scratch;
  scratch.ctx.dim = _mesh->spaceDimension();
  scratch.ctx.time = _time;
  // A node set (a support at a point) has no sides to integrate over.
  static const std::vector<Side> no_sides;
  const bool sides =
      _mesh->sidesets().count(boundary) > 0 || _mesh->nodesets().count(boundary) == 0;
  for (std::size_t index = 0; index < _ibcs.size(); ++index)
  {
    const IntegratedBC & bc = *_ibcs[index];
    if (bc.isConstraint() || bc.variable() != v || !on(bc.boundaries()))
      continue;
    if (dynamic_cast<const InterfaceBC *>(&bc))
      throw InputError("The flow through '" + boundary +
                       "' is not available: an interface condition acts on it, and the flow "
                       "across an interface is not computed.");
    for (const Side & side : sides ? _mesh->sideset(boundary) : no_sides)
    {
      const Element & el = _mesh->element(side.first);
      if (!bc.activeOnBlock(el.block))
        continue;
      gatherLocal(scratch, el, _U, steady);
      conditionResidual(bc, static_cast<unsigned>(index), side, 1.0, steady, 0, scratch);
      for (std::size_t i = 0; i < scratch.dofs.size(); ++i)
        if (scratch.touched[i])
          out[scratch.dofs[i] / nv] += scratch.Rloc[i].value();
    }
  }
  // The forces of a constraint (contact) on the boundary: what it adds to the residual of the
  // equations there.
  for (const auto & bc : _ibcs)
  {
    if (!bc->isConstraint() || !on(bc->constraintBoundaries()))
      continue;
    Vector forces = Vector::Zero(numDofs());
    bc->assembleConstraint(*this, _U, nullptr, forces, nullptr, nullptr);
    for (auto & [n, q] : out)
      q += forces[dof(n, v)];
  }
  return {out.begin(), out.end()};
}

double
Problem::totalOutflow(const std::string & var, const std::string & boundary) const
{
  double s = 0;
  for (const auto & [n, q] : boundaryOutflow(var, boundary))
    s += q;
  return s;
}

std::vector<double>
Problem::sample(const std::string & var, const std::vector<Point> & points) const
{
  const int v = variableIndex(var);
  PointLocator loc(*_mesh);
  std::vector<double> out;
  MappedPoint mp;
  for (const auto & p : points)
  {
    Index e;
    Point xi;
    if (!loc.locate(p, e, xi, 1e-8))
    {
      out.push_back(std::numeric_limits<double>::quiet_NaN());
      continue;
    }
    const auto & el = _mesh->element(e);
    mapPoint(*_mesh, el, xi, mp);
    double s = 0;
    for (int k = 0; k < el.numNodes(); ++k)
      s += mp.N[k] * _U[dof(el.nodes[k], v)];
    out.push_back(s);
  }
  return out;
}

std::vector<Point>
Problem::sampleGradient(const std::string & var, const std::vector<Point> & points) const
{
  const int v = variableIndex(var);
  PointLocator loc(*_mesh);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<Point> out;
  MappedPoint mp;
  for (const auto & p : points)
  {
    Index e;
    Point xi;
    if (!loc.locate(p, e, xi, 1e-8))
    {
      out.push_back(Point{nan, nan, nan});
      continue;
    }
    const auto & el = _mesh->element(e);
    mapPoint(*_mesh, el, xi, mp);
    Point g{0, 0, 0};
    for (int k = 0; k < el.numNodes(); ++k)
      g = g + _U[dof(el.nodes[k], v)] * mp.dN[k];
    out.push_back(g);
  }
  return out;
}

std::vector<Point>
Problem::gradientAtCentroids(const std::string & var) const
{
  const int v = variableIndex(var);
  std::vector<Point> out;
  MappedPoint mp;
  for (Index e = 0; e < numIntegratedElements(); ++e)
  {
    const auto & el = _mesh->element(e);
    mapPoint(*_mesh, el, ReferenceElement::get(el.type).centroid(), mp);
    Point g{0, 0, 0};
    for (int k = 0; k < el.numNodes(); ++k)
      g = g + _U[dof(el.nodes[k], v)] * mp.dN[k];
    out.push_back(g);
  }
  return out;
}

std::vector<double>
Problem::errorIndicator(const std::string & var) const
{
  const int v = variableIndex(var);
  const Index nn = _mesh->numNodes();
  const int dim = _mesh->spaceDimension();
  std::vector<Point> recovered(nn, Point{0, 0, 0});
  std::vector<double> weight(nn, 0.0);

  QuadratureSpec rule;
  rule.points = 3;
  std::vector<IntegrationPoint> points;
  MappedPoint mp;

  // Pass one: the weighted average of the element gradients at every node.
  // The weight of an element at a node is the measure of the part of the
  // element that belongs to that node's control domain, which is the natural
  // weight here because it is exactly the volume the node is responsible for.
  for (Index e = 0; e < numIntegratedElements(); ++e)
  {
    const auto & el = _mesh->element(e);
    // An element without control domains shares each point equally among its nodes, which keeps
    // the weights positive (the corner shape functions of Quad8 integrate to negative values).
    const bool dual = ReferenceElement::get(el.type).hasControlDomains();
    buildElementPoints(*_mesh, e, dual, PointSet::Volume, rule, points);
    std::vector<double> share(el.numNodes(), 0.0);
    std::vector<Point> gradient(el.numNodes(), Point{0, 0, 0});
    for (const auto & p : points)
    {
      mapPoint(*_mesh, el, p.xi, mp);
      Point g{0, 0, 0};
      for (int k = 0; k < el.numNodes(); ++k)
        g = g + _U[dof(el.nodes[k], v)] * mp.dN[k];
      if (dual)
      {
        share[p.owner] += p.weight;
        gradient[p.owner] = gradient[p.owner] + p.weight * g;
        continue;
      }
      const double w = p.weight / el.numNodes();
      for (int k = 0; k < el.numNodes(); ++k)
      {
        share[k] += w;
        gradient[k] = gradient[k] + w * g;
      }
    }
    for (int k = 0; k < el.numNodes(); ++k)
    {
      if (share[k] <= 0)
        continue;
      recovered[el.nodes[k]] = recovered[el.nodes[k]] + gradient[k];
      weight[el.nodes[k]] += share[k];
    }
  }
  // A node shared by several processes takes the elements of all of them.
  std::vector<double> sums(static_cast<std::size_t>(4 * nn));
  for (Index n = 0; n < nn; ++n)
  {
    for (int i = 0; i < 3; ++i)
      sums[static_cast<std::size_t>(4 * n + i)] = recovered[n][i];
    sums[static_cast<std::size_t>(4 * n + 3)] = weight[n];
  }
  parallel().addAtNodes(sums.data(), 4);
  for (Index n = 0; n < nn; ++n)
  {
    for (int i = 0; i < 3; ++i)
      recovered[n][i] = sums[static_cast<std::size_t>(4 * n + i)];
    weight[n] = sums[static_cast<std::size_t>(4 * n + 3)];
  }
  for (Index n = 0; n < nn; ++n)
    if (weight[n] > 0)
      recovered[n] = (1.0 / weight[n]) * recovered[n];

  // Pass two: the norm of the difference, element by element.
  std::vector<double> out(_mesh->numElements(), 0.0);
  for (Index e = 0; e < numIntegratedElements(); ++e)
  {
    const auto & el = _mesh->element(e);
    buildElementPoints(*_mesh, e, false, PointSet::Volume, rule, points);
    double sum = 0;
    for (const auto & p : points)
    {
      mapPoint(*_mesh, el, p.xi, mp);
      Point computed{0, 0, 0}, smooth{0, 0, 0};
      for (int k = 0; k < el.numNodes(); ++k)
      {
        computed = computed + _U[dof(el.nodes[k], v)] * mp.dN[k];
        smooth = smooth + mp.N[k] * recovered[el.nodes[k]];
      }
      double square = 0;
      for (int i = 0; i < dim; ++i)
        square += (smooth[i] - computed[i]) * (smooth[i] - computed[i]);
      sum += p.weight * square * coordFactor(mp.x);
    }
    out[e] = std::sqrt(std::max(sum, 0.0));
  }
  return out;
}

Problem::ErrorNorms
Problem::errorNorms(const std::string & var,
                    const Function & exact,
                    const std::array<const Function *, 3> & exact_gradient,
                    int quadrature_points) const
{
  const int v = variableIndex(var);
  const bool want_h1 = exact_gradient[0] && exact_gradient[1] && exact_gradient[2];
  int order = 1;
  for (const auto & el : _mesh->elements())
    if (elementIsQuadratic(el.type))
      order = 2;
  // The squared error of a degree-p interpolant against a smooth function is,
  // to leading order, a polynomial of degree 2p + 2 on each element.  A Gauss
  // rule with n points per direction integrates degree 2n - 1 exactly, so
  // n = p + 2 already over-integrates the leading term; the collapsed rules
  // of simplices, prisms and pyramids carry their own extra point for the
  // Jacobian of the collapse.  More points change the norms only in digits
  // far below the discretisation error.
  QuadratureSpec rule;
  rule.points = quadrature_points > 0 ? quadrature_points : order + 2;

  // The sum is split over threads when every function may be called
  // concurrently; a Python callable keeps it on one thread.
  bool concurrent = exact.threadSafe();
  for (const auto * g : exact_gradient)
    concurrent = concurrent && (!g || g->threadSafe());
  int nthreads = 1;
#ifdef _OPENMP
  if (concurrent)
    nthreads = std::max(1, _num_threads > 0 ? _num_threads : omp_get_max_threads());
#endif
  const Index ne = numIntegratedElements();
  if (ne < 64)
    nthreads = 1;

  // The elements are split into one contiguous part per thread, each summed in its own slot and
  // the parts added in order, so the norms are the same to the last bit in every run with the
  // same number of threads, whatever team the runtime gives (see Problem::assembleElements).
  const int parts = nthreads;
  std::vector<double> part_l2(static_cast<std::size_t>(parts), 0.0);
  std::vector<double> part_h1(static_cast<std::size_t>(parts), 0.0);
  std::vector<std::string> failures(static_cast<std::size_t>(parts));
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1) num_threads(parts) if (parts > 1)
#endif
  for (int part = 0; part < parts; ++part)
  {
    const auto slot = static_cast<std::size_t>(part);
    std::vector<IntegrationPoint> points;
    MappedPoint mp;
    // The sums of the part, kept on its thread and stored once at the end.
    double l2 = 0.0, h1 = 0.0;
    try
    {
      for (Index e = ne * part / parts; e < ne * (part + 1) / parts; ++e)
      {
        const auto & el = _mesh->element(e);
        buildElementPoints(*_mesh, e, false, PointSet::Volume, rule, points);
        for (const auto & p : points)
        {
          mapPoint(*_mesh, el, p.xi, mp);
          double uh = 0;
          Point gh{0, 0, 0};
          for (int k = 0; k < el.numNodes(); ++k)
          {
            const double U = _U[dof(el.nodes[k], v)];
            uh += mp.N[k] * U;
            gh = gh + U * mp.dN[k];
          }
          const double w = p.weight * coordFactor(mp.x);
          const double diff = uh - exact.value(mp.x, _time);
          l2 += w * diff * diff;
          if (want_h1)
            for (int d = 0; d < 3; ++d)
            {
              const double gd = gh[d] - exact_gradient[d]->value(mp.x, _time);
              h1 += w * gd * gd;
            }
        }
      }
      part_l2[slot] = l2;
      part_h1[slot] = h1;
    }
    catch (const std::exception & ex)
    {
      failures[slot] = ex.what();
    }
  }
  for (const std::string & failure : failures)
    if (!failure.empty())
      throw InputError(failure);
  double l2 = 0, h1 = 0;
  for (int part = 0; part < parts; ++part)
  {
    l2 += part_l2[static_cast<std::size_t>(part)];
    h1 += part_h1[static_cast<std::size_t>(part)];
  }
  ErrorNorms out;
  out.l2 = std::sqrt(l2);
  out.h1_seminorm = want_h1 ? std::sqrt(h1) : std::numeric_limits<double>::quiet_NaN();
  return out;
}

std::vector<std::vector<double>>
Problem::propertyAtCentroids(const std::string & property)
{
  initialize();
  const int id = _props.id(property);
  const int nc = _props.components(property);
  std::vector<std::vector<double>> out;
  MappedPoint mp;
  QpContext ctx;
  ctx.dim = _mesh->spaceDimension();
  ctx.time = _time;
  for (Index e = 0; e < numIntegratedElements(); ++e)
  {
    const auto & el = _mesh->element(e);
    mapPoint(*_mesh, el, ReferenceElement::get(el.type).centroid(), mp);
    ctx.state_owner = e;
    ctx.state_key = kCentroidStateKey;
    evaluateAt(ctx, e, mp, localValues(el));
    std::vector<double> row(nc);
    for (int c = 0; c < nc; ++c)
      row[c] = ctx.property(id, c).value();
    out.push_back(row);
  }
  return out;
}

std::vector<std::vector<double>>
Problem::propertyAtPoints(const std::string & property, const std::vector<Point> & points)
{
  initialize();
  const int id = _props.id(property);
  const int nc = _props.components(property);
  PointLocator locator(*_mesh);
  std::vector<std::vector<double>> out;
  MappedPoint mp;
  QpContext ctx;
  ctx.dim = _mesh->spaceDimension();
  ctx.time = _time;
  for (const auto & p : points)
  {
    Index e;
    Point xi;
    if (!locator.locate(p, e, xi, 1e-8))
    {
      out.emplace_back(nc, std::numeric_limits<double>::quiet_NaN());
      continue;
    }
    const auto & el = _mesh->element(e);
    mapPoint(*_mesh, el, xi, mp);
    // A property with a history takes the average committed history of the element.
    ctx.state_owner = e;
    ctx.state_key = kCentroidStateKey;
    evaluateAt(ctx, e, mp, localValues(el));
    std::vector<double> row(nc);
    for (int c = 0; c < nc; ++c)
      row[c] = ctx.property(id, c).value();
    out.push_back(row);
  }
  return out;
}

std::vector<Point>
Problem::kernelFluxAtCentroids(const std::string & kernel)
{
  auto k = std::dynamic_pointer_cast<Kernel>(object(kernel));
  if (!k)
    throw InputError("'" + kernel + "' is not a kernel.");
  std::vector<Point> out;
  centroidContexts(
      [&](QpContext & ctx, int block)
      {
        ADVector3 F{ADReal(0.0), ADReal(0.0), ADReal(0.0)};
        if (k->hasFlux() && k->activeOnBlock(block))
          k->computeFlux(ctx, F);
        out.push_back({F[0].value(), F[1].value(), F[2].value()});
      });
  return out;
}

void
Problem::centroidContexts(const std::function<void(QpContext &, int)> & visit)
{
  initialize();
  MappedPoint mp;
  QpContext ctx;
  ctx.dim = _mesh->spaceDimension();
  ctx.time = _time;
  for (Index e = 0; e < numIntegratedElements(); ++e)
  {
    const auto & el = _mesh->element(e);
    mapPoint(*_mesh, el, ReferenceElement::get(el.type).centroid(), mp);
    ctx.state_owner = e;
    ctx.state_key = kCentroidStateKey;
    evaluateAt(ctx, e, mp, localValues(el));
    visit(ctx, el.block);
  }
}

double
Problem::integrate(const std::string & var) const
{
  const int v = variableIndex(var);
  QuadratureSpec g;
  g.points = 3;
  double total = 0;
  MappedPoint mp;
  std::vector<IntegrationPoint> pts;
  for (Index e = 0; e < numIntegratedElements(); ++e)
  {
    const auto & el = _mesh->element(e);
    buildElementPoints(*_mesh, e, false, PointSet::Volume, g, pts);
    for (const auto & ip : pts)
    {
      mapPoint(*_mesh, el, ip.xi, mp);
      double s = 0;
      for (int k = 0; k < el.numNodes(); ++k)
        s += mp.N[k] * _U[dof(el.nodes[k], v)];
      total += s * ip.weight * coordFactor(mp.x);
    }
  }
  return total;
}

std::vector<double>
Problem::elementIntegrals(const std::string & var) const
{
  const int v = var.empty() ? -1 : variableIndex(var);
  std::vector<double> out(_mesh->numElements(), 0.0);
  QuadratureSpec g;
  g.points = 3;
  MappedPoint mp;
  std::vector<IntegrationPoint> pts;
  for (Index e = 0; e < numIntegratedElements(); ++e)
  {
    const auto & el = _mesh->element(e);
    buildElementPoints(*_mesh, e, false, PointSet::Volume, g, pts);
    double total = 0;
    for (const auto & ip : pts)
    {
      mapPoint(*_mesh, el, ip.xi, mp);
      double s = v < 0 ? 1.0 : 0.0;
      for (int k = 0; v >= 0 && k < el.numNodes(); ++k)
        s += mp.N[k] * _U[dof(el.nodes[k], v)];
      total += s * ip.weight * coordFactor(mp.x);
    }
    out[e] = total;
  }
  return out;
}

double
Problem::boundaryArea(const std::vector<std::string> & boundaries) const
{
  if (!_global_boundary_areas.empty())
  {
    // Side sets do not overlap in the inputs this is used for, so the measures
    // of several side sets add.
    double total = 0.0;
    for (const auto & name : boundaries)
    {
      const auto it = _global_boundary_areas.find(name);
      if (it == _global_boundary_areas.end())
        throw InputError("Unknown side set '" + name + "'.");
      total += it->second;
    }
    return total;
  }
  for (const auto & name : boundaries)
    if (!_mesh->sidesets().count(name))
      throw InputError("Unknown side set '" + name + "'." +
                       didYouMean(name,
                                  [this]
                                  {
                                    std::vector<std::string> n;
                                    for (const auto & [k, v] : _mesh->sidesets())
                                      n.push_back(k);
                                    return n;
                                  }()));
  return sidesetMeasure(*_mesh, boundaries, _coord);
}

double
Problem::normalIntegral(const std::vector<std::string> & components,
                        const std::string & boundary) const
{
  std::vector<int> vars;
  for (const auto & c : components)
    vars.push_back(variableIndex(c));
  QuadratureSpec g;
  g.points = 3;
  double total = 0;
  MappedPoint mp;
  std::vector<IntegrationPoint> pts;
  for (const auto & side : _mesh->sideset(boundary))
  {
    const auto & el = _mesh->element(side.first);
    buildSidePoints(*_mesh, side, false, g, pts);
    for (const auto & ip : pts)
    {
      mapPoint(*_mesh, el, ip.xi, mp);
      for (std::size_t d = 0; d < vars.size(); ++d)
      {
        double u = 0;
        for (int k = 0; k < el.numNodes(); ++k)
          u += mp.N[k] * _U[dof(el.nodes[k], vars[d])];
        total += u * ip.area[d] * coordFactor(mp.x);
      }
    }
  }
  return total;
}

double
Problem::boundaryFluxIntegral(const std::string & kernel, const std::string & boundary)
{
  initialize();
  auto k = std::dynamic_pointer_cast<Kernel>(object(kernel));
  if (!k)
    throw InputError("'" + kernel + "' is not a kernel.");
  QuadratureSpec g;
  g.points = 3;
  // An advective face flux of DMCDM is taken at the points of the boundary faces of the control
  // volumes, where both sides are the node whose control volume the face bounds: the flux m u_f
  // that leaves, with the face value its scheme takes there (the assembly adds m (u_f - u_C), and
  // the mass flux carries the rest out at the node values).
  const auto * advection = dynamic_cast<const AdvectiveKernel *>(k.get());
  const bool dual_advective = isDual() && advection && advection->usesFaceSides();
  if (dual_advective)
    g = k->quadrature();
  double total = 0;
  MappedPoint mp;
  QpContext ctx;
  ctx.dim = _mesh->spaceDimension();
  ctx.time = _time;
  std::vector<IntegrationPoint> pts;
  for (const auto & side : _mesh->sideset(boundary))
  {
    const auto & el = _mesh->element(side.first);
    if (!k->activeOnBlock(el.block))
      continue;
    buildSidePoints(*_mesh, side, dual_advective, g, pts, _coord);
    const auto loc = localValues(el);
    for (const auto & ip : pts)
    {
      mapPoint(*_mesh, el, ip.xi, mp);
      if (_mixed_order)
        mapCornerShape(el, mp);
      fillContext(ctx, el, mp, loc, nullptr, nullptr, 0);
      ctx.x = mp.x;
      ctx.element = side.first;
      ctx.block = el.block;
      ctx.normal = (1.0 / ip.weight) * ip.area;
      ctx.on_boundary = true;
      if (dual_advective)
      {
        const Point & x = _mesh->node(el.nodes[ip.owner]);
        setFaceSides(ctx, loc, 0, ip.owner, ip.owner, x, x);
      }
      evaluateProperties(ctx);
      ADVector3 F{ADReal(0.0), ADReal(0.0), ADReal(0.0)};
      k->computeFlux(ctx, F);
      // The flux through the unit normal times the measure of the point, as the assembly
      // weighs it (a lumped point carries the coordinate factor in its measure).
      total += (F[0].value() * ctx.normal[0] + F[1].value() * ctx.normal[1] +
                F[2].value() * ctx.normal[2]) *
               pointMeasure(ip, coordFactor(mp.x));
    }
  }
  return total;
}

void
Problem::writeVTU(const std::string & filename,
                  const std::vector<std::string> & cell_properties,
                  const std::vector<std::string> & fields)
{
  for (const auto & name : fields)
    if (!hasVariable(name))
    {
      std::string names;
      for (const auto & v : _vars)
        names += " " + v.name;
      throw InputError("The output field '" + name +
                       "' is not a variable. The variables are:" + names + ".");
    }
  const auto written = [&](const Variable & v)
  { return fields.empty() || std::find(fields.begin(), fields.end(), v.name) != fields.end(); };
  // The unit is an attribute of the data array: ParaView and VisIt read the
  // array and do not use the attribute.
  const auto unit = [](const Variable & v)
  { return v.unit.empty() ? std::string() : " units=\"" + v.unit + "\""; };
  std::ofstream f(filename);
  if (!f)
    throw InputError("Cannot open '" + filename + "' for writing.");
  const auto & m = *_mesh;
  // The ghost elements of a distributed run belong to another process's file.
  const Index ne = numIntegratedElements();
  f << std::setprecision(12);
  f << "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" "
       "byte_order=\"LittleEndian\">\n<UnstructuredGrid>\n";
  f << "<Piece NumberOfPoints=\"" << m.numNodes() << "\" NumberOfCells=\"" << ne << "\">\n";
  f << "<PointData>\n";
  for (const auto & v : _vars)
  {
    if (!written(v))
      continue;
    f << "<DataArray type=\"Float64\" Name=\"" << v.name << "\"" << unit(v)
      << " format=\"ascii\">\n";
    for (Index n = 0; n < m.numNodes(); ++n)
      f << _U[dof(n, v.index)] << "\n";
    f << "</DataArray>\n";
  }
  f << "</PointData>\n<CellData>\n";
  f << "<DataArray type=\"Int32\" Name=\"block\" format=\"ascii\">\n";
  for (Index e = 0; e < ne; ++e)
    f << m.element(e).block << "\n";
  f << "</DataArray>\n";
  for (const auto & prop : cell_properties)
  {
    const auto vals = propertyAtCentroids(prop);
    const int nc = vals.empty() ? 1 : static_cast<int>(vals[0].size());
    f << "<DataArray type=\"Float64\" Name=\"" << prop << "\" NumberOfComponents=\"" << nc
      << "\" format=\"ascii\">\n";
    for (Index e = 0; e < ne && e < static_cast<Index>(vals.size()); ++e)
    {
      for (double x : vals[e])
        f << x << " ";
      f << "\n";
    }
    f << "</DataArray>\n";
  }
  f << "</CellData>\n<Points>\n<DataArray type=\"Float64\" NumberOfComponents=\"3\" "
       "format=\"ascii\">\n";
  for (const auto & p : m.nodes())
    f << p[0] << " " << p[1] << " " << p[2] << "\n";
  f << "</DataArray>\n</Points>\n<Cells>\n";
  f << "<DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">\n";
  for (Index e = 0; e < ne; ++e)
  {
    const auto & el = m.element(e);
    for (int k = 0; k < el.numNodes(); ++k)
      f << el.nodes[k] << " ";
    f << "\n";
  }
  f << "</DataArray>\n<DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">\n";
  Index off = 0;
  for (Index e = 0; e < ne; ++e)
  {
    off += m.element(e).numNodes();
    f << off << "\n";
  }
  f << "</DataArray>\n<DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n";
  for (Index e = 0; e < ne; ++e)
    f << vtkCellType(m.element(e).type) << "\n";
  f << "</DataArray>\n</Cells>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n";
}

std::string
Problem::summary() const
{
  std::ostringstream os;
  os << "Problem: method " << (_method == Method::DualMesh ? "dual mesh (DMCDM)" : "finite element")
     << ", coordinates "
     << (_coord == CoordinateSystem::Cartesian
             ? "Cartesian"
             : (_coord == CoordinateSystem::Axisymmetric ? "axisymmetric" : "spherical"))
     << "\n";
  os << _mesh->summary();
  os << "  variables:";
  for (const auto & v : _vars)
    os << " " << v.name;
  os << "\n  objects:\n";
  for (const auto & [n, o] : _by_name)
    os << "    " << n << " (" << o->type() << ")\n";
  os << "  degrees of freedom: " << numDofs() << "\n";
  return os.str();
}

} // namespace dualmesh
