// SPDX-License-Identifier: LGPL-2.1-or-later
//
// Solid mechanics module, structural members: beams, axisymmetric circular
// plates, rectangular plates, trusses and shells, including functionally graded
// (through-thickness graded) sections, the thermal strain and the von Karman
// geometric nonlinearity.  The beams, the plates and the shells share one
// section law (MaterialSection).
//
// These are the reduced theories of solid mechanics: a beam or a plate is a
// three-dimensional elastic body whose kinematics have been restricted by an
// assumption about how the displacement varies through the thickness, and
// whose equilibrium equations have been integrated through it.  They are the
// structural part of the module whose continuum elasticity is in
// SolidMechanics.cpp.
//
// All models are written as systems of second-order equations, which is what
// the dual mesh control domain method requires, so every equation takes the
// canonical form -div F + S = 0 and is discretized by the same machinery as
// the scalar problems.  A kernel added without 'variable' is added once per
// variable of the model, and each instance works out which equation it
// represents from the variable it is attached to.
//
// Shear locking is avoided as in the book: the transverse shear terms
// (phi + dw/dx) are evaluated at the centre of the primal element (selective
// reduced integration), which `quadrature = midpoint` with
// `integration = reduced` gives.  The structural formulations of the
// Python front end (dualmesh.physics.solid.structures) add each model as a
// `shear_treatment = exclude` instance and a reduced `shear_treatment = only`
// one.
#include "dualmesh/base/Factory.h"
#include "dualmesh/base/FieldExpression.h"
#include "dualmesh/base/Kernel.h"
#include "dualmesh/base/Problem.h"
#include "dualmesh/core/Coordinates.h"
#include "dualmesh/mesh/ReferenceElement.h"
#include "dualmesh/modules/SolidMechanics.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace dualmesh
{

namespace
{

/// The section stiffnesses at an integration point, with Abar = (D A - B^2)/D and Bbar = B/D of
/// the mixed models, and the thermal force and moment, the integrals of the thermal stress
/// through the thickness.  B_size and MT_size are the sums of the magnitudes of the terms of the
/// integrals B and M_T, which cancel in a section symmetric about its mid-surface, so that B and
/// M_T hold their round-off there in place of zero (0 for a section that does not integrate).
struct Section
{
  ADReal A, B, D, S, Abar, Bbar;
  ADReal NT = 0.0, MT = 0.0;
  double B_size = 0.0, MT_size = 0.0;
};

/// The normal of a beam or a plate, whose mesh lies along x or in the plane z = 0.
constexpr Point kUp{0.0, 0.0, 1.0};

/// The section of a beam, a plate or a shell given by its material: the law of an isotropic,
/// linear elastic material with the thermal strain alpha (T - T_0), integrated through the
/// thickness at Gauss points.  A plate or a shell section is per unit width, in plane stress,
/// so its stiffnesses carry 1/(1 - nu^2) and its thermal stress is E alpha (T - T_0)/(1 - nu).
/// The law is evaluated at the point x + z n through the thickness, with x the integration point
/// on the mid-surface, n its unit normal and z the height above it, so that a modulus or an
/// expansion coefficient that varies through the thickness (a functionally graded section) or
/// with the fields enters the stiffnesses exactly.
class MaterialSection
{
public:
  /// The parameters of the integration through the thickness and of the thermal strain.
  static void addParams(InputParameters & p)
  {
    p.addOptional("through_thickness_points",
                  ParameterKind::Integer,
                  8L,
                  "Number of Gauss points through the thickness of a section given by its "
                  "material, 1 to 20. Default 8, which integrates exactly a modulus that is a "
                  "polynomial of degree up to 13 in z.");
    p.addOptional("temperature",
                  ParameterKind::String,
                  std::string(""),
                  "Name of the temperature variable T (K) of a thermal strain alpha (T - T_0), "
                  "uniform through the thickness, which the section integrates into the thermal "
                  "force N_T and the thermal moment M_T. It needs the section given by its "
                  "material. Default none: no thermal strain.");
    p.addOptional("linear_expansion_coefficient",
                  ParameterKind::Function,
                  0.0,
                  "Linear expansion coefficient alpha (1/K) of the thermal strain alpha(T) (T - "
                  "T_0), the secant (mean) coefficient between T_0 and T, as in "
                  "thermal_expansion_eigenstrain: a constant, a function, or an expression of the "
                  "temperature, the other fields and the coordinates, in which z (m) is the "
                  "height above the mid-surface. Default 0: no thermal strain.");
    p.addOptional("stress_free_temperature",
                  ParameterKind::Real,
                  std::monostate{},
                  "Temperature T_0 (K) at which the section is free of thermal strain. Required "
                  "with 'temperature', because no value is right for every problem.");
  }

  /// Set up the law of @p params (Young_modulus, shear_correction_factor and the parameters of
  /// addParams) for the object @p owner.  A @p plate section (of a plate or a shell) is per unit
  /// width, with the thickness @p height.  A beam section is the rectangle @p width x @p height,
  /// or, with @p area > 0, a homogeneous section of that area and second moment @p inertia.  A
  /// section with @p shear has the transverse shear stiffness K_s G of Poisson's ratio @p nu.
  void setup(const Problem & problem,
             const InputParameters & params,
             const std::string & owner,
             bool plate,
             bool shear,
             double nu,
             double width,
             double height,
             double area,
             double inertia)
  {
    _plate = plate;
    _shear = shear;
    _nu = nu;
    _area = area;
    _inertia = inertia;
    _E.setup(problem, params, "Young_modulus", owner);
    _kappa = params.getReal("shear_correction_factor");
    const std::string temperature = params.getString("temperature");
    _T = -1;
    if (!temperature.empty())
    {
      _T = problem.variableIndex(temperature);
      _alpha.setup(problem, params, "linear_expansion_coefficient", owner);
      if (!params.isSet("stress_free_temperature"))
        throw InputError("'" + owner +
                         "': give 'stress_free_temperature', the temperature at which the "
                         "section is free of thermal strain, with 'temperature'.");
      _T0 = params.getReal("stress_free_temperature");
    }
    const long n = params.getInt("through_thickness_points");
    if (n < 1 || n > 20)
      throw InputError("'" + owner + "': through_thickness_points is 1 to 20.");
    QuadratureSpec spec;
    spec.kind = QuadratureSpec::Kind::Gauss;
    spec.points = static_cast<int>(n);
    rule1D(spec, _z, _w);
    for (std::size_t k = 0; k < _z.size(); ++k)
    {
      _z[k] *= 0.5 * height;
      _w[k] *= 0.5 * height * width;
    }
  }

  /// The stiffnesses and the thermal resultants at the integration point @p ctx of a section
  /// whose unit normal is @p normal.
  Section integrate(const QpContext & ctx, const Point & normal) const
  {
    Section s;
    const double plate = _plate ? 1.0 / (1.0 - _nu * _nu) : 1.0;
    const double shear = _shear ? _kappa / (2.0 * (1.0 + _nu)) : 0.0;
    // The thermal stress of a plate is E alpha dT / (1 - nu), equal in both directions; of a beam,
    // E alpha dT.
    const double thermal = _plate ? 1.0 / (1.0 - _nu) : 1.0;
    const ADReal dT = _T >= 0 ? ctx.value(_T) - _T0 : ADReal(0.0);
    if (_area > 0.0)
    {
      const ADReal E = _E.value(ctx);
      s.A = E * _area;
      s.B = 0.0;
      s.D = E * _inertia;
      s.S = shear * E * _area;
      if (_T >= 0)
        s.NT = E * _alpha.value(ctx) * dT * _area;
    }
    else
    {
      s.A = s.B = s.D = s.S = 0.0;
      for (std::size_t k = 0; k < _z.size(); ++k)
      {
        const Point x = pointAt(ctx, _z[k], normal);
        const ADReal E = _E.valueAt(ctx, x) * _w[k];
        s.A += plate * E;
        s.B += plate * E * _z[k];
        s.B_size += std::abs(plate * E.value() * _z[k]);
        s.D += plate * E * _z[k] * _z[k];
        s.S += shear * E;
        if (_T >= 0)
        {
          const ADReal stress = thermal * E * _alpha.valueAt(ctx, x) * dT;
          s.NT += stress;
          s.MT += stress * _z[k];
          s.MT_size += std::abs(stress.value() * _z[k]);
        }
      }
    }
    s.Abar = (s.D * s.A - s.B * s.B) / s.D;
    s.Bbar = s.B / s.D;
    return s;
  }

  /// Young's modulus and the free thermal strain alpha (T - T_0) at the height @p z above the
  /// mid-surface of a section whose unit normal is @p normal.
  std::pair<double, double> materialAt(const QpContext & ctx, double z, const Point & normal) const
  {
    const Point x = pointAt(ctx, z, normal);
    const double E = _E.valueAt(ctx, x).value();
    const double strain =
        _T >= 0 ? _alpha.valueAt(ctx, x).value() * (ctx.value(_T).value() - _T0) : 0.0;
    return {E, strain};
  }

private:
  /// The point x + z n at the height @p z above the integration point x of @p ctx.
  static Point pointAt(const QpContext & ctx, double z, const Point & normal)
  {
    return {ctx.x[0] + z * normal[0], ctx.x[1] + z * normal[1], ctx.x[2] + z * normal[2]};
  }

  FieldCoefficient _E, _alpha;
  int _T = -1;
  double _T0 = 0.0, _nu = 0.0, _kappa = 5.0 / 6.0, _area = 0.0, _inertia = 0.0;
  bool _plate = false, _shear = false;
  std::vector<double> _z, _w;
};

/// The variables of a model (@p what is "model") or a member in space ("member"), named by the
/// parameters @p keys.  Added without 'variable', the kernel is added once per variable, so that
/// it assembles every equation, and each instance finds its equation from its variable.
void
addModelVariables(InputParameters & p, std::vector<std::string> keys, const std::string & what)
{
  p.setModelVariables(std::move(keys));
  p.addOptional("variable",
                ParameterKind::Names,
                std::vector<std::string>{},
                "The variable whose equation this instance assembles. Default: every variable of "
                "the " +
                    what + ", each with an instance of its own, so that one call adds the whole " +
                    what + ".");
}

/// Which terms an instance contributes (used to integrate the transverse shear terms with a
/// reduced rule).
enum class ShearTreatment
{
  Include,
  Exclude,
  Only
};

/// The shear treatment of the value @p name of 'shear_treatment', or none for an unknown name.
std::optional<ShearTreatment>
shearTreatmentFromName(const std::string & name)
{
  if (name == "include")
    return ShearTreatment::Include;
  if (name == "exclude")
    return ShearTreatment::Exclude;
  if (name == "only")
    return ShearTreatment::Only;
  return std::nullopt;
}

/// The names of the section stiffnesses, the loads and the foundation of a structural model. A
/// beam takes quantities per unit length and a plate quantities per unit area, so each has names
/// of its own, and each name has one unit.
struct SectionNames
{
  std::string axial, coupling, bending, shear, transverse_load, axial_load, foundation;
};

/// The names of a beam, or with @p plate of a plate.
const SectionNames &
sectionNames(bool plate)
{
  static const SectionNames beam{"axial_stiffness",
                                 "coupling_stiffness",
                                 "bending_stiffness",
                                 "shear_stiffness",
                                 "line_load",
                                 "axial_line_load",
                                 "foundation_stiffness"};
  static const SectionNames plate_names{"membrane_stiffness",
                                        "membrane_bending_coupling",
                                        "flexural_rigidity",
                                        "transverse_shear_stiffness",
                                        "surface_load",
                                        "in_plane_load",
                                        "foundation_modulus"};
  return plate ? plate_names : beam;
}

/// Shared parameters and variable bookkeeping of the structural models.
class StructuralKernel : public SectionKernel
{
public:
  /// The parameters of a beam, or with @p plate of a plate.
  static InputParameters validParams(bool plate)
  {
    const SectionNames & n = sectionNames(plate);
    InputParameters p = Kernel::validParams();
    p.addOptional(
        "Young_modulus",
        ParameterKind::Function,
        0.0,
        "Young's modulus E (Pa) of the material, which gives the section by its material: a "
        "constant, a function, or an expression of the fields, the properties and the "
        "coordinates, in which z (m) is the position through the thickness measured from the "
        "mid-surface, for a functionally graded section. The section stiffnesses are then the "
        "integrals of the material law through the thickness, with 'through_thickness_points' "
        "Gauss points at every integration point. Default none: the section is given by its "
        "stiffnesses.");
    p.addOptional("Poisson_ratio",
                  ParameterKind::Real,
                  std::monostate{},
                  "Poisson's ratio nu (dimensionless), with -1 < nu < 1/2. In a plate it sets the "
                  "hoop and cross-coupling terms of the stress resultants. With Young_modulus it "
                  "also sets the plate factor 1/(1 - nu^2) and the shear modulus G = E/(2 (1 + "
                  "nu)). Required by the plate models and by a beam with transverse shear given "
                  "by its material, because no one value suits every material. A beam given by "
                  "its stiffnesses and the Euler-Bernoulli beam do not use it.");
    p.addOptional("thickness",
                  ParameterKind::Real,
                  0.0,
                  "Thickness H (m) of a plate given by its material. Default none, because a plate "
                  "given by its stiffnesses needs no thickness and a beam takes a cross_section.");
    p.setRange("thickness", ParameterRange::Positive);
    p.addOptional(
        "cross_section",
        ParameterKind::RealMap,
        RealMap{},
        "The cross-section of a beam given by its material: {width, height} (m) for a rectangle, "
        "through whose height the material law is integrated, or {area, second_moment_of_area} "
        "(m^2 and m^4) for a homogeneous section. Default none, because a beam given by its "
        "stiffnesses needs no section and a plate takes a thickness.");
    p.addOptional("shear_correction_factor",
                  ParameterKind::Real,
                  5.0 / 6.0,
                  "Shear correction factor K_s (dimensionless) of a section given by its material. "
                  "Default 5/6, the value of a homogeneous rectangle, which suits a plate and a "
                  "rectangular beam section. A beam section given by its area and "
                  "second_moment_of_area has no known shape, so a model with transverse shear "
                  "needs K_s given.");
    MaterialSection::addParams(p);
    p.addOptional(n.axial,
                  ParameterKind::Real,
                  std::monostate{},
                  plate ? "Membrane stiffness A (N/m), the integral of E dz through the thickness "
                          "per unit width. Give the plate stiffness, which contains the factor "
                          "1/(1 - nu^2), because the kernel does not add this factor. In the mixed "
                          "model A enters only through Abar = (D A - B^2)/D. Required for a "
                          "section given by its stiffnesses."
                        : "Axial stiffness A (N), the integral of E dA over the cross-section. In "
                          "the mixed models A enters only through Abar = (D A - B^2)/D. Required "
                          "for a section given by its stiffnesses.");
    p.addOptional(n.coupling,
                  ParameterKind::Real,
                  0.0,
                  std::string(plate ? "Membrane-bending coupling B (N), the integral of E z dz "
                                      "through the thickness per unit width"
                                    : "Bending-extension coupling stiffness B (N m), the integral "
                                      "of E z dA over the cross-section") +
                      ", with z measured from the reference surface. In a functionally graded or "
                      "laminated section B couples the axial and bending equations, and its value "
                      "depends on where the reference surface lies. Default 0, the value of a "
                      "section symmetric about its reference surface.");
    p.addOptional(n.bending,
                  ParameterKind::Real,
                  std::monostate{},
                  std::string(plate ? "Flexural rigidity D (N m), the integral of E z^2 dz "
                                      "through the thickness per unit width. Give the plate "
                                      "stiffness, which contains 1/(1 - nu^2)."
                                    : "Bending stiffness D (N m^2), the integral of E z^2 dA over "
                                      "the cross-section.") +
                      " It must not be zero, because the mixed models divide by it in Abar = "
                      "(D A - B^2)/D, in Bbar = B/D and in the curvature M/D of the moment "
                      "equation, with M the bending moment. Required for a section given by its "
                      "stiffnesses.");
    p.addOptional(n.shear,
                  ParameterKind::Real,
                  std::monostate{},
                  std::string(plate ? "Transverse shear stiffness S (N/m), K_s times the integral "
                                      "of G dz through the thickness per unit width"
                                    : "Shear stiffness S (N), K_s times the integral of G dA over "
                                      "the cross-section") +
                      ", with K_s the shear correction factor, 5/6 for a homogeneous rectangular "
                      "section. For a section given by its stiffnesses, "
                      "beam_Timoshenko_displacement, beam_Timoshenko_mixed, "
                      "circular_plate_first_order and plate_first_order require it. "
                      "beam_Euler-Bernoulli_mixed and circular_plate_classical_mixed have no "
                      "transverse shear deformation and refuse it.");
    p.addOptional(n.foundation,
                  ParameterKind::Real,
                  0.0,
                  std::string(plate ? "Winkler foundation modulus c_f (N/m^3)"
                                    : "Winkler foundation stiffness c_f (N/m^2)") +
                      ", which adds the reaction c_f w to the transverse equilibrium. It must not "
                      "be negative. Default 0: no foundation.");
    p.setRange(n.foundation, ParameterRange::NonNegative);
    p.addOptional(
        n.transverse_load,
        ParameterKind::Function,
        0.0,
        std::string(plate ? "Distributed load q along the deflection w per unit area (N/m^2)"
                          : "Distributed load q along the deflection w per unit length (N/m)") +
            ", as a constant or the name of a function. The transverse equilibrium is -div(V) + "
            "c_f w = q, with V the transverse shear force, which carries the term N dw/dx of the "
            "axial force N with kinematics = von_Karman. In the balance law dm/dt + div F = s of "
            "w, the load is part of the source s = q - c_f w. A positive value pushes the "
            "deflection positive. Default 0: no load.");
    p.addOptional(n.axial_load,
                  ParameterKind::Function,
                  0.0,
                  std::string(plate ? "Distributed radial load f of a circular plate per unit "
                                      "area of the mid-surface (N/m^2)"
                                    : "Distributed axial load f of a beam per unit length (N/m)") +
                      ", along the axial or radial displacement u, as a constant or the name of "
                      "a function. It is the right side of the equilibrium of u, -dN/dx = f for a "
                      "beam with N the axial force, so in the balance law dm/dt + div F = s of u "
                      "it is part of the source s. Default 0: no load.");
    p.addOptional("kinematics",
                  ParameterKind::String,
                  std::string("small"),
                  "The kinematics: small, the linear theory of small deflections, or von_Karman, "
                  "the moderate-rotation nonlinearity of von Karman: the membrane strain gains "
                  "the slope term (1/2)(dw/dx)^2 along each axis, and the transverse shear force "
                  "gains the term N dw/dx. Choose von_Karman when the deflection is of the order "
                  "of the thickness or larger. It makes the problem nonlinear, and it must be set "
                  "the same way on every instance of the model. Default small.");
    return p;
  }

  /// @p shear: whether the model has transverse shear deformation, and so a shear stiffness.
  /// @p plate: whether it is a plate, whose section is per unit width.
  StructuralKernel(const InputParameters & p, bool shear, bool plate)
      : SectionKernel(p), _names(sectionNames(plate)), _B(p.getReal(_names.coupling)),
        _cf(p.getReal(_names.foundation)), _material(p.isSetByUser("Young_modulus")), _plate(plate),
        _has_shear(shear)
  {
    const std::string kinematics = p.getString("kinematics");
    if (kinematics != "small" && kinematics != "von_Karman")
      throw InputError("'" + name() + "': unknown kinematics '" + kinematics +
                       "'. Use small or von_Karman.");
    _von_karman = kinematics == "von_Karman";
    // A plate takes nu in its stress resultants, and a beam with transverse shear given by its
    // material takes it in its shear modulus. No other model uses it, so it stays unset there.
    if (p.isSet("Poisson_ratio"))
    {
      _nu = p.getReal("Poisson_ratio");
      if (!(_nu > -1.0 && _nu < 0.5))
        throw InputError("'" + name() + "': Poisson_ratio must lie in (-1, 0.5).");
    }
    else if (_plate)
      throw InputError("'" + name() +
                       "': give the Poisson_ratio of the plate, which sets the hoop and "
                       "cross-coupling terms of its stress resultants (and, for a section given "
                       "by its material, the plate factor 1/(1 - nu^2)), because no one value "
                       "suits every material.");
    else if (_material && _has_shear)
      throw InputError("'" + name() +
                       "': give the Poisson_ratio of the beam, which sets the shear modulus G = "
                       "E/(2 (1 + nu)) of its transverse shear, because no one value suits every "
                       "material.");
    if (_material)
    {
      for (const auto & k : {_names.axial, _names.coupling, _names.bending, _names.shear})
        if (p.isSetByUser(k))
          throw InputError("'" + name() +
                           "': give the section by its material (Young_modulus) or "
                           "by its stiffnesses, not both.");
      return;
    }
    // A section given by its stiffnesses: every stiffness the model uses is required.
    std::vector<std::string> needed = {_names.axial, _names.bending};
    if (_has_shear)
      needed.push_back(_names.shear);
    for (const auto & k : needed)
      if (!p.isSet(k))
        throw InputError("'" + name() + "': give '" + k +
                         "', which this model needs when the section is given by its "
                         "stiffnesses, or give the section by its material (Young_modulus).");
    if (!_has_shear && p.isSetByUser(_names.shear))
      throw InputError("'" + name() +
                       "': this model has no transverse shear deformation, so it "
                       "takes no '" +
                       _names.shear + "'.");
    _A = p.getReal(_names.axial);
    _D = p.getReal(_names.bending);
    _S = _has_shear ? p.getReal(_names.shear) : 0.0;
    if (_D == 0.0)
      throw InputError("'" + _names.bending + "' must be non-zero.");
    _Abar = (_D * _A - _B * _B) / _D;
    _Bbar = _B / _D;
  }

  void initialSetup(Problem & problem) override
  {
    Kernel::initialSetup(problem);
    _q = getFunction(problem, _names.transverse_load);
    if (scalarAxialLoad())
      _f = getFunction(problem, _names.axial_load);
    if (!_material)
    {
      if (!_params.getString("temperature").empty())
        throw InputError("'" + name() +
                         "': a thermal strain needs the section given by its material "
                         "(Young_modulus), whose law it integrates through the thickness.");
      return;
    }
    const RealMap section = _params.getRealMap("cross_section");
    const auto has = [&](const char * k) { return section.count(k) > 0; };
    double width = 1.0, height = 0.0, area = 0.0, inertia = 0.0;
    if (_plate)
    {
      if (!section.empty())
        throw InputError("'" + name() + "': a plate takes its thickness, not a cross_section.");
      height = _params.getReal("thickness");
      if (!(height > 0.0))
        throw InputError("'" + name() + "': give the thickness of the plate.");
    }
    else if (has("width") && has("height") && section.size() == 2)
    {
      width = section.at("width");
      height = section.at("height");
    }
    else if (has("area") && has("second_moment_of_area") && section.size() == 2)
    {
      area = section.at("area");
      inertia = section.at("second_moment_of_area");
      if (_has_shear && !_params.isSetByUser("shear_correction_factor"))
        throw InputError("'" + name() +
                         "': a section given by its area and second_moment_of_area has no known "
                         "shape, so give its 'shear_correction_factor' (5/6 for a rectangle, 0.9 "
                         "for a solid circle).");
    }
    else
      throw InputError("'" + name() +
                       "': give the cross_section of the beam as {width, height} "
                       "or {area, second_moment_of_area}.");
    _law.setup(problem, _params, name(), _plate, _has_shear, _nu, width, height, area, inertia);
  }

  void computeFlux(const QpContext & ctx, ADVector3 & F) const override
  {
    flux(ctx, section(ctx), F);
  }
  ADReal computeSource(const QpContext & ctx) const override { return source(ctx, section(ctx)); }
  /// The size of the terms of the flux @p F: its magnitude, and the size of the terms of the
  /// section integrals B, B/D and M_T in it.  Each of them enters F linearly, so F evaluated with
  /// one of them raised by the size of its terms differs from F by the size of that term of F.
  /// For a section symmetric about its mid-surface the three hold round-off in place of zero, and
  /// so do the equations of a deflection and a moment that vanish (a homogeneous plate heated
  /// uniformly), whose terms then have no other size (NonlinearSolve::equationsConverged).
  void fluxTermSize(const QpContext & ctx, const ADVector3 & F, double size[3]) const override
  {
    Kernel::fluxTermSize(ctx, F, size);
    const Section s = section(ctx);
    for (const Section & raised : raisedSections(s))
    {
      ADVector3 G{ADReal(0.0), ADReal(0.0), ADReal(0.0)};
      flux(ctx, raised, G);
      for (int d = 0; d < 3; ++d)
        size[d] += std::abs(G[d].value() - F[d].value());
    }
  }
  /// The size of the terms of the source @p S, as fluxTermSize takes them.
  double sourceTermSize(const QpContext & ctx, const ADReal & S) const override
  {
    double size = Kernel::sourceTermSize(ctx, S);
    const Section s = section(ctx);
    for (const Section & raised : raisedSections(s))
      size += std::abs(source(ctx, raised).value() - S.value());
    return size;
  }

protected:
  /// The flux and the source of the equation of this instance at the point of @p ctx, with the
  /// section @p s there.
  virtual void flux(const QpContext & ctx, const Section & s, ADVector3 & F) const = 0;
  virtual ADReal source(const QpContext & ctx, const Section & s) const = 0;

  /// The section @p s with one of B, B/D and M_T raised by the size of its terms, for each of
  /// them whose terms have a size (fluxTermSize).
  static std::vector<Section> raisedSections(const Section & s)
  {
    std::vector<Section> out;
    if (s.B_size > 0.0)
    {
      out.push_back(s);
      out.back().B += s.B_size;
      out.push_back(s);
      out.back().Bbar += s.B_size / std::abs(s.D.value());
    }
    if (s.MT_size > 0.0)
    {
      out.push_back(s);
      out.back().MT += s.MT_size;
    }
    return out;
  }

  /// Whether the load along u is one function, as the beams and the circular plates take it.
  virtual bool scalarAxialLoad() const { return true; }

  static ShearTreatment shearTreatment(const std::string & name)
  {
    if (const auto treatment = shearTreatmentFromName(name))
      return *treatment;
    throw InputError("'shear_treatment' must be 'include', 'exclude', or 'only'.");
  }

  /// @p x / r at the radius @p r, and 0 on the axis.
  static ADReal overRadius(const ADReal & x, double r) { return r != 0.0 ? x / r : ADReal(0.0); }

  /// The membrane strain of an axis or a radius: du/dx, with the von Karman term (dw/dx)^2 / 2.
  ADReal axialStrain(const QpContext & ctx, int u, int w) const
  {
    ADReal e = ctx.gradient(u)[0];
    if (_von_karman)
    {
      const ADReal & slope = ctx.gradient(w)[0];
      e += 0.5 * slope * slope;
    }
    return e;
  }

  /// Identify which equation of the model this instance represents.
  int equationFor(const std::vector<std::string> & parameters) const
  {
    for (std::size_t i = 0; i < parameters.size(); ++i)
      if (_params.getString(parameters[i]) == variableName())
        return static_cast<int>(i);
    std::string names;
    for (const auto & p : parameters)
      names += " " + p + "=" + _params.getString(p);
    throw InputError("The variable '" + variableName() + "' of kernel '" + name() +
                     "' is none of the model variables:" + names +
                     ". Add this kernel once for each variable of the model.");
  }

  /// The section stiffnesses at an integration point: those given, or the integrals of the
  /// material law through the thickness (MaterialSection).
  Section section(const QpContext & ctx) const
  {
    if (_material)
      return _law.integrate(ctx, kUp);
    Section s;
    s.A = _A;
    s.B = _B;
    s.D = _D;
    s.S = _S;
    s.Abar = _Abar;
    s.Bbar = _Bbar;
    return s;
  }

  /// The material law at the height @p z above the mid-surface: Young's modulus and the free
  /// thermal strain alpha (T - T_0) there.
  std::pair<double, double> materialAt(const QpContext & ctx, double z) const
  {
    if (!_material)
      throw InputError("'" + name() +
                       "': the stress needs the section given by its material "
                       "(Young_modulus). A section given by its stiffnesses "
                       "has no material law to evaluate.");
    return _law.materialAt(ctx, z, kUp);
  }

  /// The stresses (sigma_11, sigma_22, sigma_12) of a plate at a point where the strains are
  /// e = e0 + z k, in plane stress.
  std::vector<double>
  plateStress(const QpContext & ctx, double z, double e11, double e22, double g12) const
  {
    const auto [E, free] = materialAt(ctx, z);
    const double f = E / (1.0 - _nu * _nu);
    const double thermal = E * free / (1.0 - _nu);
    return {f * (e11 + _nu * e22) - thermal,
            f * (e22 + _nu * e11) - thermal,
            E / (2.0 * (1.0 + _nu)) * g12};
  }

  /// The axial stress of a beam whose strain is e0 + z k at the height @p z.
  std::vector<double> beamStress(const QpContext & ctx, double z, double e0, double k) const
  {
    const auto [E, free] = materialAt(ctx, z);
    return {E * (e0 + z * k - free)};
  }

  /// The names of the section stiffnesses and the loads of this model.
  const SectionNames & _names;
  double _A = 0.0, _B, _D = 0.0, _S = 0.0, _cf;
  double _Abar = 0.0, _Bbar = 0.0;
  /// Poisson's ratio, NaN in a model that does not use it.
  double _nu = std::numeric_limits<double>::quiet_NaN();
  /// The kinematics is von_Karman (true) or small (false).
  bool _von_karman = false;
  FunctionPtr _q, _f;
  /// The section is given by its material, and it is a plate section (per unit width).
  bool _material = false, _plate = false;
  /// The model has transverse shear deformation.
  bool _has_shear = false;
  /// The law of a section given by its material.
  MaterialSection _law;
};

// ---------------------------------------------------------------------------
// Beam, mixed model in terms of (u, w, M_xx): Euler-Bernoulli (no shear deformation) and
// Timoshenko (the shear flexibility 1/S in the moment equation)
//   -d/dx [ Abar (du/dx + (1/2)(dw/dx)^2) + Bbar M ] = f
//   -d/dx [ dM/dx + N dw/dx ] + c_f w = q
//   -d/dx [ dw/dx - (1/S) dM/dx ] + Bbar (du/dx + (1/2)(dw/dx)^2) - M / D = 0
// ---------------------------------------------------------------------------
class BeamMixed : public StructuralKernel
{
public:
  static InputParameters validParams()
  {
    InputParameters p = StructuralKernel::validParams(false);
    p.addRequired(
        "axial_displacement",
        ParameterKind::String,
        "Name of the variable holding the axial displacement u (m) of the reference surface.");
    p.addRequired("transverse_displacement",
                  ParameterKind::String,
                  "Name of the variable holding the transverse deflection w (m), measured positive "
                  "in the direction in which a positive transverse load acts.");
    p.addRequired(
        "bending_moment",
        ParameterKind::String,
        "Name of the variable holding the bending moment M (N m). In a mixed model the moment is "
        "an unknown of its own, and it needs its own boundary conditions: leave it free at a "
        "clamped end, where the natural condition is the vanishing slope, and prescribe it to be "
        "zero at a simply supported or free end.");
    addModelVariables(
        p, {"axial_displacement", "transverse_displacement", "bending_moment"}, "model");
    return p;
  }
  /// @p shear: the Timoshenko beam, whose moment equation carries the shear flexibility.
  BeamMixed(const InputParameters & p, bool shear) : StructuralKernel(p, shear, false) {}

  void initialSetup(Problem & problem) override
  {
    StructuralKernel::initialSetup(problem);
    _u = problem.variableIndex(_params.getString("axial_displacement"));
    _w = problem.variableIndex(_params.getString("transverse_displacement"));
    _m = problem.variableIndex(_params.getString("bending_moment"));
    _eq = equationFor({"axial_displacement", "transverse_displacement", "bending_moment"});
  }

  bool hasFlux() const override { return true; }
  bool hasSource() const override { return true; }

  ADReal axialForce(const QpContext & ctx, const Section & s) const
  {
    return s.Abar * axialStrain(ctx, _u, _w) + s.Bbar * (ctx.value(_m) + s.MT) - s.NT;
  }

  void flux(const QpContext & ctx, const Section & s, ADVector3 & F) const override
  {
    if (_eq == 0)
      F[0] = axialForce(ctx, s);
    else if (_eq == 1)
    {
      F[0] = ctx.gradient(_m)[0];
      if (_von_karman)
        F[0] += axialForce(ctx, s) * ctx.gradient(_w)[0];
    }
    else
    {
      F[0] = ctx.gradient(_w)[0];
      if (_has_shear)
        F[0] -= ctx.gradient(_m)[0] / s.S;
    }
  }

  ADReal source(const QpContext & ctx, const Section & s) const override
  {
    if (_eq == 0)
      return ADReal(-ctx.data_fraction * _f->value(ctx.x, ctx.time));
    if (_eq == 1)
      return _cf * ctx.value(_w) - ctx.data_fraction * _q->value(ctx.x, ctx.time);
    return s.Bbar * axialStrain(ctx, _u, _w) - (ctx.value(_m) + s.MT) / s.D;
  }

  std::vector<double> sectionStress(const QpContext & ctx, double z) const override
  {
    // The curvature follows from the moment: M + M_T = B e0 + D k.
    const Section s = section(ctx);
    const ADReal e0 = axialStrain(ctx, _u, _w);
    const ADReal k = (ctx.value(_m) + s.MT - s.B * e0) / s.D;
    return beamStress(ctx, z, e0.value(), k.value());
  }

private:
  int _u = -1, _w = -1, _m = -1, _eq = 0;
};

class BeamEulerBernoulliMixed : public BeamMixed
{
public:
  static InputParameters validParams()
  {
    InputParameters p = BeamMixed::validParams();
    p.setClassDescription(
        "Mixed Euler-Bernoulli beam model, without transverse shear deformation, in terms of the "
        "axial displacement u, the deflection w and the bending moment M. Each instance "
        "assembles one of the three second-order equations: the axial equilibrium -dN/dx = f, "
        "the transverse equilibrium -dV/dx + c_f w = q and the moment equation, which relates "
        "the curvature to M/D. Here N is the axial force, V = dM/dx + N dw/dx the shear force, f "
        "the axial load, q the transverse load, c_f the foundation stiffness and D the bending "
        "stiffness. The natural boundary quantities are N, V and the slope dw/dx.");
    return p;
  }
  explicit BeamEulerBernoulliMixed(const InputParameters & p) : BeamMixed(p, false) {}
};

class BeamTimoshenkoMixed : public BeamMixed
{
public:
  static InputParameters validParams()
  {
    InputParameters p = BeamMixed::validParams();
    p.setClassDescription(
        "Mixed Timoshenko beam model, with transverse shear deformation, in terms of the axial "
        "displacement u, the deflection w and the bending moment M. Its equations are those of "
        "beam_Euler-Bernoulli_mixed, with the shear flexibility 1/S in the moment equation, S "
        "being the shear stiffness. The model is free of shear locking. The rotation of the "
        "cross-section follows as phi = -dw/dx + (1/S) dM/dx.");
    return p;
  }
  explicit BeamTimoshenkoMixed(const InputParameters & p) : BeamMixed(p, true) {}
};

// ---------------------------------------------------------------------------
// Timoshenko beam, displacement model in terms of (u, w, phi_x)
// ---------------------------------------------------------------------------
class BeamTimoshenkoDisplacement : public StructuralKernel
{
public:
  static InputParameters validParams()
  {
    InputParameters p = StructuralKernel::validParams(false);
    p.setClassDescription(
        "Displacement Timoshenko beam model in terms of the axial displacement u, the deflection "
        "w and the rotation phi of the cross-section. The shear force is V = S (phi + dw/dx), "
        "with S the shear stiffness. Integrate the shear term at the centre of the element to "
        "avoid shear locking of a thin beam: add the kernel of the rotation equation with "
        "quadrature = midpoint and integration = reduced, as solid_mechanics does for "
        "formulation = beam with beam_formulation = displacement.");
    p.addRequired(
        "axial_displacement",
        ParameterKind::String,
        "Name of the variable holding the axial displacement u (m) of the reference surface.");
    p.addRequired("transverse_displacement",
                  ParameterKind::String,
                  "Name of the variable holding the transverse deflection w (m), measured positive "
                  "in the direction in which a positive transverse load acts.");
    p.addRequired("section_rotation",
                  ParameterKind::String,
                  "Name of the variable holding the rotation phi (rad) of the cross-section, "
                  "positive when it adds to the slope dw/dx in the shear strain phi + dw/dx.");
    addModelVariables(
        p, {"axial_displacement", "transverse_displacement", "section_rotation"}, "model");
    return p;
  }
  explicit BeamTimoshenkoDisplacement(const InputParameters & p) : StructuralKernel(p, true, false)
  {
  }

  void initialSetup(Problem & problem) override
  {
    StructuralKernel::initialSetup(problem);
    _u = problem.variableIndex(_params.getString("axial_displacement"));
    _w = problem.variableIndex(_params.getString("transverse_displacement"));
    _phi = problem.variableIndex(_params.getString("section_rotation"));
    _eq = equationFor({"axial_displacement", "transverse_displacement", "section_rotation"});
  }

  bool hasFlux() const override { return true; }
  bool hasSource() const override { return true; }

  ADReal axialForce(const QpContext & ctx, const Section & s) const
  {
    return s.A * axialStrain(ctx, _u, _w) + s.B * ctx.gradient(_phi)[0] - s.NT;
  }
  ADReal shearForce(const QpContext & ctx, const Section & s) const
  {
    return s.S * (ctx.value(_phi) + ctx.gradient(_w)[0]);
  }

  void flux(const QpContext & ctx, const Section & s, ADVector3 & F) const override
  {
    if (_eq == 0)
      F[0] = axialForce(ctx, s);
    else if (_eq == 1)
    {
      F[0] = shearForce(ctx, s);
      if (_von_karman)
        F[0] += axialForce(ctx, s) * ctx.gradient(_w)[0];
    }
    else
      F[0] = s.B * axialStrain(ctx, _u, _w) + s.D * ctx.gradient(_phi)[0] - s.MT;
  }

  ADReal source(const QpContext & ctx, const Section & s) const override
  {
    if (_eq == 0)
      return ADReal(-ctx.data_fraction * _f->value(ctx.x, ctx.time));
    if (_eq == 1)
      return _cf * ctx.value(_w) - ctx.data_fraction * _q->value(ctx.x, ctx.time);
    return shearForce(ctx, s);
  }

  std::vector<double> sectionStress(const QpContext & ctx, double z) const override
  {
    return beamStress(ctx, z, axialStrain(ctx, _u, _w).value(), ctx.gradient(_phi)[0].value());
  }

private:
  int _u = -1, _w = -1, _phi = -1, _eq = 0;
};

// ---------------------------------------------------------------------------
// Axisymmetric circular plate, first-order shear deformation theory,
// displacement model in terms of (u, w, phi_r).  The integrals carry the
// factor r of the axisymmetric coordinate system.
// ---------------------------------------------------------------------------
class CircularPlateFirstOrder : public StructuralKernel
{
public:
  static InputParameters validParams()
  {
    InputParameters p = StructuralKernel::validParams(true);
    p.setClassDescription(
        "First-order shear deformation (Mindlin) model of an axisymmetric circular plate in terms "
        "of the radial displacement u, the deflection w and the rotation phi_r of the normal. Use "
        "it on a one-dimensional radial mesh with coordinates = 'axisymmetric'. The stiffnesses "
        "are plate stiffnesses, which contain 1/(1 - nu^2). The transverse shear force is Q_r = S "
        "(phi_r + dw/dr), with S the shear stiffness and r the radius (m).");
    p.addRequired("radial_displacement",
                  ParameterKind::String,
                  "Name of the variable holding the radial displacement u (m) of the mid-plane.");
    p.addRequired("transverse_displacement",
                  ParameterKind::String,
                  "Name of the variable holding the transverse deflection w (m), measured positive "
                  "in the direction in which a positive transverse load acts.");
    p.addRequired("section_rotation",
                  ParameterKind::String,
                  "Name of the variable holding the rotation phi_r (rad) of the normal in the (r, "
                  "z) plane, positive when it adds to the slope dw/dr in the shear resultant Q_r = "
                  "S (phi_r + dw/dr).");
    p.addOptional("shear_treatment",
                  ParameterKind::String,
                  std::string("include"),
                  "Which terms this instance contributes: 'include' (all of them), 'exclude' "
                  "(every term but the transverse shear force) or 'only' (the transverse shear "
                  "force alone). An 'exclude' instance and an 'only' instance with quadrature = "
                  "midpoint and integration = reduced integrate the shear terms at the "
                  "element centre, which removes shear locking in thin plates. Default include: "
                  "one instance assembles the whole model.");
    addModelVariables(
        p, {"radial_displacement", "transverse_displacement", "section_rotation"}, "model");
    return p;
  }
  explicit CircularPlateFirstOrder(const InputParameters & p)
      : StructuralKernel(p, true, true), _shear(shearTreatment(p.getString("shear_treatment")))
  {
  }

  void initialSetup(Problem & problem) override
  {
    StructuralKernel::initialSetup(problem);
    if (problem.coordinateSystem() != CoordinateSystem::Axisymmetric)
      throw InputError("circular_plate_first_order needs coordinates = 'axisymmetric'.");
    _u = problem.variableIndex(_params.getString("radial_displacement"));
    _w = problem.variableIndex(_params.getString("transverse_displacement"));
    _phi = problem.variableIndex(_params.getString("section_rotation"));
    _eq = equationFor({"radial_displacement", "transverse_displacement", "section_rotation"});
  }

  bool hasFlux() const override { return true; }
  bool hasSource() const override { return true; }

  void flux(const QpContext & ctx, const Section & s, ADVector3 & F) const override
  {
    const bool shear_only = _shear == ShearTreatment::Only;
    const bool no_shear = _shear == ShearTreatment::Exclude;
    const Resultants r = resultants(ctx, s);
    if (_eq == 0)
      F[0] = shear_only ? ADReal(0.0) : r.n_rr;
    else if (_eq == 1)
    {
      F[0] = no_shear ? ADReal(0.0) : r.q_r;
      if (_von_karman && !shear_only)
        F[0] += r.n_rr * ctx.gradient(_w)[0];
    }
    else
      F[0] = shear_only ? ADReal(0.0) : r.m_rr;
  }

  ADReal source(const QpContext & ctx, const Section & s) const override
  {
    const bool shear_only = _shear == ShearTreatment::Only;
    const bool no_shear = _shear == ShearTreatment::Exclude;
    const double r = ctx.x[0];
    const Resultants res = resultants(ctx, s);
    if (_eq == 0)
    {
      if (shear_only)
        return ADReal(0.0);
      return overRadius(res.n_tt, r) - ctx.data_fraction * _f->value(ctx.x, ctx.time);
    }
    if (_eq == 1)
    {
      if (shear_only)
        return ADReal(0.0);
      return _cf * ctx.value(_w) - ctx.data_fraction * _q->value(ctx.x, ctx.time);
    }
    ADReal out(0.0);
    if (!shear_only)
      out += overRadius(res.m_tt, r);
    if (!no_shear)
      out += res.q_r;
    return out;
  }

  std::vector<double> sectionStress(const QpContext & ctx, double z) const override
  {
    const double r = ctx.x[0];
    const double du = ctx.gradient(_u)[0].value();
    const double dphi = ctx.gradient(_phi)[0].value();
    const double e_rr = axialStrain(ctx, _u, _w).value();
    const double e_tt = hoopStrain(ctx.value(_u).value(), du, r);
    const double k_tt = hoopStrain(ctx.value(_phi).value(), dphi, r);
    const auto out = plateStress(ctx, z, e_rr + z * dphi, e_tt + z * k_tt, 0.0);
    return {out[0], out[1]};
  }

private:
  struct Resultants
  {
    ADReal n_rr, n_tt, m_rr, m_tt, q_r;
  };

  Resultants resultants(const QpContext & ctx, const Section & s) const
  {
    const double r = ctx.x[0];
    const ADReal & du = ctx.gradient(_u)[0];
    const ADReal & dw = ctx.gradient(_w)[0];
    const ADReal & dphi = ctx.gradient(_phi)[0];
    const ADReal e_rr = axialStrain(ctx, _u, _w);
    // The hoop strain u/r and the hoop curvature phi/r, with their limits du/dr and dphi/dr at
    // r = 0.
    const ADReal e_tt = hoopStrain(ctx.value(_u), du, r);
    const ADReal k_rr = dphi;
    const ADReal k_tt = hoopStrain(ctx.value(_phi), dphi, r);
    Resultants out;
    out.n_rr = s.A * (e_rr + _nu * e_tt) + s.B * (k_rr + _nu * k_tt) - s.NT;
    out.n_tt = s.A * (e_tt + _nu * e_rr) + s.B * (k_tt + _nu * k_rr) - s.NT;
    out.m_rr = s.B * (e_rr + _nu * e_tt) + s.D * (k_rr + _nu * k_tt) - s.MT;
    out.m_tt = s.B * (e_tt + _nu * e_rr) + s.D * (k_tt + _nu * k_rr) - s.MT;
    out.q_r = s.S * (ctx.value(_phi) + dw);
    return out;
  }

  ShearTreatment _shear;
  int _u = -1, _w = -1, _phi = -1, _eq = 0;
};

// ---------------------------------------------------------------------------
// Axisymmetric circular plate, classical (Kirchhoff) plate theory, mixed model
// in terms of (u, w, M_rr).  Reddy's DM-CP(M) model, Eqs. (8.2.23)-(8.2.25).
//
// The classical theory gives a fourth-order equation in w, which the dual mesh
// control domain method cannot use, so the bending moment M_rr is carried as a
// third unknown and the system is reduced to three second-order equations.
// With
//
//   ehat0 = du/dr + (1/2)(dw/dr)^2 + nu u/r          (Eq. 8.2.15a)
//   Abar  = (D A - B^2)/D ,  Bbar = B/D              (Eq. 8.2.19)
//   N_rr  = Abar ehat0 + Bbar M_rr                   (Eq. 8.2.18)
//   N_tt  = Abar [nu du/dr + (nu/2)(dw/dr)^2 + u/r]
//           + (1 - nu^2)(B/r)(Bbar u - dw/dr) + nu Bbar M_rr    (Eq. 8.2.22)
//   M_tt  = nu M_rr + (1 - nu^2)(B u - D dw/dr)/r    (Eq. 8.2.21)
//   Q_r   = dM_rr/dr + (M_rr - M_tt)/r               (Eq. 8.2.10)
//   V_r   = Q_r + N_rr dw/dr
//
// the three equations, each in the canonical form -div F + S = 0 with the
// axisymmetric measure 2 pi r dr, are
//
//   u  :  F = N_rr ,  S = N_tt / r - f              (Eq. 8.2.8,  8.2.23)
//   w  :  F = V_r ,   S = c_f w - q                 (Eq. 8.2.9,  8.2.24)
//   M  :  F = dw/dr ,
//         S = (1 - nu)(dw/dr)/r + Bbar ehat0 - M_rr / D         (Eq. 8.2.25)
//
// The third equation is Eq. (8.2.20) rewritten as a divergence: note that
// -(1/r) d/dr (r dw/dr) + (1 - nu)(dw/dr)/r = -(d^2 w/dr^2 + (nu/r) dw/dr),
// which is exactly the effective curvature ehat1_rr of Eq. (8.2.15b).
//
// Note on the printed form of Eq. (8.2.24): the book writes the term
// (1 - nu^2) D_rr Bbar_rr (u/r - (1/r) dw/dr), which would put the factor
// B_rr = D_rr Bbar_rr on both u and dw/dr.  Inverting Eqs. (8.2.14) gives
// M_tt - nu M_rr = (1 - nu^2)(B_rr u - D_rr dw/dr)/r, so the transverse term
// carries D_rr.  The form used here is the one that follows from
// Eq. (8.2.21).
// ---------------------------------------------------------------------------
class CircularPlateClassicalMixed : public StructuralKernel
{
public:
  static InputParameters validParams()
  {
    InputParameters p = StructuralKernel::validParams(true);
    p.setClassDescription(
        "Mixed classical (Kirchhoff) plate model of an axisymmetric circular plate in terms of "
        "the radial displacement u, the deflection w and the radial bending moment M_rr, the "
        "mixed model of Reddy (2024), Section 8.2. Carrying M_rr as a third unknown turns the "
        "fourth-order equation of w into three second-order equations. Use it on a "
        "one-dimensional radial mesh with coordinates = 'axisymmetric'. The stiffnesses are "
        "plate stiffnesses, which contain 1/(1 - nu^2). The natural boundary quantities are r "
        "N_rr, r V_r and the slope dw/dr, with r the radius (m), N_rr the radial force and V_r "
        "the transverse shear force. So a clamped edge needs no condition on the moment "
        "equation, and a simply supported edge prescribes M_rr = 0.");
    p.addRequired("radial_displacement",
                  ParameterKind::String,
                  "Name of the variable holding the radial displacement u (m) of the mid-plane.");
    p.addRequired("transverse_displacement",
                  ParameterKind::String,
                  "Name of the variable holding the transverse deflection w (m), measured positive "
                  "in the direction in which a positive transverse load acts.");
    p.addRequired(
        "bending_moment",
        ParameterKind::String,
        "Name of the variable holding the radial bending moment M_rr (N m/m), the third unknown "
        "of the mixed classical plate model. Prescribe it to be zero at a simply supported edge, "
        "and leave it free at a clamped edge, where the vanishing slope is the natural "
        "condition.");
    addModelVariables(
        p, {"radial_displacement", "transverse_displacement", "bending_moment"}, "model");
    return p;
  }
  explicit CircularPlateClassicalMixed(const InputParameters & p) : StructuralKernel(p, false, true)
  {
  }

  void initialSetup(Problem & problem) override
  {
    StructuralKernel::initialSetup(problem);
    if (problem.coordinateSystem() != CoordinateSystem::Axisymmetric)
      throw InputError("circular_plate_classical_mixed needs coordinates = 'axisymmetric'.");
    _u = problem.variableIndex(_params.getString("radial_displacement"));
    _w = problem.variableIndex(_params.getString("transverse_displacement"));
    _m = problem.variableIndex(_params.getString("bending_moment"));
    _eq = equationFor({"radial_displacement", "transverse_displacement", "bending_moment"});
  }

  bool hasFlux() const override { return true; }
  bool hasSource() const override { return true; }

private:
  /// The effective radial membrane strain of Eq. (8.2.15a).
  ADReal effectiveStrain(const QpContext & ctx) const
  {
    const double r = ctx.x[0];
    ADReal e = axialStrain(ctx, _u, _w);
    e += _nu * hoopStrain(ctx.value(_u), ctx.gradient(_u)[0], r);
    return e;
  }

  ADReal radialForce(const QpContext & ctx, const Section & s) const
  {
    return s.Abar * effectiveStrain(ctx) + s.Bbar * (ctx.value(_m) + s.MT) - s.NT;
  }

  /// Eq. (8.2.22).
  ADReal hoopForce(const QpContext & ctx, const Section & s) const
  {
    const double r = ctx.x[0];
    const ADReal & du = ctx.gradient(_u)[0];
    const ADReal & dw = ctx.gradient(_w)[0];
    ADReal e = _nu * du;
    if (_von_karman)
      e += 0.5 * _nu * dw * dw;
    e += hoopStrain(ctx.value(_u), du, r);
    ADReal out = s.Abar * e + _nu * s.Bbar * (ctx.value(_m) + s.MT) - s.NT;
    if (r != 0.0)
      out += (1.0 - _nu * _nu) * s.B / r * (s.Bbar * ctx.value(_u) - dw);
    return out;
  }

  /// Eq. (8.2.10) with M_tt from Eq. (8.2.21).
  ADReal shearForce(const QpContext & ctx, const Section & s) const
  {
    const double r = ctx.x[0];
    ADReal out = ctx.gradient(_m)[0];
    if (r != 0.0)
      out += (1.0 - _nu) * (ctx.value(_m) + s.MT) / r -
             (1.0 - _nu * _nu) / (r * r) * (s.B * ctx.value(_u) - s.D * ctx.gradient(_w)[0]);
    return out;
  }

public:
  void flux(const QpContext & ctx, const Section & s, ADVector3 & F) const override
  {
    if (_eq == 0)
      F[0] = radialForce(ctx, s);
    else if (_eq == 1)
    {
      F[0] = shearForce(ctx, s);
      if (_von_karman)
        F[0] += radialForce(ctx, s) * ctx.gradient(_w)[0];
    }
    else
      F[0] = ctx.gradient(_w)[0];
  }

  ADReal source(const QpContext & ctx, const Section & s) const override
  {
    const double r = ctx.x[0];
    if (_eq == 0)
      return overRadius(hoopForce(ctx, s), r) - ctx.data_fraction * _f->value(ctx.x, ctx.time);
    if (_eq == 1)
      return _cf * ctx.value(_w) - ctx.data_fraction * _q->value(ctx.x, ctx.time);
    ADReal out = s.Bbar * effectiveStrain(ctx) - (ctx.value(_m) + s.MT) / s.D;
    if (r != 0.0)
      out += (1.0 - _nu) * ctx.gradient(_w)[0] / r;
    return out;
  }

  std::vector<double> sectionStress(const QpContext & ctx, double z) const override
  {
    // The curvatures follow from the moment: M + M_T = B ehat0 + D (k_rr + nu k_tt), with
    // k_tt = -(dw/dr)/r, and k_rr = k_tt on the axis.
    const Section s = section(ctx);
    const double r = ctx.x[0];
    const double du = ctx.gradient(_u)[0].value();
    const double dw = ctx.gradient(_w)[0].value();
    const double combined = ((ctx.value(_m) + s.MT - s.B * effectiveStrain(ctx)) / s.D).value();
    const double k_tt = hoopStrain(-dw, combined / (1.0 + _nu), r);
    const double k_rr = combined - _nu * k_tt;
    const double e_rr = du + (_von_karman ? 0.5 * dw * dw : 0.0);
    const double e_tt = hoopStrain(ctx.value(_u).value(), du, r);
    const auto out = plateStress(ctx, z, e_rr + z * k_rr, e_tt + z * k_tt, 0.0);
    return {out[0], out[1]};
  }

private:
  int _u = -1, _w = -1, _m = -1, _eq = 0;
};

// ---------------------------------------------------------------------------
// Rectangular plate, first-order shear deformation theory, displacement model
// in terms of (u, v, w, phi_x, phi_y) with the von Karman nonlinearity.
// ---------------------------------------------------------------------------
class PlateFirstOrder : public StructuralKernel
{
public:
  static InputParameters validParams()
  {
    InputParameters p = StructuralKernel::validParams(true);
    p.setClassDescription(
        "First-order shear deformation (Mindlin) plate model with five variables, the in-plane "
        "displacements u and v, the deflection w and the rotations phi_x and phi_y of the normal, "
        "with the optional von Karman nonlinearity. The stiffnesses are the plate stiffnesses A, "
        "B and D, which contain 1/(1 - nu^2), and the shear stiffness S. The transverse shear "
        "forces are Q = S (phi + grad w). For a thin plate, integrate the shear terms at the "
        "element centre with two instances, as 'shear_treatment' describes.");
    p.addRequired("in_plane_displacement",
                  ParameterKind::StringList,
                  "The two variables of the in-plane displacements (m), in the order u along x, v "
                  "along y. Any other count is an error.");
    p.addRequired("transverse_displacement",
                  ParameterKind::String,
                  "Name of the variable holding the transverse deflection w (m), measured positive "
                  "in the direction in which a positive transverse load acts.");
    p.addRequired("section_rotation",
                  ParameterKind::StringList,
                  "The two variables of the rotations (rad) of the normal in the x-z and y-z "
                  "planes, in the order phi_x, phi_y. phi_x is positive when it adds to dw/dx in "
                  "the shear resultant Q_x = S (phi_x + dw/dx). Any other count is an error.");
    p.addOptional("shear_treatment",
                  ParameterKind::String,
                  std::string("include"),
                  "Which terms this instance contributes: 'include' (all of them), 'exclude' "
                  "(every term but the transverse shear forces) or 'only' (the transverse shear "
                  "forces alone). An 'exclude' instance and an 'only' instance with quadrature = "
                  "midpoint and integration = reduced integrate the shear terms at the "
                  "element centre, which removes shear locking in thin plates. Default include: "
                  "one instance assembles the whole model.");
    p.addOptional(
        "in_plane_load",
        ParameterKind::StringList,
        std::vector<std::string>{"0", "0"},
        "Distributed in-plane load (f_x, f_y) per unit area (N/m^2), each a number, a registered "
        "function or an expression of x, y, z, t and the fields. It is the right side of the "
        "in-plane equilibrium -div(N) = f, with N the in-plane force, so in the balance law "
        "dm/dt + div F = s of u and v it is part of the source s. Default 0, 0: no load.");
    addModelVariables(
        p, {"in_plane_displacement", "transverse_displacement", "section_rotation"}, "model");
    return p;
  }
  explicit PlateFirstOrder(const InputParameters & p)
      : StructuralKernel(p, true, true), _shear(shearTreatment(p.getString("shear_treatment")))
  {
  }

  void initialSetup(Problem & problem) override
  {
    StructuralKernel::initialSetup(problem);
    const auto in_plane = _params.getStringList("in_plane_displacement");
    const auto rotations = _params.getStringList("section_rotation");
    if (in_plane.size() != 2 || rotations.size() != 2)
      throw InputError("'in_plane_displacement' and 'section_rotation' need two names each.");
    _u = problem.variableIndex(in_plane[0]);
    _v = problem.variableIndex(in_plane[1]);
    _w = problem.variableIndex(_params.getString("transverse_displacement"));
    _px = problem.variableIndex(rotations[0]);
    _py = problem.variableIndex(rotations[1]);
    const auto load = _params.getStringList("in_plane_load");
    if (load.size() != 2)
      throw InputError("'" + this->name() + "': 'in_plane_load' needs two values, (f_x, f_y).");
    _fx.setup(problem, load[0], this->name() + "', in-plane load f_x '");
    _fy.setup(problem, load[1], this->name() + "', in-plane load f_y '");
    const std::string & name = variableName();
    if (name == in_plane[0])
      _eq = 0;
    else if (name == in_plane[1])
      _eq = 1;
    else if (name == _params.getString("transverse_displacement"))
      _eq = 2;
    else if (name == rotations[0])
      _eq = 3;
    else if (name == rotations[1])
      _eq = 4;
    else
      throw InputError("The variable '" + name + "' of kernel '" + this->name() +
                       "' is none of the five plate variables.");
  }

  bool hasFlux() const override { return true; }
  bool hasSource() const override { return _eq >= 2 || _shear != ShearTreatment::Only; }

protected:
  /// The in-plane load of a plate is the vector 'in_plane_load', (f_x, f_y).
  bool scalarAxialLoad() const override { return false; }

private:
  struct Resultants
  {
    ADReal n_xx, n_yy, n_xy, m_xx, m_yy, m_xy, q_x, q_y;
  };

  Resultants resultants(const QpContext & ctx, const Section & s) const
  {
    const auto & gu = ctx.gradient(_u);
    const auto & gv = ctx.gradient(_v);
    const auto & gw = ctx.gradient(_w);
    const auto & gpx = ctx.gradient(_px);
    const auto & gpy = ctx.gradient(_py);
    ADReal e_xx = gu[0], e_yy = gv[1], e_xy = gu[1] + gv[0];
    if (_von_karman)
    {
      e_xx += 0.5 * gw[0] * gw[0];
      e_yy += 0.5 * gw[1] * gw[1];
      e_xy += gw[0] * gw[1];
    }
    const ADReal k_xx = gpx[0], k_yy = gpy[1], k_xy = gpx[1] + gpy[0];
    const double shear_factor = 0.5 * (1.0 - _nu);
    Resultants out;
    out.n_xx = s.A * (e_xx + _nu * e_yy) + s.B * (k_xx + _nu * k_yy) - s.NT;
    out.n_yy = s.A * (e_yy + _nu * e_xx) + s.B * (k_yy + _nu * k_xx) - s.NT;
    out.n_xy = shear_factor * (s.A * e_xy + s.B * k_xy);
    out.m_xx = s.B * (e_xx + _nu * e_yy) + s.D * (k_xx + _nu * k_yy) - s.MT;
    out.m_yy = s.B * (e_yy + _nu * e_xx) + s.D * (k_yy + _nu * k_xx) - s.MT;
    out.m_xy = shear_factor * (s.B * e_xy + s.D * k_xy);
    out.q_x = s.S * (ctx.value(_px) + gw[0]);
    out.q_y = s.S * (ctx.value(_py) + gw[1]);
    return out;
  }

public:
  void flux(const QpContext & ctx, const Section & s, ADVector3 & F) const override
  {
    const Resultants r = resultants(ctx, s);
    if (_shear == ShearTreatment::Only && _eq != 2)
      return; // the shear forces appear only in the transverse equation
    switch (_eq)
    {
    case 0:
      F[0] = r.n_xx;
      F[1] = r.n_xy;
      break;
    case 1:
      F[0] = r.n_xy;
      F[1] = r.n_yy;
      break;
    case 2:
    {
      if (_shear != ShearTreatment::Exclude)
      {
        F[0] = r.q_x;
        F[1] = r.q_y;
      }
      if (_von_karman && _shear != ShearTreatment::Only)
      {
        const auto & gw = ctx.gradient(_w);
        F[0] += r.n_xx * gw[0] + r.n_xy * gw[1];
        F[1] += r.n_xy * gw[0] + r.n_yy * gw[1];
      }
      break;
    }
    case 3:
      F[0] = r.m_xx;
      F[1] = r.m_xy;
      break;
    default:
      F[0] = r.m_xy;
      F[1] = r.m_yy;
      break;
    }
  }

  ADReal source(const QpContext & ctx, const Section & s) const override
  {
    const bool shear_only = _shear == ShearTreatment::Only;
    switch (_eq)
    {
    case 0:
      return shear_only ? ADReal(0.0) : -ctx.data_fraction * _fx.value(ctx);
    case 1:
      return shear_only ? ADReal(0.0) : -ctx.data_fraction * _fy.value(ctx);
    case 2:
      return shear_only ? ADReal(0.0)
                        : _cf * ctx.value(_w) - ctx.data_fraction * _q->value(ctx.x, ctx.time);
    case 3:
      return _shear == ShearTreatment::Exclude ? ADReal(0.0) : resultants(ctx, s).q_x;
    default:
      return _shear == ShearTreatment::Exclude ? ADReal(0.0) : resultants(ctx, s).q_y;
    }
  }

  std::vector<double> sectionStress(const QpContext & ctx, double z) const override
  {
    const auto & gu = ctx.gradient(_u);
    const auto & gv = ctx.gradient(_v);
    const auto & gw = ctx.gradient(_w);
    const auto & gpx = ctx.gradient(_px);
    const auto & gpy = ctx.gradient(_py);
    double e_xx = gu[0].value(), e_yy = gv[1].value(), e_xy = gu[1].value() + gv[0].value();
    if (_von_karman)
    {
      e_xx += 0.5 * gw[0].value() * gw[0].value();
      e_yy += 0.5 * gw[1].value() * gw[1].value();
      e_xy += gw[0].value() * gw[1].value();
    }
    return plateStress(ctx,
                       z,
                       e_xx + z * gpx[0].value(),
                       e_yy + z * gpy[1].value(),
                       e_xy + z * (gpx[1].value() + gpy[0].value()));
  }

private:
  ShearTreatment _shear;
  int _u = -1, _v = -1, _w = -1, _px = -1, _py = -1, _eq = 0;
  FieldCoefficient _fx, _fy;
};

/// The position of variable 'name' in 'names', or -1.
int
indexOf(const std::vector<std::string> & names, const std::string & name)
{
  const auto it = std::find(names.begin(), names.end(), name);
  return it == names.end() ? -1 : static_cast<int>(it - names.begin());
}

/// A truss: straight bars of a line mesh in a space of one, two or three dimensions, which carry
/// the axial force N = EA eps only, with eps = t . du/ds the stretch along the bar's direction t.
/// The equation of the displacement u_i is -d/ds (N t_i) = f_i A, with the flux N t_i t.
class Truss : public Kernel
{
public:
  static InputParameters validParams()
  {
    InputParameters p = Kernel::validParams();
    p.setClassDescription(
        "A truss: the straight bars of a line mesh in a space of one, two or three dimensions "
        "carry the axial force N = E A epsilon and no bending, with epsilon = e . du/dl the "
        "stretch along the unit direction e of the bar and l the length along it (m). In the "
        "balance law dm/dt + div F = s of the displacement u_i, the flux is F = -N e_i e and the "
        "source is A b_i, with b the 'body_force_density' per unit volume, which the area turns "
        "into a "
        "load per unit length.");
    p.addRequired("displacement",
                  ParameterKind::StringList,
                  "The displacement variables (m), one per dimension of space, in the order of the "
                  "coordinate axes.");
    p.addRequired("Young_modulus", ParameterKind::Real, "Young's modulus E (Pa).");
    p.setRange("Young_modulus", ParameterRange::Positive);
    p.addRequired("area", ParameterKind::Real, "The area A of the cross-section (m^2).");
    p.setRange("area", ParameterRange::Positive);
    p.addOptional("body_force_density",
                  ParameterKind::RealList,
                  std::vector<double>{},
                  "The body force b per unit volume (N/m^3), one value per displacement. Default "
                  "none: no distributed load.");
    addModelVariables(p, {"displacement"}, "member");
    return p;
  }
  explicit Truss(const InputParameters & p)
      : Kernel(p), _EA(p.getReal("Young_modulus") * p.getReal("area")), _area(p.getReal("area"))
  {
  }
  void initialSetup(Problem & problem) override
  {
    Kernel::initialSetup(problem);
    _mesh = &problem.mesh();
    const auto names = _params.getStringList("displacement");
    if (static_cast<int>(names.size()) != _mesh->spaceDimension())
      throw InputError("'" + name() + "': a truss takes one displacement per dimension of space.");
    _disp.clear();
    for (const auto & n : names)
      _disp.push_back(problem.variableIndex(n));
    _eq = indexOf(names, variableName());
    if (_eq < 0)
      throw InputError("'" + name() + "': its variable is none of the displacements.");
    const auto force = _params.getRealList("body_force_density");
    if (!force.empty() && force.size() != names.size())
      throw InputError("'" + name() + "': 'body_force_density' takes one value per displacement.");
    _force = force.empty() ? 0.0 : force[_eq];
  }
  bool hasFlux() const override { return true; }
  bool hasSource() const override { return _force != 0.0; }
  void computeFlux(const QpContext & ctx, ADVector3 & F) const override
  {
    const Element & el = _mesh->element(ctx.element);
    const Point a = _mesh->node(el.nodes[0]), b = _mesh->node(el.nodes[1]);
    Point t{b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    const double L = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    for (int k = 0; k < 3; ++k)
      t[k] /= L;
    ADReal eps(0.0);
    for (std::size_t j = 0; j < _disp.size(); ++j)
    {
      const auto & g = ctx.gradient(_disp[j]);
      eps += t[j] * (g[0] * t[0] + g[1] * t[1] + g[2] * t[2]);
    }
    const ADReal N = _EA * eps;
    for (int k = 0; k < 3; ++k)
      F[k] = N * t[_eq] * t[k];
  }
  ADReal computeSource(const QpContext & ctx) const override
  {
    return -ctx.data_fraction * _force * _area;
  }
  bool isLoad() const override { return _force != 0.0; }

private:
  double _EA, _area, _force = 0.0;
  const Mesh * _mesh = nullptr;
  std::vector<int> _disp;
  int _eq = 0;
};

/// A shell of flat facets: each quadrilateral of a surface mesh in three dimensions is a flat
/// shell with its own axes e1, e2 (in its plane) and e3 (its normal).  The global displacements u
/// and rotations theta give the local u_l = R u and theta_l = R theta (R has the rows e1, e2,
/// e3), the rotations of the normal beta = (theta_l2, -theta_l1), and the strains
///   membrane:  eps_ab = sym d_a u_lb,               N = A [eps] + B [kappa] - N_T I
///   bending:   kappa_ab = sym d_a beta_b,           M = B [eps] + D [kappa] - M_T I
///   shear:     gamma_a = d_a w_l + beta_a,          Q = S gamma
///   drilling:  omega = theta_l3 - (d_1 u_l2 - d_2 u_l1) / 2,   m = (1 - nu)/2 A omega
/// with [e] = (1 - nu) e + nu tr(e) I and the section A, B, D, S, N_T and M_T of the plates
/// (MaterialSection), integrated through the thickness along e3.  The drilling term ties the
/// rotation about the normal to the rotation of the membrane, which it is in the continuum
/// (Hughes and Brezzi), so that the six unknowns of a node have a stiffness where facets meet at
/// an angle.  The virtual work N : d eps + M : d kappa + Q . d gamma + m d omega gives the flux
/// and the source of each global equation.  The shear is integrated at the centre of the element
/// (shear_treatment), which keeps thin shells from locking.
class Shell : public Kernel
{
public:
  static InputParameters validParams()
  {
    InputParameters p = Kernel::validParams();
    p.setClassDescription(
        "A shell of flat facets on a surface mesh of four-node quadrilaterals in three "
        "dimensions: membrane, Mindlin bending and transverse shear in the axes of each facet, "
        "and the rotation about the normal tied to the rotation of the membrane, so that the six "
        "unknowns of a node have a stiffness where facets meet at an angle. The unknowns are the "
        "displacements and the rotations about the global axes. The section is that of "
        "plate_first_order given by its material: the membrane, coupling, bending and shear "
        "stiffnesses and the thermal force and moment are the integrals of the material law "
        "through the thickness H, so a graded section and a thermal strain enter as in a plate. "
        "'body_force_density' is the load per unit volume, which the thickness turns into a load "
        "per "
        "unit area.");
    p.addRequired("displacement",
                  ParameterKind::StringList,
                  "The displacement variables (m) along x, y and z.");
    p.addRequired("rotation",
                  ParameterKind::StringList,
                  "The rotation variables (rad) about the global axes x, y and z.");
    p.addRequired("Young_modulus",
                  ParameterKind::Function,
                  "Young's modulus E (Pa): a constant, a function, or an expression of the fields, "
                  "the properties and the coordinates. It is evaluated at the point x + z n "
                  "through the thickness, with x the point of the mid-surface, n the unit normal "
                  "of the facet and z (m) the height above the mid-surface, so that on a flat "
                  "shell in the plane z = 0 an expression of z gives the functionally graded "
                  "section of a plate.");
    p.addRequired("Poisson_ratio",
                  ParameterKind::Real,
                  "Poisson's ratio nu (dimensionless), with -1 < nu < 1/2.");
    p.addRequired("thickness", ParameterKind::Real, "The thickness H (m).");
    p.setRange("thickness", ParameterRange::Positive);
    p.addOptional("shear_correction_factor",
                  ParameterKind::Real,
                  5.0 / 6.0,
                  "The shear correction factor K_s (dimensionless). Default 5/6, the value of a "
                  "homogeneous section.");
    p.setRange("shear_correction_factor", ParameterRange::Positive);
    MaterialSection::addParams(p);
    p.addOptional("body_force_density",
                  ParameterKind::RealList,
                  std::vector<double>{},
                  "The body force per unit volume (N/m^3) along x, y and z. Default none: no "
                  "distributed load.");
    p.addOptional("shear_treatment",
                  ParameterKind::String,
                  std::string("include"),
                  "Which terms this instance contributes: 'include' (all of them), 'exclude' (all "
                  "but the transverse shear) or 'only' (the transverse shear alone). An 'exclude' "
                  "instance and an 'only' instance with quadrature = midpoint and "
                  "integration = reduced integrate the shear at the centre of the element, "
                  "which keeps thin shells free of shear locking. Default include: one instance "
                  "assembles every term.");
    addModelVariables(p, {"displacement", "rotation"}, "member");
    return p;
  }
  explicit Shell(const InputParameters & p)
      : Kernel(p), _nu(p.getReal("Poisson_ratio")), _h(p.getReal("thickness"))
  {
    if (!(_nu > -1.0 && _nu < 0.5))
      throw InputError("'" + name() + "': Poisson's ratio must lie between -1 and 0.5.");
    const auto treatment = shearTreatmentFromName(p.getString("shear_treatment"));
    if (!treatment)
      throw InputError("'" + name() + "': 'shear_treatment' is 'include', 'exclude' or 'only'.");
    _membrane = *treatment != ShearTreatment::Only;
    _shear = *treatment != ShearTreatment::Exclude;
  }
  void initialSetup(Problem & problem) override
  {
    Kernel::initialSetup(problem);
    _mesh = &problem.mesh();
    if (_mesh->spaceDimension() != 3 || _mesh->dimension() != 2)
      throw InputError("'" + name() + "': a shell takes a surface mesh in three dimensions.");
    for (const auto & el : _mesh->elements())
      if (activeOnBlock(el.block) && el.type != ElementType::Quad4)
        throw InputError("'" + name() + "': a shell is a flat facet of four nodes, so it takes " +
                         "Quad4 elements, not " + elementTypeName(el.type) + ".");
    auto names = _params.getStringList("displacement");
    const auto rotations = _params.getStringList("rotation");
    if (names.size() != 3 || rotations.size() != 3)
      throw InputError("'" + name() + "': a shell takes three displacements and three rotations.");
    names.insert(names.end(), rotations.begin(), rotations.end());
    _vars.clear();
    for (const auto & n : names)
      _vars.push_back(problem.variableIndex(n));
    _eq = indexOf(names, variableName());
    if (_eq < 0)
      throw InputError("'" + name() +
                       "': its variable is none of the displacements and rotations.");
    const auto force = _params.getRealList("body_force_density");
    if (!force.empty() && force.size() != 3)
      throw InputError("'" + name() + "': 'body_force_density' takes three values, in x, y and z.");
    _force = force.empty() || _eq >= 3 ? 0.0 : force[_eq];
    _law.setup(problem, _params, name(), true, true, _nu, 1.0, _h, 0.0, 0.0);
  }
  bool hasFlux() const override { return true; }
  bool hasSource() const override { return true; }
  bool isLoad() const override { return _force != 0.0 && _membrane; }

  void computeFlux(const QpContext & ctx, ADVector3 & F) const override
  {
    const Terms t = terms(ctx);
    // The flux of equation i: sum_a c_a e_a, with c_a = sum_k R_ki dW/d(d_a q_lk) for the
    // displacements (q = u) or the rotations (q = theta).
    const bool rotation = _eq >= 3;
    const int i = _eq % 3;
    for (int a = 0; a < 2; ++a)
    {
      ADReal c(0.0);
      for (int k = 0; k < 3; ++k)
        c += t.R[k][i] * (rotation ? t.dtheta[k][a] : t.du[k][a]);
      for (int d = 0; d < 3; ++d)
        F[d] += c * t.R[a][d];
    }
  }
  ADReal computeSource(const QpContext & ctx) const override
  {
    if (_eq < 3)
      return _membrane ? ADReal(-ctx.data_fraction * _force * _h) : ADReal(0.0);
    const Terms t = terms(ctx);
    ADReal s(0.0);
    for (int k = 0; k < 3; ++k)
      s += t.R[k][_eq - 3] * t.theta[k];
    return s;
  }

private:
  /// The derivatives of the virtual work by the local gradients of the displacements (du[k][a]
  /// by d_a u_lk), of the rotations (dtheta[k][a]) and by the local rotations (theta[k]), and
  /// the axes R of the facet.
  struct Terms
  {
    double R[3][3];
    ADReal du[3][2], dtheta[3][2], theta[3];
  };
  /// The local gradients G[k][a] = d_a u_lk of the displacements and H[k][a] = d_a theta_lk of
  /// the rotations, and the local rotations theta_lk, in the axes of the facet.
  struct LocalFields
  {
    ADReal G[3][2], H[3][2], theta[3];
  };

  Terms terms(const QpContext & ctx) const
  {
    Terms t;
    const std::array<Point, 3> axes = elementAxes(ctx.element);
    for (int a = 0; a < 3; ++a)
      for (int k = 0; k < 3; ++k)
        t.R[a][k] = axes[a][k];
    const LocalFields local = localFields(ctx, t.R);
    // The section, integrated through the thickness along the normal e3.
    const Section s = _law.integrate(ctx, axes[2]);
    if (_membrane)
      addMembraneTerms(s, local, t);
    if (_shear)
      addShearTerms(s, local, t);
    return t;
  }

  /// The axes of the facet of element @p e: e3 normal to the diagonals, e1 along the first side
  /// and e2 = e3 x e1.
  std::array<Point, 3> elementAxes(Index e) const
  {
    const Element & el = _mesh->element(e);
    const auto x = [&](int k) { return _mesh->node(el.nodes[k]); };
    const auto unit = [](const Point & v)
    {
      const double n = norm(v);
      return Point{v[0] / n, v[1] / n, v[2] / n};
    };
    const Point e3 = unit(cross(x(2) - x(0), x(3) - x(1)));
    Point e1 = x(1) - x(0);
    const double along = dot(e1, e3);
    for (int k = 0; k < 3; ++k)
      e1[k] -= along * e3[k];
    e1 = unit(e1);
    return {e1, cross(e3, e1), e3};
  }

  /// The local gradients and rotations of the point of @p ctx in the axes @p R.
  LocalFields localFields(const QpContext & ctx, const double (&R)[3][3]) const
  {
    LocalFields f;
    for (int k = 0; k < 3; ++k)
      for (int j = 0; j < 3; ++j)
      {
        const auto & gu = ctx.gradient(_vars[j]);
        const auto & gt = ctx.gradient(_vars[3 + j]);
        f.theta[k] += R[k][j] * ctx.value(_vars[3 + j]);
        for (int a = 0; a < 2; ++a)
        {
          const ADReal du = gu[0] * R[a][0] + gu[1] * R[a][1] + gu[2] * R[a][2];
          const ADReal dt = gt[0] * R[a][0] + gt[1] * R[a][1] + gt[2] * R[a][2];
          f.G[k][a] += R[k][j] * du;
          f.H[k][a] += R[k][j] * dt;
        }
      }
    return f;
  }

  /// The membrane, bending and drilling terms of the virtual work.
  void addMembraneTerms(const Section & s, const LocalFields & f, Terms & t) const
  {
    const auto & G = f.G;
    const auto & H = f.H;
    const double shear_factor = 0.5 * (1.0 - _nu);
    // Membrane: eps = (G00, G11, G01 + G10).  Bending: beta = (theta_l2, -theta_l1), kappa =
    // (d_1 beta_1, d_2 beta_2, d_1 beta_2 + d_2 beta_1) = (H[1][0], -H[0][1], -H[0][0] +
    // H[1][1]).
    const ADReal e11 = G[0][0], e22 = G[1][1], g12 = G[0][1] + G[1][0];
    const ADReal k11 = H[1][0], k22 = -H[0][1], k12 = H[1][1] - H[0][0];
    const ADReal N11 = s.A * (e11 + _nu * e22) + s.B * (k11 + _nu * k22) - s.NT;
    const ADReal N22 = s.A * (e22 + _nu * e11) + s.B * (k22 + _nu * k11) - s.NT;
    const ADReal N12 = shear_factor * (s.A * g12 + s.B * k12);
    const ADReal M11 = s.B * (e11 + _nu * e22) + s.D * (k11 + _nu * k22) - s.MT;
    const ADReal M22 = s.B * (e22 + _nu * e11) + s.D * (k22 + _nu * k11) - s.MT;
    const ADReal M12 = shear_factor * (s.B * g12 + s.D * k12);
    // Drilling: omega = theta_l3 - (d_1 u_l2 - d_2 u_l1) / 2, with the in-plane shear
    // stiffness (1 - nu)/2 A of the membrane, G H in a homogeneous section.
    const ADReal m = shear_factor * s.A * (f.theta[2] - 0.5 * (G[1][0] - G[0][1]));
    t.du[0][0] += N11;
    t.du[1][1] += N22;
    t.du[0][1] += N12 + 0.5 * m;
    t.du[1][0] += N12 - 0.5 * m;
    t.theta[2] += m;
    t.dtheta[1][0] += M11;
    t.dtheta[0][1] -= M22;
    t.dtheta[0][0] -= M12;
    t.dtheta[1][1] += M12;
  }

  /// The transverse shear terms of the virtual work, with gamma = (d_1 w_l + theta_l2, d_2 w_l -
  /// theta_l1).
  static void addShearTerms(const Section & s, const LocalFields & f, Terms & t)
  {
    const ADReal Q1 = s.S * (f.G[2][0] + f.theta[1]), Q2 = s.S * (f.G[2][1] - f.theta[0]);
    t.du[2][0] += Q1;
    t.du[2][1] += Q2;
    t.theta[1] += Q1;
    t.theta[0] -= Q2;
  }

  double _nu, _h, _force = 0.0;
  bool _membrane = true, _shear = true;
  MaterialSection _law;
  const Mesh * _mesh = nullptr;
  std::vector<int> _vars;
  int _eq = 0;
};

} // namespace

std::vector<std::vector<double>>
sectionStressAtCentroids(Problem & problem, const std::string & kernel, double z)
{
  auto k = std::dynamic_pointer_cast<Kernel>(problem.object(kernel));
  if (!k)
    throw InputError("'" + kernel + "' is not a kernel.");
  const auto * section = dynamic_cast<const SectionKernel *>(k.get());
  std::vector<std::vector<double>> out;
  problem.centroidContexts(
      [&](QpContext & ctx, int block)
      {
        auto row = section && k->activeOnBlock(block) ? section->sectionStress(ctx, z)
                                                      : std::vector<double>{};
        if (row.empty() && k->activeOnBlock(block))
          throw InputError("'" + kernel + "' is not a structural member with a section.");
        out.push_back(std::move(row));
      });
  return out;
}

void
registerStructuralMemberObjects(Factory & f)
{
  const std::string m = "solid_mechanics";
  f.add<BeamEulerBernoulliMixed>("beam_Euler-Bernoulli_mixed", ObjectCategory::Kernel, m);
  f.add<BeamTimoshenkoDisplacement>("beam_Timoshenko_displacement", ObjectCategory::Kernel, m);
  f.add<BeamTimoshenkoMixed>("beam_Timoshenko_mixed", ObjectCategory::Kernel, m);
  f.add<CircularPlateFirstOrder>("circular_plate_first_order", ObjectCategory::Kernel, m);
  f.add<CircularPlateClassicalMixed>("circular_plate_classical_mixed", ObjectCategory::Kernel, m);
  f.add<PlateFirstOrder>("plate_first_order", ObjectCategory::Kernel, m);
  f.add<Shell>("shell", ObjectCategory::Kernel, m);
  f.add<Truss>("truss", ObjectCategory::Kernel, m);
}

} // namespace dualmesh
