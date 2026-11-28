// SPDX-License-Identifier: LGPL-2.1-or-later
//
// Property objects compute named properties at integration points (for example a
// conductivity, a stress tensor, or beam stiffness coefficients).  Kernels and
// boundary conditions look these properties up by name, which decouples the
// physics (kernels) from the constitutive models (property objects).
#pragma once

#include "dualmesh/base/Object.h"
#include "dualmesh/base/QpContext.h"

#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace dualmesh
{

/// Name -> (offset, number of components) of property storage.
class PropertyRegistry
{
public:
  /// Declare a property; returns its id (storage offset).  Declaring the same
  /// name twice with the same size returns the existing id.
  int declare(const std::string & name, int components);
  /// Look up a property to read it; throws a helpful error if it does not exist.  The
  /// property is marked as read (see isRead).
  int id(const std::string & name) const;
  int components(const std::string & name) const;
  bool has(const std::string & name) const { return _props.count(name) > 0; }
  int size() const { return _size; }
  const std::map<std::string, std::pair<int, int>> & all() const { return _props; }
  /// Mark a property as read by an object that found it in all() (an expression).
  void markRead(const std::string & name) const;
  /// Whether some object reads the property at @p offset (its id).  Every reader finds a
  /// property through id(), or, an expression, through all() and markRead(), so a property
  /// object may skip an output that nobody reads.  The marks are made while objects are set up
  /// and before a post-processor evaluates, never inside a threaded loop.
  bool isRead(int offset) const { return _read.count(offset) > 0; }

private:
  std::map<std::string, std::pair<int, int>> _props;
  int _size = 0;
  mutable std::set<int> _read;
};

class Property : public Object
{
public:
  explicit Property(const InputParameters & params);
  static InputParameters validParams();

  void initialSetup(Problem & problem) override;
  /// Declare the properties this property object provides.
  virtual void declareProperties(PropertyRegistry & registry) = 0;
  /// Compute the declared properties at an integration point.
  virtual void computeProperties(QpContext & ctx) const = 0;

  /// Number of history values this property object keeps at every integration point
  /// (zero for a property object without history).  The history is the state at the
  /// end of the last accepted time step; computeProperties() reads it through
  /// ctx.state_old + stateOffset() and writes the state reached at the current
  /// iterate through ctx.state_new + stateOffset().
  virtual int stateSize() const { return 0; }
  /// For a property of this object that has a history: its value at the start of the step at
  /// the point of @p ctx, in @p value, given the place @p property of the property in the
  /// registry.  False for any other property.
  virtual bool startValue(const QpContext & /*ctx*/, int /*property*/, double & /*value*/) const
  {
    return false;
  }
  int stateOffset() const { return _state_offset; }
  void setStateOffset(int offset) { _state_offset = offset; }

  const std::set<int> & blocks() const { return _blocks; }
  bool activeOnBlock(int b) const { return _blocks.empty() || _blocks.count(b); }

  /// Resolve 'property_factors' against the registry, once this property object
  /// has declared its properties.
  void setupPropertyFactors(const PropertyRegistry & registry);
  /// Multiply the scaled properties by their factors; called by the problem
  /// right after computeProperties().
  void applyPropertyFactors(QpContext & ctx) const;

protected:
  int coupledVariable(Problem & problem, const std::string & param) const;
  /// Whether the object applies the factor of 'property_factors' named @p name itself, to a
  /// quantity that it does not declare as a property (the creep rate of a stress object).
  virtual bool appliesFactorItself(const std::string & /*name*/) const { return false; }
  std::set<int> _blocks;
  int _state_offset = 0;
  /// (storage offset, components, factor) of each scaled property.
  std::vector<std::tuple<int, int, double>> _property_factors;
};

} // namespace dualmesh
