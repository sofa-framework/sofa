/******************************************************************************
*                 SOFA, Simulation Open-Framework Architecture                *
*                    (c) 2006 INRIA, USTL, UJF, CNRS, MGH                     *
*                                                                             *
* This program is free software; you can redistribute it and/or modify it     *
* under the terms of the GNU Lesser General Public License as published by    *
* the Free Software Foundation; either version 2.1 of the License, or (at     *
* your option) any later version.                                             *
*                                                                             *
* This program is distributed in the hope that it will be useful, but WITHOUT *
* ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or       *
* FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License *
* for more details.                                                           *
*                                                                             *
* You should have received a copy of the GNU Lesser General Public License    *
* along with this program. If not, see <http://www.gnu.org/licenses/>.        *
*******************************************************************************
* Authors: The SOFA Team and external contributors (see Authors.txt)          *
*                                                                             *
* Contact information: contact@sofa-framework.org                             *
******************************************************************************/
#pragma once

#include <sofa/core/config.h>

#include <string>
#include <sstream>
#include <cassert>
#include <unordered_map>

namespace sofa::core
{

/// Types of vectors that can be stored in State
enum class VecType : uint8_t
{
    V_ALL = 0,
    V_COORD,
    V_DERIV,
    V_MATDERIV,
};

static constexpr inline VecType V_ALL = (VecType::V_ALL);
static constexpr inline VecType V_COORD = (VecType::V_COORD);
static constexpr inline VecType V_DERIV = (VecType::V_DERIV);
static constexpr inline VecType V_MATDERIV = (VecType::V_MATDERIV);

SOFA_CORE_API extern const std::unordered_map<VecType, std::string> VecTypeLabels;

inline std::ostream& operator<<( std::ostream& out, const VecType& v )
{
    out << VecTypeLabels.at(v);
    return out;
}

/// Access granted by a vector id. Ordered so that an id may be converted
/// into another one with a lower or equal access (write -> read), never higher.
enum class VecAccess : uint8_t
{
    V_READ=0,
    V_WRITE,
};

static constexpr inline VecAccess V_READ = VecAccess::V_READ;
static constexpr inline VecAccess V_WRITE = VecAccess::V_WRITE;

/// Standard (statically allocated) vectors of each type. DYNAMIC_INDEX is the
/// first index used for dynamically allocated vectors.
/// The names and groups of the standard vectors are in VecId.cpp, in the same order.
enum class CoordState : uint8_t
{
    NULL_STATE,
    POSITION,
    REST_POSITION,
    FREE_POSITION,
    RESET_POSITION,
    DYNAMIC_INDEX
};

enum class DerivState : uint8_t
{
    NULL_STATE,
    VELOCITY,
    RESET_VELOCITY,
    FREE_VELOCITY,
    NORMAL,
    FORCE,
    EXTERNAL_FORCE,
    DX,
    DFORCE,
    DYNAMIC_INDEX
};

enum class MatrixDerivState : uint8_t
{
    NULL_STATE,
    CONSTRAINT_JACOBIAN,
    MAPPING_JACOBIAN,
    DYNAMIC_INDEX
};

/// Type of vectors whose standard vectors are listed in the enum State (V_ALL if it is not such an enum)
template <class State> inline constexpr VecType StandardVecType = V_ALL;
template <> inline constexpr VecType StandardVecType<CoordState> = V_COORD;
template <> inline constexpr VecType StandardVecType<DerivState> = V_DERIV;
template <> inline constexpr VecType StandardVecType<MatrixDerivState> = V_MATDERIV;

/// First index used for dynamically allocated vectors of the given type (0 for V_ALL)
constexpr unsigned int getFirstDynamicIndex(VecType t)
{
    switch (t)
    {
        case V_COORD:    return static_cast<unsigned int>(CoordState::DYNAMIC_INDEX);
        case V_DERIV:    return static_cast<unsigned int>(DerivState::DYNAMIC_INDEX);
        case V_MATDERIV: return static_cast<unsigned int>(MatrixDerivState::DYNAMIC_INDEX);
        default:         return 0;
    }
}

/// This is a base class for TVecId that contains all the data stored.
///
/// @note TVecId itself stores no data, in order to be able to convert between templates inplace with reinterpret_cast
/// for performance reasons (typically when working with TMultiVecId instances, which would otherwise copy maps of TVecId).
/// This is (a little) less efficient for non V_ALL versions, but is without comparison with the loss of performance
/// with the typical operation of passing a stored "TMultiVecId<!V_ALL,V_WRITE>" to a method taking a "const TMultiVecId<V_ALL,V_READ>&".
class SOFA_CORE_API BaseVecId
{
public:
    [[nodiscard]] constexpr VecType getType() const
    {
        return type;
    }

    [[nodiscard]] constexpr unsigned int getIndex() const
    {
        return index;
    }

    [[nodiscard]] constexpr bool isNull() const
    {
        return index == 0;
    }

    /// Name of the vector, e.g. "position(V_COORD)", or "12(V_DERIV)" for a dynamic one
    [[nodiscard]] std::string getName() const;

    /// Group of the vector, as displayed in the GUI. Empty for null and dynamic vectors.
    [[nodiscard]] std::string getGroup() const;

    VecType type;
    unsigned int index;

protected:
    constexpr BaseVecId(VecType t, unsigned int i)
        : type(t), index(i)
    {}
};

struct VecIdProperties
{
    std::string label;
    std::string group;
};

/// Identify a vector stored in State.
/// This class is templated in order to create different variations:
/// - vtype: a specific type of vector (V_COORD, V_DERIV, V_MATDERIV), or any type (V_ALL).
///   A specific id converts implicitly to a V_ALL id, the other way around is explicit.
/// - vaccess: read-only or read/write access. A write id converts to a read id, never the other way around.
template <VecType vtype, VecAccess vaccess>
class TVecId : public BaseVecId
{
public:
    using MyVecId = TVecId;

    ///< This is the first index used for dynamically allocated vectors (0 for V_ALL)
    static constexpr uint8_t V_FIRST_DYNAMIC_INDEX = static_cast<uint8_t>(getFirstDynamicIndex(vtype));

    constexpr TVecId() : BaseVecId(vtype, 0) { }

    explicit constexpr TVecId(unsigned int i) requires (vtype != V_ALL)
        : BaseVecId(vtype, i) { }

    constexpr TVecId(VecType t, unsigned int i) requires (vtype == V_ALL)
        : BaseVecId(t, i) { }

    /// Id of a standard vector, e.g. VecCoordId::state<CoordState::POSITION>()
    template<auto v_state>
        requires (vtype != V_ALL && StandardVecType<decltype(v_state)> == vtype)
    static constexpr TVecId state()
    {
        return TVecId(static_cast<unsigned int>(v_state));
    }

    /// Copy from another VecId, possibly with another type and access, with the constraints:
    /// - the types must be compatible: the same type, or one of them is V_ALL.
    ///   The conversion from V_ALL to a specific type is explicit.
    /// - the access must be compatible (i.e. cannot create a write-access VecId from a read-only VecId).
    template<VecType vtype2, VecAccess vaccess2>
        requires (vtype == vtype2 || vtype == V_ALL || vtype2 == V_ALL)
    constexpr explicit(vtype != V_ALL && vtype2 == V_ALL) TVecId(const TVecId<vtype2, vaccess2>& v)
        : BaseVecId(vtype == V_ALL ? v.getType() : vtype, v.getIndex())
    {
        static_assert(vaccess2 >= vaccess, "Copy from a read-only vector id into a read/write vector id is forbidden.");
        assert(vtype == V_ALL || v.getType() == vtype);
    }

    /// Assignment follows the same rules as the conversions above, except that
    /// assigning a V_ALL id to a specific one does not need to be explicit.
    template<VecType vtype2, VecAccess vaccess2>
        requires (vtype == vtype2 || vtype == V_ALL || vtype2 == V_ALL)
    constexpr TVecId& operator=(const TVecId<vtype2, vaccess2>& other)
    {
        return *this = TVecId(other);
    }

    /// Two ids are equal if they have the same type and index, whatever their access
    template<VecType vtype2, VecAccess vaccess2>
    constexpr bool operator==(const TVecId<vtype2, vaccess2>& v) const
    {
        return getType() == v.getType() && getIndex() == v.getIndex();
    }

    static constexpr TVecId null()
    {
        return TVecId();
    }

    friend inline std::ostream& operator << ( std::ostream& out, const TVecId& v )
    {
        out << v.getName();
        return out;
    }
};

/// @deprecated Former base class of TVecId providing its static members, now in TVecId itself
template <VecType vtype, VecAccess vaccess>
using TStandardVec = TVecId<vtype, vaccess>;

/// Identify one vector stored in State
/// A ConstVecId only provides a read-only access to the underlying vector.
typedef TVecId<V_ALL, V_READ> ConstVecId;

/// Identify one vector stored in State
/// A VecId provides a read-write access to the underlying vector.
typedef TVecId<V_ALL, V_WRITE> VecId;

/// Typedefs for each type of state vectors
typedef TVecId<V_COORD   , V_READ > ConstVecCoordId;
typedef TVecId<V_COORD   , V_WRITE>      VecCoordId;
typedef TVecId<V_DERIV   , V_READ > ConstVecDerivId;
typedef TVecId<V_DERIV   , V_WRITE>      VecDerivId;
typedef TVecId<V_MATDERIV, V_READ > ConstMatrixDerivId;
typedef TVecId<V_MATDERIV, V_WRITE>      MatrixDerivId;

static_assert(sizeof(VecId) == sizeof(BaseVecId));
static_assert(sizeof(VecCoordId) == sizeof(BaseVecId));

} // namespace sofa::core

// The ids of the standard vectors are always available with the VecId types
#include <sofa/core/VecIdConstants.h>
