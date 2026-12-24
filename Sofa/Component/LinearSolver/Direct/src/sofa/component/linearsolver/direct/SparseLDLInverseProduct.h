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
#include <sofa/component/linearsolver/direct/config.h>

#include <sofa/component/linearsolver/direct/SparseLDLBlockOperations.h>
#include <sofa/helper/ScopedAdvancedTimer.h>
#include <sofa/linearalgebra/BaseMatrix.h>
#include <sofa/linearalgebra/FullMatrix.h>
#include <sofa/linearalgebra/SparseMatrixIteration.h>
#include <sofa/simulation/task/ParallelForEach.h>
#include <sofa/type/vector.h>

#include <Eigen/Core>

#include <algorithm>
#include <atomic>
#include <mutex>

namespace sofa::component::linearsolver::direct
{

/**
 * Computes W += fact * J * A^-1 * J^T, from the factorization P * A * P^T = L * D * L^T, where J is
 * sparse:
 *
 *   J * A^-1 * J^T = X^T * D^-1 * X   with   L * X = P * J^T
 *
 * X is sparse. The non-zero entries of a column of X are located on the paths of the elimination
 * tree going from the non-zero entries of the right-hand side to the root. Only the blocks on those
 * paths ("reached" nodes) are stored and computed.
 *
 * The constraints (rows of J) are gathered in panels of PanelWidth constraints, which are solved
 * together: L is traversed only once per panel, and the operations are vectorized over the
 * constraints of the panel. The reached nodes of a panel are the union of the nodes reached by its
 * constraints. In order to have constraints reaching the same nodes in the same panel, the
 * constraints are sorted according to the first node they reach.
 *
 * W is then computed by pairs of panels, on the nodes reached by both panels.
 */
template<class TBlock>
class SparseLDLInverseProduct
{
public:
    using Block = TBlock;
    using BlockOperations = SparseLDLBlockOperations<Block>;
    using Real = typename BlockOperations::Real;

    /// Size of the blocks of the factorized matrix
    static constexpr int N = static_cast<int>(BlockOperations::N);

    /// Number of constraints processed together
    static constexpr int PanelWidth = 8;

    /**
     * @param data Factorization of the system matrix (see SparseLDLImplInvertData)
     * @param J Jacobian matrix, compatible with the functions in SparseMatrixIteration.h
     * @param result The matrix in which the product is added
     */
    template<class InvertData, class JMatrix>
    void addJMInvJt(const InvertData& data, const JMatrix& J, const SReal fact,
        linearalgebra::BaseMatrix& result,
        const simulation::ForEachExecutionPolicy execution,
        simulation::TaskScheduler& taskScheduler)
    {
        readJacobian(data, J);
        if (m_constraints.empty())
        {
            return;
        }

        m_panels.resize((m_constraints.size() + PanelWidth - 1) / PanelWidth);

        {
            SCOPED_TIMER("LowerSystem");
            forEachTask(execution, taskScheduler, m_panels.size(), [this, &data](const auto& nextTask)
            {
                type::vector<int> lastVisit(data.n, -1);
                type::vector<int> localIndex(data.n);

                std::size_t p {};
                while (nextTask(p))
                {
                    computeReachedNodes(data, p, lastVisit);
                    solvePanel(data, p, localIndex);
                }
            });
        }

        {
            SCOPED_TIMER("UpperSystem");

            // The entries computed by the tasks are all different: no synchronization is required to
            // write into a dense matrix
            auto* denseResult = dynamic_cast<linearalgebra::FullMatrix<Real>*>(&result);
            std::mutex mutex;

            const auto nbPairs = m_panels.size() * (m_panels.size() + 1) / 2;
            forEachTask(execution, taskScheduler, nbPairs, [&](const auto& nextTask)
            {
                std::size_t pair {};
                // coordinates in the lower triangular matrix of the pairs of panels, and flat index
                // of the first pair of the row
                std::size_t p = 0, firstPairInRow = 0;
                while (nextTask(pair))
                {
                    while (pair > firstPairInRow + p)
                    {
                        firstPairInRow += ++p;
                    }
                    const std::size_t q = pair - firstPairInRow;

                    const PanelProduct product = multiplyPanels(m_panels[p], m_panels[q]);

                    if (denseResult)
                    {
                        addProduct(p, q, product, fact, [denseResult](const auto i, const auto j, const Real v)
                        {
                            (*denseResult)[i][j] += v;
                        });
                    }
                    else
                    {
                        std::lock_guard guard(mutex);
                        addProduct(p, q, product, fact, [&result](const auto i, const auto j, const Real v)
                        {
                            result.add(i, j, v);
                        });
                    }
                }
            });
        }
    }

private:

    /// The values of the constraints of a panel (rows) on a node (columns)
    using NodeValues = Eigen::Matrix<Real, PanelWidth, N>;
    using PanelProduct = Eigen::Matrix<Real, PanelWidth, PanelWidth>;
    using ConstBlockMap = Eigen::Map<const Eigen::Matrix<Real, N, N, N == 1 ? Eigen::ColMajor : Eigen::RowMajor> >;

    struct Entry
    {
        int node; ///< index of the block in the permuted system
        int component; ///< index in the block
        Real value;
    };

    /// A non-empty row of J
    struct Constraint
    {
        sofa::SignedIndex row; ///< index of the row in J
        int firstNode; ///< lowest node index among the entries
        std::size_t entriesBegin, entriesEnd; ///< range in m_entries
    };

    struct Panel
    {
        type::vector<int> nodes; ///< sorted list of the nodes reached by the constraints
        type::vector<Real> X; ///< L^-1 * P * J^T: a NodeValues for each reached node
        type::vector<Real> DinvX; ///< D^-1 * X
    };

    type::vector<Entry> m_entries;
    type::vector<Constraint> m_constraints;
    type::vector<Panel> m_panels;

    static auto nodeValues(type::vector<Real>& values, const std::size_t i)
    {
        return Eigen::Map<NodeValues>(values.data() + i * PanelWidth * N);
    }

    static auto nodeValues(const type::vector<Real>& values, const std::size_t i)
    {
        return Eigen::Map<const NodeValues>(values.data() + i * PanelWidth * N);
    }

    static ConstBlockMap blockMap(const Block& block)
    {
        return ConstBlockMap(&BlockOperations::v(block, 0, 0));
    }

    [[nodiscard]] std::size_t panelBegin(const std::size_t p) const { return p * PanelWidth; }
    [[nodiscard]] std::size_t panelEnd(const std::size_t p) const { return std::min((p + 1) * PanelWidth, m_constraints.size()); }

    /**
     * Calls f(nextTask) sequentially, or in several threads. nextTask(i) assigns to i the index of the
     * next task to process, and returns false if there is no task left. The tasks have very different
     * durations, so they are distributed dynamically. The indices received by a call to f are increasing.
     */
    template<class F>
    static void forEachTask(const simulation::ForEachExecutionPolicy execution,
        simulation::TaskScheduler& taskScheduler, const std::size_t nbTasks, const F& f)
    {
        std::atomic<std::size_t> counter { 0 };
        const auto nextTask = [&counter, nbTasks](std::size_t& i)
        {
            i = counter.fetch_add(1, std::memory_order_relaxed);
            return i < nbTasks;
        };

        const auto nbWorkers = std::min<std::size_t>(nbTasks, std::max(1u, taskScheduler.getThreadCount()));
        simulation::forEachRange(nbWorkers > 1 ? execution : simulation::ForEachExecutionPolicy::SEQUENTIAL,
            taskScheduler, std::size_t{0}, nbWorkers, [&f, &nextTask](const auto& /*range*/)
            {
                f(nextTask);
            });
    }

    /// Reads the non-empty rows of J, applies the permutation on the columns, and sorts the rows
    template<class InvertData, class JMatrix>
    void readJacobian(const InvertData& data, const JMatrix& J)
    {
        m_entries.clear();
        m_constraints.clear();

        linearalgebra::forEachRow(J, [this, &data](const sofa::SignedIndex row, const auto& cols)
        {
            Constraint constraint { row, data.n, m_entries.size(), 0 };
            linearalgebra::forEachEntryInRow(cols, [this, &data, &constraint](const auto col, const Real value)
            {
                sofa::SignedIndex block = col;
                sofa::SignedIndex component = 0;
                BlockOperations::traits::split_col_index(block, component);

                const int node = data.invperm[block];
                constraint.firstNode = std::min(constraint.firstNode, node);
                m_entries.push_back({node, static_cast<int>(component), value});
            });
            constraint.entriesEnd = m_entries.size();

            if (constraint.entriesBegin != constraint.entriesEnd)
            {
                m_constraints.push_back(constraint);
            }
        });

        std::stable_sort(m_constraints.begin(), m_constraints.end(),
            [](const Constraint& a, const Constraint& b) { return a.firstNode < b.firstNode; });
    }

    /// lastVisit contains, for each node, the last panel which reached it
    template<class InvertData>
    void computeReachedNodes(const InvertData& data, const std::size_t p, type::vector<int>& lastVisit)
    {
        auto& nodes = m_panels[p].nodes;
        nodes.clear();

        const int visit = static_cast<int>(p);
        for (std::size_t c = panelBegin(p); c < panelEnd(p); ++c)
        {
            for (std::size_t e = m_constraints[c].entriesBegin; e < m_constraints[c].entriesEnd; ++e)
            {
                // path to the root, until a node which is already visited
                for (int i = m_entries[e].node; i != -1 && lastVisit[i] != visit; i = data.Parent[i])
                {
                    lastVisit[i] = visit;
                    nodes.push_back(i);
                }
            }
        }
        std::sort(nodes.begin(), nodes.end());
    }

    /// Computes X and DinvX. localIndex is a buffer: only the values of the reached nodes are used
    template<class InvertData>
    void solvePanel(const InvertData& data, const std::size_t p, type::vector<int>& localIndex)
    {
        Panel& panel = m_panels[p];
        const std::size_t nbNodes = panel.nodes.size();

        for (std::size_t i = 0; i < nbNodes; ++i)
        {
            localIndex[panel.nodes[i]] = static_cast<int>(i);
        }

        panel.X.assign(nbNodes * PanelWidth * N, Real(0));
        panel.DinvX.resize(nbNodes * PanelWidth * N);

        for (std::size_t c = panelBegin(p); c < panelEnd(p); ++c)
        {
            for (std::size_t e = m_constraints[c].entriesBegin; e < m_constraints[c].entriesEnd; ++e)
            {
                const auto& [node, component, value] = m_entries[e];
                nodeValues(panel.X, localIndex[node])(c - panelBegin(p), component) = value;
            }
        }

        for (std::size_t i = 0; i < nbNodes; ++i)
        {
            const int node = panel.nodes[i];
            const NodeValues x = nodeValues(panel.X, i);

            // All the non-zero blocks of the column of L are ancestors of the node in the elimination
            // tree, so they are reached too
            for (int k = data.L_colptr[node]; k < data.L_colptr[node + 1]; ++k)
            {
                // L_values contains the transposed blocks of L
                nodeValues(panel.X, localIndex[data.L_rowind[k]]).noalias() -=
                    x.lazyProduct(blockMap(data.L_values[k]));
            }

            // the blocks of D^-1 are symmetric
            nodeValues(panel.DinvX, i).noalias() = x.lazyProduct(blockMap(data.invD[node]));
        }
    }

    static PanelProduct multiplyPanels(const Panel& a, const Panel& b)
    {
        PanelProduct product = PanelProduct::Zero();

        const std::size_t sizeA = a.nodes.size();
        const std::size_t sizeB = b.nodes.size();
        std::size_t i = 0, j = 0;
        while (i < sizeA && j < sizeB)
        {
            const int nodeA = a.nodes[i];
            const int nodeB = b.nodes[j];
            if (nodeA == nodeB)
            {
                product.noalias() += nodeValues(a.X, i).lazyProduct(nodeValues(b.DinvX, j).transpose());
                ++i;
                ++j;
            }
            else if (nodeA < nodeB)
            {
                ++i;
            }
            else
            {
                ++j;
            }
        }
        return product;
    }

    /// Calls add(row, col, value) for all the entries of W corresponding to the product of panels
    /// p and q, and their symmetric entries
    template<class Add>
    void addProduct(const std::size_t p, const std::size_t q, const PanelProduct& product, const SReal fact, const Add& add) const
    {
        for (std::size_t i = panelBegin(p); i < panelEnd(p); ++i)
        {
            const auto row = m_constraints[i].row;
            const std::size_t end = p == q ? i + 1 : panelEnd(q);
            for (std::size_t j = panelBegin(q); j < end; ++j)
            {
                const auto col = m_constraints[j].row;
                const Real value = static_cast<Real>(product(i - panelBegin(p), j - panelBegin(q)) * fact);
                add(row, col, value);
                if (i != j)
                {
                    add(col, row, value);
                }
            }
        }
    }
};

} // namespace sofa::component::linearsolver::direct
