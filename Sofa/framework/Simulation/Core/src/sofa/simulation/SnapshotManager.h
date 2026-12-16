/******************************************************************************
*                 SOFA, Simulation Open-Framework Architecture                *
*                    (c) 2006 INRIA, USTL, UJF, CNRS, MGH                     *
*                                                                             *
* This program is free software; you can redistribute it and/or modify it    *
* under the terms of the GNU Lesser General Public License as published by    *
* the Free Software Foundation; either version 2.1 of the License, or (at    *
* your option) any later version.                                            *
*                                                                             *
* This program is distributed in the hope that it will be useful, but WITHOUT*
* ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or       *
* FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License*
* for more details.                                                           *
*                                                                             *
* You should have received a copy of the GNU Lesser General Public License   *
* along with this program. If not, see <http://www.gnu.org/licenses/>.       *
*******************************************************************************
* Authors: The SOFA Team and external contributors (see Authors.txt)          *
*                                                                             *
* Contact information: contact@sofa-framework.org                             *
******************************************************************************/
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include <sofa/simulation/config.h>
#include <sofa/core/objectmodel/Snapshot.h>
#include <sofa/core/sptr.h>
#include <sofa/simulation/Node.h>
#include <sofa/core/objectmodel/BaseComponent.h>


namespace sofa::simulation
{

/**
 * \brief SnapshotManager is responsible for storing and managing snapshots, whether they are kept in memory or stored on disk.
 * The SnapshotManager is a component that you need to add to your scene to use snapshots.
 *
 * Snapshots are stored in two separate containers:
 * - m_snapshotsFromMemory for in-memory snapshots.
 * - m_snapshotsFromFiles for snapshots stored on disk.
 *
 * New snapshots can be added using addSnapshotFromMemory() and
 * addSnapshotFromFile().
 *
 * Although in-memory and on-disk snapshots are handled separately,
 * both follow the same overall design:
 *
 * - doMemorySave() and doMemoryLoad() save and restore snapshots in memory.
 * - doSaveTo() and doLoadTo() save and load snapshots from disk. The output file format can be specified when calling doSaveTo().
 *
 * The doSaveTo() function also provides an isSet parameter, while doLoadToSet() is used to load a set of snapshots.
 * These functions allow sets of snapshots to be saved to and restored from a single file.
 *
 */
class SOFA_SIMULATION_CORE_API SnapshotManager : public sofa::core::objectmodel::BaseComponent
{
public:

    SOFA_CLASS(SnapshotManager, sofa::core::objectmodel::BaseComponent);
    sofa::core::objectmodel::Data<Index> d_numberOfSnapshots; ///< Number of snapshot inside the manager

protected:
    SnapshotManager();
    ~SnapshotManager();

public:
    /// Container of snapshot from Files
    std::vector<std::string> m_snapshotsFromFiles;

    /// Container of snapshot from Memory
    std::map<std::string, std::shared_ptr<sofa::core::objectmodel::Snapshot>> m_snapshotsFromMemory;

    /// Store every snapshot from files in m_recentSnapshotsFromFiles and sort them by filename
    void addSnapshotFromFile(const std::string& path);

    /// Store every snapshot in memory in m_recentSnapshotsFromMemory and sort them by simulation time
    void addSnapshotFromMemory(const std::shared_ptr<sofa::core::objectmodel::Snapshot>& snapshot,
                           double snapshotTime);

    /// Save and store a Snapshot in memory
    void memorySave();

    /// Load a snapshot from memory
    void memoryLoad();

    /// Save and store a Snapshot to a file (or Save and store a group of Snapshot to a file when isSet is true)
    void saveTo(const std::string& savePath, bool isSet);

    /// Load a snapshot from a file
    void loadTo(const std::string& outPath);

    /// Load a group of snapshots from a file
    void loadToSet(const std::string& filename);

    /// Save a SnapshotObject full of data and link into the snapshot
    std::shared_ptr<core::objectmodel::Snapshot::SnapshotObject> saveSnapshot(std::shared_ptr<core::objectmodel::Snapshot::SnapshotObject> object) const override;

    /// Load data and links from the snapshot to the scene
    void loadSnapshot(const std::shared_ptr<core::objectmodel::Snapshot::SnapshotObject>& snapshotObject) const override;

protected:

    /// Count the number of Snapshots inside the scene
    /// Refresh the data d_numberOfSnapshots in parallel with m_snapshotsFromFiles and m_snapshotsFromMemory
    void refreshNumberOfSnapshots();

};

} // namespace sofa::simulation
