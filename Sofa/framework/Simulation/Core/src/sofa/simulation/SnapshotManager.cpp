/******************************************************************************
*                 SOFA, Simulation Open-Framework Architecture                *
*                    (c) 2006 INRIA, USTL, UJF, CNRS, MGH                     *
*                                                                             *
* This program is free software; you can redistribute it and/or modify it    *
* under the terms of the GNU Lesser General Public License as published by   *
* the Free Software Foundation; either version 2.1 of the License, or (at   *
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
#include <sofa/simulation/SnapshotManager.h>

#include <sofa/simulation/LoadSnapshotVisitor.h>
#include <sofa/simulation/SaveSnapshotVisitor.h>
#include <fstream>
#include <sofa/helper/logging/Messaging.h>
#include <algorithm>
#include <sofa/core/objectmodel/JSONSnapshot.h>
#include <sofa/core/ObjectFactory.h>
#include <utility>
#include <sofa/helper/system/FileSystem.h>
using sofa::helper::system::FileSystem;



namespace sofa::simulation
{

void registerSnapshotManager(sofa::core::ObjectFactory* factory)
{
    factory->registerObjects(sofa::core::ObjectRegistrationData("Manages the snapshots in the simulation")
        .add< SnapshotManager >());
}

SnapshotManager::SnapshotManager()
    :d_numberOfSnapshots( initData(&d_numberOfSnapshots, "numberOfSnapshots", "number of Snapshots inside the SnapshotManager"))
{

}

SnapshotManager::~SnapshotManager()
{

}

void SnapshotManager::addSnapshotFromFile(const std::string& path)
{
    m_snapshotsFromFiles.erase(std::remove(m_snapshotsFromFiles.begin(), m_snapshotsFromFiles.end(), path), m_snapshotsFromFiles.end());
    m_snapshotsFromFiles.push_back(path);
    refreshNumberOfSnapshots();
}

void SnapshotManager::addSnapshotFromMemory(const std::shared_ptr<sofa::core::objectmodel::Snapshot>& snapshot,
                                        double snapshotTime)
{
    static int index = 0;
    m_snapshotsFromMemory["Memory_Snapshot " + std::to_string(index++) + " at " + std::to_string(snapshotTime)] = snapshot;
    refreshNumberOfSnapshots();
}

void SnapshotManager::memorySave()
{
    auto snapshot = std::make_shared<sofa::core::objectmodel::Snapshot>();
    auto visitor = SaveSnapshotVisitor(nullptr, *snapshot);
    this->getContext()->executeVisitor(&visitor);
    addSnapshotFromMemory(snapshot, this->getContext()->getTime());

}

void SnapshotManager::memoryLoad()
{
    if (m_snapshotsFromMemory.empty())
    {
        msg_warning("MemoryLoad") << "No Snapshot in memory";
        return;
    }

    const auto& snapshot = m_snapshotsFromMemory.rbegin()->second;
    auto visitor = LoadSnapshotVisitor(nullptr, *snapshot);
    this->getContext()->executeVisitor(&visitor);
}

void SnapshotManager::saveTo(const std::string& savePath, bool isSet)
{
    auto m_snapshot = std::make_shared<sofa::core::objectmodel::Snapshot>();
    auto visitor = SaveSnapshotVisitor(nullptr,*m_snapshot);
    this->getContext()->executeVisitor(&visitor);


    std::string FileExtension = FileSystem::getExtension(savePath);
    if (FileExtension == "json" && !isSet)
        core::objectmodel::jsonsnapshot::exportToJSON(*m_snapshot,savePath);
    else if (FileExtension == "json" && isSet)
        core::objectmodel::jsonsnapshot::exportToJSON(m_snapshotsFromMemory,savePath);
    else
        msg_error("SaveSnapshot") << "Snapshot " << savePath << " not supported";

    addSnapshotFromFile(savePath);
    msg_info("SaveSnapshot") << "Snapshot " << savePath << " saved";
}

void SnapshotManager::loadTo(const std::string& outPath)
{
    auto m_snapshot = std::make_shared<sofa::core::objectmodel::Snapshot>();

    std::string FileExtension = FileSystem::getExtension(outPath);

    if (FileSystem::exists(outPath) && FileExtension == "json")
    {
        core::objectmodel::jsonsnapshot::importFromJSON(*m_snapshot,outPath);
    }
    else
    {
        msg_error("LoadSnapshot") << "Snapshot " << outPath << " not found";
        return;
    }
    auto visitor = LoadSnapshotVisitor(nullptr,*m_snapshot);
    this->getContext()->executeVisitor(&visitor);
    addSnapshotFromFile(outPath);
    msg_info("LoadSnapshot") << "Snapshot " << outPath << " loaded";
}

void SnapshotManager::loadToSet(const std::string& filename)
{
    if (!FileSystem::exists(filename))
        return;

    std::map<std::shared_ptr<sofa::core::objectmodel::Snapshot>,double> snapshots;

    core::objectmodel::jsonsnapshot::doLoadSet(filename,snapshots);

    for (const auto&[snapshot, snapshotTime] : snapshots)
    {
        addSnapshotFromMemory(snapshot, snapshotTime);
    }

    msg_info("LoadSnapshot") << "Snapshot " << filename << " loaded";
}

std::shared_ptr<core::objectmodel::Snapshot::SnapshotObject> SnapshotManager::saveSnapshot(std::shared_ptr<core::objectmodel::Snapshot::SnapshotObject> object) const
{
    SOFA_UNUSED(object);
    return nullptr;
}

void SnapshotManager::loadSnapshot(const std::shared_ptr<core::objectmodel::Snapshot::SnapshotObject>& snapshotObject) const
{
    SOFA_UNUSED(snapshotObject);
}

void SnapshotManager::refreshNumberOfSnapshots()
{
    const auto total = m_snapshotsFromFiles.size() + m_snapshotsFromMemory.size();
    d_numberOfSnapshots.setValue(static_cast<Index>(total));
}

} // namespace sofa::simulation
