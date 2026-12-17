#include "dynosam_common/Trajectories.hpp"

namespace dyno {

// compiled once here for every user of MultiObjectTrajectories
template class MultiObjectTrajectoriesT<PoseWithMotion>;

}  // namespace dyno
