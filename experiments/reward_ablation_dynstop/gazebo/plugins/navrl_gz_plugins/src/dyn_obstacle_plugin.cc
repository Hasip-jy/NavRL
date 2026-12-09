// Isaac-style random-walk dynamic obstacle for Gazebo classic 11.
// Reproduces env.py::move_dynamic_obstacle of the NavRL training environment, per obstacle:
//   * origin (ox, oy): fixed; a new goal is sampled uniformly in origin +- local_range (clamped to the map)
//     whenever the obstacle is closer than 0.5 m to its current goal;
//   * every 2 s the speed is re-drawn from U[vel_min, vel_max] and the velocity is re-pointed at the goal;
//   * position is advanced by velocity * dt.
// The model is moved kinematically (SetWorldPose + SetLinearVel), z is fixed.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <random>
#include <string>

#include <gazebo/common/Plugin.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo_ros/node.hpp>
#include <std_msgs/msg/bool.hpp>

namespace navrl_gz {

// All obstacles stand still until the bridge publishes True on /navrl/dyn_enable (= the episode has started),
// so the layout at the start of an episode depends only on the seed, not on how long start-up took.
static std::atomic<bool> g_enabled{false};
static std::atomic<double> g_enable_time{0.0};
static gazebo_ros::Node::SharedPtr g_node;
static rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr g_sub;

class DynObstaclePlugin : public gazebo::ModelPlugin {
 public:
  void Load(gazebo::physics::ModelPtr model, sdf::ElementPtr sdf) override {
    model_ = model;
    if (!g_node) {
      g_node = gazebo_ros::Node::Get(sdf);
      auto world = model->GetWorld();
      g_sub = g_node->create_subscription<std_msgs::msg::Bool>(
          "/navrl/dyn_enable", 10, [world](std_msgs::msg::Bool::SharedPtr m) {
            if (m->data && !g_enabled.load()) {
              g_enable_time.store(world->SimTime().Double());
              g_enabled.store(true);
            }
          });
    }
    auto pose = model->WorldPose();
    ox_ = pose.Pos().X();
    oy_ = pose.Pos().Y();
    oz_ = pose.Pos().Z();
    x_ = ox_;
    y_ = oy_;
    z_ = oz_;
    local_ = P(sdf, "local_range", 5.0);
    local_z_ = P(sdf, "local_range_z", 4.5);
    map_ = P(sdf, "map_range", 20.0);
    map_z_ = P(sdf, "map_range_z", 4.5);
    z_motion_ = P(sdf, "z_motion", 0.0) > 0.5;      // Isaac "3-D" (floating cuboid) obstacles also random-walk in z
    vmin_ = P(sdf, "vel_min", 0.5);
    vmax_ = P(sdf, "vel_max", 1.5);
    resample_ = P(sdf, "resample_period", 2.0);
    rng_.seed(static_cast<unsigned>(P(sdf, "seed", 0.0)));
    update_ = gazebo::event::Events::ConnectWorldUpdateBegin(
        std::bind(&DynObstaclePlugin::OnUpdate, this, std::placeholders::_1));
  }

 private:
  static double P(sdf::ElementPtr sdf, const std::string& k, double def) {
    return sdf->HasElement(k) ? sdf->Get<double>(k) : def;
  }
  double U(double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(rng_); }
  double Dist() const { return std::sqrt((gx_ - x_) * (gx_ - x_) + (gy_ - y_) * (gy_ - y_) + (gz_ - z_) * (gz_ - z_)); }

  void OnUpdate(const gazebo::common::UpdateInfo& info) {
    if (!g_enabled.load()) return;
    const double t = info.simTime.Double();
    if (last_t_ < 0.0) { last_t_ = t; t_vel_ = t - 1e9; return; }
    const double dt = t - last_t_;
    if (dt <= 1e-6) return;
    last_t_ = t;
    if (!have_goal_ || Dist() < 0.5) {
      gx_ = std::clamp(ox_ + U(-local_, local_), -map_, map_);
      gy_ = std::clamp(oy_ + U(-local_, local_), -map_, map_);
      // env.py: z_local = -local_range[1] + 2 * local_range[2] * rand  (sic), then clamp to [0, map_z]
      gz_ = z_motion_ ? std::clamp(oz_ + (-local_ + 2.0 * local_z_ * U(0.0, 1.0)), 0.0, map_z_) : oz_;
      have_goal_ = true;
    }
    if (t - t_vel_ >= resample_) {
      t_vel_ = t;
      const double s = U(vmin_, vmax_);
      const double d = std::max(Dist(), 1e-6);
      vx_ = s * (gx_ - x_) / d;
      vy_ = s * (gy_ - y_) / d;
      vz_ = s * (gz_ - z_) / d;
    }
    x_ += vx_ * dt;
    y_ += vy_ * dt;
    z_ += vz_ * dt;
    model_->SetWorldPose(ignition::math::Pose3d(x_, y_, z_, 0, 0, 0));
    model_->SetLinearVel(ignition::math::Vector3d(vx_, vy_, vz_));
  }

  gazebo::physics::ModelPtr model_;
  gazebo::event::ConnectionPtr update_;
  std::mt19937 rng_;
  double ox_, oy_, oz_, z_, x_, y_, local_, local_z_, map_, map_z_, vmin_, vmax_, resample_;
  double gx_ = 0, gy_ = 0, gz_ = 0, vx_ = 0, vy_ = 0, vz_ = 0, last_t_ = -1.0, t_vel_ = -1e9;
  bool z_motion_ = false;
  bool have_goal_ = false;
};

GZ_REGISTER_MODEL_PLUGIN(DynObstaclePlugin)

}  // namespace navrl_gz
