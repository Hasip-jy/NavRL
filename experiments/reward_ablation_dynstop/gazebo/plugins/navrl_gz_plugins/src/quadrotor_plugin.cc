// 6-DoF quadrotor for Gazebo classic 11 (ROS 2 Humble).
//
// Interface (same as a typical PX4/hector/sjtu "velocity command" quadrotor):
//   <ns>/cmd_vel  geometry_msgs/Twist
//       linear.x / linear.y : velocity in the yaw-aligned body frame [m/s]
//       linear.z            : vertical velocity [m/s] (0 => hold the current altitude reference)
//       angular.z           : yaw rate [rad/s]
//   no command for `cmd_timeout` seconds => hover.
//
// Physics (applied to the rigid body every physics step, gravity ON):
//   * four rotors in X configuration, each with thrust limit [0, f_max] and a first-order motor lag (tau_m)
//   * cascaded controller: velocity PI -> desired thrust vector (tilt limited) -> geometric SO(3)
//     attitude controller (Lee et al.) -> body torques -> rotor-thrust mixer -> motor lag
//   * linear air drag
// Nothing is teleported: the drone moves only through rotor forces and torques.
#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>

#include <Eigen/Dense>
#include <gazebo/common/Plugin.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo_ros/node.hpp>
#include <geometry_msgs/msg/twist.hpp>

namespace navrl_gz {

class QuadrotorPlugin : public gazebo::ModelPlugin {
 public:
  void Load(gazebo::physics::ModelPtr model, sdf::ElementPtr sdf) override {
    model_ = model;
    world_ = model->GetWorld();
    std::string link_name = sdf->HasElement("link") ? sdf->Get<std::string>("link") : "base_link";
    link_ = model_->GetLink(link_name);
    if (!link_) {
      gzerr << "[navrl_quadrotor] link " << link_name << " not found\n";
      return;
    }
    mass_ = link_->GetInertial()->Mass();
    auto moi = link_->GetInertial()->PrincipalMoments();
    J_ = Eigen::Vector3d(moi.X(), moi.Y(), moi.Z()).asDiagonal();

    arm_ = P(sdf, "arm_length", 0.20);             // centre -> rotor [m]
    f_max_ = P(sdf, "max_rotor_thrust", 8.0);      // per rotor [N]
    tau_m_ = P(sdf, "motor_time_constant", 0.03);  // [s]
    km_ = P(sdf, "moment_ratio", 0.016);           // reaction torque / thrust [m]
    drag_ = P(sdf, "linear_drag", 0.15);           // [N s/m]
    kp_v_ = P(sdf, "kp_vel", 2.5);
    ki_v_ = P(sdf, "ki_vel", 0.8);
    kp_z_ = P(sdf, "kp_alt", 1.5);
    max_acc_xy_ = P(sdf, "max_horizontal_acc", 4.0);
    max_tilt_ = P(sdf, "max_tilt_deg", 35.0) * M_PI / 180.0;
    cmd_timeout_ = P(sdf, "cmd_timeout", 0.5);
    kR_ = Eigen::Vector3d(P(sdf, "kr_roll_pitch", 60.0), P(sdf, "kr_roll_pitch", 60.0), P(sdf, "kr_yaw", 12.0));
    kW_ = Eigen::Vector3d(P(sdf, "kw_roll_pitch", 11.0), P(sdf, "kw_roll_pitch", 11.0), P(sdf, "kw_yaw", 6.0));

    // X configuration: rotor positions and spin directions
    const double d = arm_ / std::sqrt(2.0);
    const double px[4] = {d, -d, -d, d};
    const double py[4] = {-d, -d, d, d};
    const double sp[4] = {1.0, -1.0, 1.0, -1.0};
    for (int i = 0; i < 4; ++i) {
      A_(0, i) = 1.0;
      A_(1, i) = py[i];
      A_(2, i) = -px[i];
      A_(3, i) = sp[i] * km_;
    }
    A_inv_ = A_.inverse();
    f_ = Eigen::Vector4d::Constant(mass_ * 9.81 / 4.0);   // start at hover thrust

    ros_node_ = gazebo_ros::Node::Get(sdf);
    sub_ = ros_node_->create_subscription<geometry_msgs::msg::Twist>(
        "cmd_vel", 10, [this](geometry_msgs::msg::Twist::SharedPtr m) {
          std::lock_guard<std::mutex> lk(mtx_);
          cmd_ = *m;
          cmd_time_ = world_->SimTime().Double();
        });
    update_ = gazebo::event::Events::ConnectWorldUpdateBegin(
        std::bind(&QuadrotorPlugin::OnUpdate, this, std::placeholders::_1));
    RCLCPP_INFO(ros_node_->get_logger(),
                "navrl_quadrotor: m=%.2f kg, arm=%.2f m, f_max=%.1f N/rotor (T/W=%.2f), motor tau=%.3f s",
                mass_, arm_, f_max_, 4.0 * f_max_ / (mass_ * 9.81), tau_m_);
  }

 private:
  static double P(sdf::ElementPtr sdf, const std::string& k, double def) {
    return sdf->HasElement(k) ? sdf->Get<double>(k) : def;
  }
  static Eigen::Vector3d vee(const Eigen::Matrix3d& M) { return Eigen::Vector3d(M(2, 1), M(0, 2), M(1, 0)); }

  void OnUpdate(const gazebo::common::UpdateInfo& info) {
    if (!link_) return;
    const double t = info.simTime.Double();
    if (last_t_ < 0.0) {
      last_t_ = t;
      auto p0 = link_->WorldPose();
      z_ref_ = p0.Pos().Z();
      psi_des_ = p0.Rot().Yaw();
      return;
    }
    const double dt = t - last_t_;
    if (dt <= 1e-6) return;
    last_t_ = t;

    // ---- state ----
    const auto pose = link_->WorldPose();
    const auto q = pose.Rot();
    Eigen::Matrix3d R = Eigen::Quaterniond(q.W(), q.X(), q.Y(), q.Z()).toRotationMatrix();
    const auto vw = link_->WorldLinearVel();
    const Eigen::Vector3d v(vw.X(), vw.Y(), vw.Z());
    const auto ob = link_->RelativeAngularVel();
    const Eigen::Vector3d Om(ob.X(), ob.Y(), ob.Z());
    const double yaw = std::atan2(R(1, 0), R(0, 0));

    // ---- command ----
    geometry_msgs::msg::Twist c;
    bool fresh;
    {
      std::lock_guard<std::mutex> lk(mtx_);
      c = cmd_;
      fresh = (t - cmd_time_) < cmd_timeout_;
    }
    if (!fresh) c = geometry_msgs::msg::Twist();
    const double cy = std::cos(yaw), sy = std::sin(yaw);
    Eigen::Vector3d v_des(cy * c.linear.x - sy * c.linear.y, sy * c.linear.x + cy * c.linear.y, 0.0);
    z_ref_ += c.linear.z * dt;
    v_des.z() = std::clamp(kp_z_ * (z_ref_ - pose.Pos().Z()), -1.0, 1.0);
    psi_des_ += c.angular.z * dt;
    double e_psi = std::remainder(psi_des_ - yaw, 2.0 * M_PI);
    e_psi = std::clamp(e_psi, -1.0, 1.0);          // anti wind-up
    psi_des_ = yaw + e_psi;

    // ---- velocity loop -> desired thrust vector ----
    Eigen::Vector3d e_v = v_des - v;
    v_int_ += e_v * dt;
    v_int_.x() = std::clamp(v_int_.x(), -1.5, 1.5);
    v_int_.y() = std::clamp(v_int_.y(), -1.5, 1.5);
    v_int_.z() = std::clamp(v_int_.z(), -3.0, 3.0);
    Eigen::Vector3d a = kp_v_ * e_v + ki_v_ * v_int_;
    const double axy = std::hypot(a.x(), a.y());
    if (axy > max_acc_xy_) { a.x() *= max_acc_xy_ / axy; a.y() *= max_acc_xy_ / axy; }
    a.z() = std::clamp(a.z(), -4.0, 6.0);
    Eigen::Vector3d F = mass_ * (a + Eigen::Vector3d(0, 0, 9.81)) - 0.0 * v;
    F += drag_ * v;                                  // feed-forward of the linear drag
    if (F.z() < 0.2 * mass_ * 9.81) F.z() = 0.2 * mass_ * 9.81;
    Eigen::Vector3d b3d = F.normalized();
    const double tilt = std::acos(std::clamp(b3d.z(), -1.0, 1.0));
    if (tilt > max_tilt_) {                          // tilt limit
      const double hn = std::hypot(b3d.x(), b3d.y());
      b3d = Eigen::Vector3d(b3d.x() / hn * std::sin(max_tilt_), b3d.y() / hn * std::sin(max_tilt_),
                            std::cos(max_tilt_));
    }
    const double thrust = std::clamp(F.dot(R.col(2)), 0.0, 4.0 * f_max_);

    // ---- geometric attitude control ----
    const Eigen::Vector3d b1c(std::cos(psi_des_), std::sin(psi_des_), 0.0);
    Eigen::Vector3d b2d = b3d.cross(b1c);
    b2d.normalize();
    const Eigen::Vector3d b1d = b2d.cross(b3d);
    Eigen::Matrix3d Rd;
    Rd.col(0) = b1d; Rd.col(1) = b2d; Rd.col(2) = b3d;
    const Eigen::Vector3d eR = 0.5 * vee(Rd.transpose() * R - R.transpose() * Rd);
    Eigen::Vector3d tau = -(J_ * (kR_.cwiseProduct(eR))) - (J_ * (kW_.cwiseProduct(Om))) + Om.cross(J_ * Om);

    // ---- mixer + motor lag ----
    Eigen::Vector4d f_cmd = A_inv_ * Eigen::Vector4d(thrust, tau.x(), tau.y(), tau.z());
    for (int i = 0; i < 4; ++i) f_cmd(i) = std::clamp(f_cmd(i), 0.0, f_max_);
    f_ += (f_cmd - f_) * (1.0 - std::exp(-dt / tau_m_));
    const Eigen::Vector4d w = A_ * f_;               // realised [T, tau_x, tau_y, tau_z]

    link_->AddRelativeForce(ignition::math::Vector3d(0, 0, w(0)));
    link_->AddRelativeTorque(ignition::math::Vector3d(w(1), w(2), w(3)));
    link_->AddForce(ignition::math::Vector3d(-drag_ * v.x(), -drag_ * v.y(), -drag_ * v.z()));
  }

  gazebo::physics::ModelPtr model_;
  gazebo::physics::WorldPtr world_;
  gazebo::physics::LinkPtr link_;
  gazebo::event::ConnectionPtr update_;
  gazebo_ros::Node::SharedPtr ros_node_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr sub_;
  std::mutex mtx_;
  geometry_msgs::msg::Twist cmd_;
  double cmd_time_ = -1e9;

  double mass_ = 1.0, arm_, f_max_, tau_m_, km_, drag_, kp_v_, ki_v_, kp_z_, max_acc_xy_, max_tilt_, cmd_timeout_;
  Eigen::Matrix3d J_;
  Eigen::Vector3d kR_, kW_;
  Eigen::Matrix4d A_, A_inv_;
  Eigen::Vector4d f_;
  Eigen::Vector3d v_int_ = Eigen::Vector3d::Zero();
  double last_t_ = -1.0, z_ref_ = 1.0, psi_des_ = 0.0;
};

GZ_REGISTER_MODEL_PLUGIN(QuadrotorPlugin)

}  // namespace navrl_gz
