#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

namespace
{
constexpr double kPi = 3.14159265358979323846;

struct TableScene
{
  int seed{ 127 };
  double scene_x_min{ -15.0 };
  double scene_x_max{ -2.0 };
  double scene_y_min{ -3.0 };
  double scene_y_max{ 5.0 };

  int table_count{ 4 };
  double table_length_min{ 1.0 };
  double table_length_max{ 2.0 };
  double table_width_min{ 1.0 };
  double table_width_max{ 2.0 };
  double table_height_min{ 1.0 };
  double table_height_max{ 2.0 };
  double table_thickness{ 0.06 };

  int prism_count{ 12 };
  double prism_width_min{ 0.2 };
  double prism_width_max{ 0.8 };
  double prism_height_min{ 2.0 };
  double prism_height_max{ 2.0 };

  double point_step{ 0.04 };
  double ground_z{ 0.0 };
};

struct Footprint
{
  double x;
  double y;
  double radius;
};

void addLocalPoint(pcl::PointCloud<pcl::PointXYZ> &cloud, double cx, double cy, double yaw,
                   double lx, double ly, double lz)
{
  const double c = std::cos(yaw);
  const double s = std::sin(yaw);
  cloud.emplace_back(static_cast<float>(cx + c * lx - s * ly),
                     static_cast<float>(cy + s * lx + c * ly),
                     static_cast<float>(lz));
}

void addLocalPlaneXY(pcl::PointCloud<pcl::PointXYZ> &cloud, double cx, double cy, double yaw,
                     double length, double width, double z, double step)
{
  const int nx = std::max(2, static_cast<int>(std::ceil(length / step)) + 1);
  const int ny = std::max(2, static_cast<int>(std::ceil(width / step)) + 1);
  for (int ix = 0; ix < nx; ++ix)
  {
    const double lx = -0.5 * length + length * static_cast<double>(ix) / (nx - 1);
    for (int iy = 0; iy < ny; ++iy)
    {
      const double ly = -0.5 * width + width * static_cast<double>(iy) / (ny - 1);
      addLocalPoint(cloud, cx, cy, yaw, lx, ly, z);
    }
  }
}

void addLocalPlaneXZ(pcl::PointCloud<pcl::PointXYZ> &cloud, double cx, double cy, double yaw,
                     double length, double z0, double z1, double ly, double step)
{
  const int nx = std::max(2, static_cast<int>(std::ceil(length / step)) + 1);
  const int nz = std::max(2, static_cast<int>(std::ceil((z1 - z0) / step)) + 1);
  for (int ix = 0; ix < nx; ++ix)
  {
    const double lx = -0.5 * length + length * static_cast<double>(ix) / (nx - 1);
    for (int iz = 0; iz < nz; ++iz)
    {
      const double lz = z0 + (z1 - z0) * static_cast<double>(iz) / (nz - 1);
      addLocalPoint(cloud, cx, cy, yaw, lx, ly, lz);
    }
  }
}

void addLocalPlaneYZ(pcl::PointCloud<pcl::PointXYZ> &cloud, double cx, double cy, double yaw,
                     double width, double z0, double z1, double lx, double step)
{
  const int ny = std::max(2, static_cast<int>(std::ceil(width / step)) + 1);
  const int nz = std::max(2, static_cast<int>(std::ceil((z1 - z0) / step)) + 1);
  for (int iy = 0; iy < ny; ++iy)
  {
    const double ly = -0.5 * width + width * static_cast<double>(iy) / (ny - 1);
    for (int iz = 0; iz < nz; ++iz)
    {
      const double lz = z0 + (z1 - z0) * static_cast<double>(iz) / (nz - 1);
      addLocalPoint(cloud, cx, cy, yaw, lx, ly, lz);
    }
  }
}

void addRotatedBoxShell(pcl::PointCloud<pcl::PointXYZ> &cloud, double cx, double cy, double yaw,
                        double length, double width, double z0, double z1, double step)
{
  if (length <= 0.0 || width <= 0.0 || z1 <= z0)
    return;
  // Top and bottom faces.
  addLocalPlaneXY(cloud, cx, cy, yaw, length, width, z0, step);
  addLocalPlaneXY(cloud, cx, cy, yaw, length, width, z1, step);
  // Four side faces.
  addLocalPlaneXZ(cloud, cx, cy, yaw, length, z0, z1, 0.5 * width, step);
  addLocalPlaneXZ(cloud, cx, cy, yaw, length, z0, z1, -0.5 * width, step);
  addLocalPlaneYZ(cloud, cx, cy, yaw, width, z0, z1, 0.5 * length, step);
  addLocalPlaneYZ(cloud, cx, cy, yaw, width, z0, z1, -0.5 * length, step);
}

bool canPlace(double x, double y, double radius, const std::vector<Footprint> &placed,
              double margin)
{
  for (const auto &other : placed)
  {
    const double min_dist = radius + other.radius + margin;
    if ((x - other.x) * (x - other.x) + (y - other.y) * (y - other.y) < min_dist * min_dist)
      return false;
  }
  return true;
}

double uniformRange(std::mt19937 &rng, double lo, double hi)
{
  if (hi <= lo)
    return lo;
  std::uniform_real_distribution<double> dist(lo, hi);
  return dist(rng);
}

pcl::PointCloud<pcl::PointXYZ> buildTableScene(const TableScene &scene)
{
  pcl::PointCloud<pcl::PointXYZ> cloud;
  const double step = std::max(0.01, scene.point_step);
  const double thickness = std::max(0.01, scene.table_thickness);
  const double x_min = std::min(scene.scene_x_min, scene.scene_x_max);
  const double x_max = std::max(scene.scene_x_min, scene.scene_x_max);
  const double y_min = std::min(scene.scene_y_min, scene.scene_y_max);
  const double y_max = std::max(scene.scene_y_min, scene.scene_y_max);
  std::mt19937 rng(static_cast<unsigned int>(scene.seed));
  std::vector<Footprint> placed;

  int tables_placed = 0;
  for (int i = 0; i < scene.table_count; ++i)
  {
    const double length = uniformRange(rng, scene.table_length_min, scene.table_length_max);
    const double width = uniformRange(rng, scene.table_width_min, scene.table_width_max);
    const double height = uniformRange(rng, scene.table_height_min, scene.table_height_max);
    const double radius = 0.5 * std::hypot(length, width) + 0.20;
    const double yaw = uniformRange(rng, -kPi, kPi);
    bool placed_ok = false;
    for (int attempt = 0; attempt < 500; ++attempt)
    {
      const double cx = uniformRange(rng, x_min + radius, x_max - radius);
      const double cy = uniformRange(rng, y_min + radius, y_max - radius);
      if (!canPlace(cx, cy, radius, placed, 0.20))
        continue;
      const double z_top = std::max(height, scene.ground_z + thickness + 0.02);
      const double z_bottom = z_top - thickness;
      addRotatedBoxShell(cloud, cx, cy, yaw, length, width, z_bottom, z_top, step);
      placed.push_back({ cx, cy, radius });
      ++tables_placed;
      placed_ok = true;
      break;
    }
    if (!placed_ok)
    {
      RCLCPP_WARN(rclcpp::get_logger("table_scene_node"),
                  "Unable to place table %d in the configured scene region; skipped", i);
    }
  }

  // Mix in hollow square prisms like mockamap's randomMapGenerate().
  int prisms_placed = 0;
  for (int i = 0; i < scene.prism_count; ++i)
  {
    const double width = uniformRange(rng, scene.prism_width_min, scene.prism_width_max);
    const double height = uniformRange(rng, scene.prism_height_min, scene.prism_height_max);
    const double radius = 0.5 * std::sqrt(2.0) * width + 0.15;
    bool placed_ok = false;
    for (int attempt = 0; attempt < 500; ++attempt)
    {
      const double cx = uniformRange(rng, x_min + radius, x_max - radius);
      const double cy = uniformRange(rng, y_min + radius, y_max - radius);
      if (!canPlace(cx, cy, radius, placed, 0.15))
        continue;
      const double z_top = std::max(height, scene.ground_z + 0.05);
      addRotatedBoxShell(cloud, cx, cy, 0.0, width, width, scene.ground_z, z_top, step);
      placed.push_back({ cx, cy, radius });
      ++prisms_placed;
      placed_ok = true;
      break;
    }
    if (!placed_ok)
    {
      RCLCPP_WARN(rclcpp::get_logger("table_scene_node"),
                  "Unable to place prism %d in the configured scene region; skipped", i);
    }
  }

  RCLCPP_INFO(rclcpp::get_logger("table_scene_node"),
              "Mixed table-hole scene: %d/%d tables, %d/%d prisms, %zu points",
              tables_placed, scene.table_count, prisms_placed, scene.prism_count, cloud.size());

  cloud.width = static_cast<uint32_t>(cloud.size());
  cloud.height = 1;
  cloud.is_dense = true;
  return cloud;
}
}  // namespace

class TableSceneNode : public rclcpp::Node
{
public:
  TableSceneNode() : Node("table_scene_node")
  {
    scene_.seed = declare_parameter<int>("seed", scene_.seed);
    scene_.scene_x_min = declare_parameter<double>("scene_x_min", scene_.scene_x_min);
    scene_.scene_x_max = declare_parameter<double>("scene_x_max", scene_.scene_x_max);
    scene_.scene_y_min = declare_parameter<double>("scene_y_min", scene_.scene_y_min);
    scene_.scene_y_max = declare_parameter<double>("scene_y_max", scene_.scene_y_max);

    scene_.table_count = declare_parameter<int>("table_count", scene_.table_count);
    scene_.table_length_min = declare_parameter<double>("table_length_min", scene_.table_length_min);
    scene_.table_length_max = declare_parameter<double>("table_length_max", scene_.table_length_max);
    scene_.table_width_min = declare_parameter<double>("table_width_min", scene_.table_width_min);
    scene_.table_width_max = declare_parameter<double>("table_width_max", scene_.table_width_max);
    scene_.table_height_min = declare_parameter<double>("table_height_min", scene_.table_height_min);
    scene_.table_height_max = declare_parameter<double>("table_height_max", scene_.table_height_max);
    scene_.table_thickness = declare_parameter<double>("table_thickness", scene_.table_thickness);

    scene_.prism_count = declare_parameter<int>("prism_count", scene_.prism_count);
    scene_.prism_width_min = declare_parameter<double>("prism_width_min", scene_.prism_width_min);
    scene_.prism_width_max = declare_parameter<double>("prism_width_max", scene_.prism_width_max);
    scene_.prism_height_min = declare_parameter<double>("prism_height_min", scene_.prism_height_min);
    scene_.prism_height_max = declare_parameter<double>("prism_height_max", scene_.prism_height_max);

    scene_.point_step = declare_parameter<double>("point_step", scene_.point_step);
    scene_.ground_z = declare_parameter<double>("ground_z", scene_.ground_z);
    frame_id_ = declare_parameter<std::string>("frame_id", "world");
    const double publish_rate = declare_parameter<double>("publish_rate", 1.0);

    // Normalize ranges so min/max parameters can be supplied in either order.
    if (scene_.scene_x_min > scene_.scene_x_max)
      std::swap(scene_.scene_x_min, scene_.scene_x_max);
    if (scene_.scene_y_min > scene_.scene_y_max)
      std::swap(scene_.scene_y_min, scene_.scene_y_max);
    if (scene_.table_length_min > scene_.table_length_max)
      std::swap(scene_.table_length_min, scene_.table_length_max);
    if (scene_.table_width_min > scene_.table_width_max)
      std::swap(scene_.table_width_min, scene_.table_width_max);
    if (scene_.table_height_min > scene_.table_height_max)
      std::swap(scene_.table_height_min, scene_.table_height_max);
    if (scene_.prism_width_min > scene_.prism_width_max)
      std::swap(scene_.prism_width_min, scene_.prism_width_max);
    if (scene_.prism_height_min > scene_.prism_height_max)
      std::swap(scene_.prism_height_min, scene_.prism_height_max);
    scene_.table_count = std::max(0, scene_.table_count);
    scene_.prism_count = std::max(0, scene_.prism_count);

    auto cloud = buildTableScene(scene_);
    pcl::toROSMsg(cloud, message_);
    message_.header.frame_id = frame_id_;

    RCLCPP_INFO(get_logger(),
                "Scene seed=%d, region x=[%.2f, %.2f], y=[%.2f, %.2f], "
                "table size [%.2f, %.2f] x [%.2f, %.2f], height [%.2f, %.2f], "
                "prism width [%.2f, %.2f], height [%.2f, %.2f]",
                scene_.seed, scene_.scene_x_min, scene_.scene_x_max,
                scene_.scene_y_min, scene_.scene_y_max,
                scene_.table_length_min, scene_.table_length_max,
                scene_.table_width_min, scene_.table_width_max,
                scene_.table_height_min, scene_.table_height_max,
                scene_.prism_width_min, scene_.prism_width_max,
                scene_.prism_height_min, scene_.prism_height_max);

    publisher_ = create_publisher<sensor_msgs::msg::PointCloud2>(
        "global_cloud", rclcpp::QoS(1).reliable().transient_local());
    timer_ = create_wall_timer(
        std::chrono::duration<double>(1.0 / std::max(0.1, publish_rate)),
        std::bind(&TableSceneNode::publishMap, this));
    publishMap();
  }

private:
  void publishMap()
  {
    message_.header.stamp = now();
    publisher_->publish(message_);
  }

  TableScene scene_;
  std::string frame_id_;
  sensor_msgs::msg::PointCloud2 message_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr publisher_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<TableSceneNode>());
  rclcpp::shutdown();
  return 0;
}
