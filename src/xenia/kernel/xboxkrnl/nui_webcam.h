/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

// A webcam standing in for the Kinect, without a Kinect and without any
// program next to Xenia: the camera picture goes through a body pose and
// person segmentation model (Apple Vision on macOS), and WebcamDepthSynth
// draws the depth picture a Kinect for Xbox 360 would see of that person:
// a wall and a floor, and the player's real outline at the right distance,
// rounded like a body, arms pushed towards the camera by how short they look,
// and moved a little ahead in time to make up for the delay of the camera and
// the game's own tracker.

#ifndef XENIA_KERNEL_XBOXKRNL_NUI_WEBCAM_H_
#define XENIA_KERNEL_XBOXKRNL_NUI_WEBCAM_H_

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace xe {
namespace kernel {
namespace xboxkrnl {

// Body points the depth picture is built from (what Vision's body pose gives).
enum WebcamJoint : uint32_t {
  kJointNose,
  kJointLeftEar,
  kJointRightEar,
  kJointNeck,
  kJointLeftShoulder,
  kJointRightShoulder,
  kJointLeftElbow,
  kJointRightElbow,
  kJointLeftWrist,
  kJointRightWrist,
  kJointRoot,
  kJointLeftHip,
  kJointRightHip,
  kJointLeftKnee,
  kJointRightKnee,
  kJointLeftAnkle,
  kJointRightAnkle,
  kJointCount,
};

struct WebcamPose {
  bool found = false;
  // Picture coordinates 0..1, y down, of the camera frame as the Kinect sees
  // it (not mirrored).
  std::array<float, kJointCount> x{}, y{};
  std::array<float, kJointCount> confidence{};
};

// Builds 640x480 Kinect depth pictures (millimetres) from poses.
class WebcamDepthSynth {
 public:
  static constexpr uint32_t kWidth = 640;
  static constexpr uint32_t kHeight = 480;

  WebcamDepthSynth();

  // How far ahead in time the body is drawn (0 = as seen).
  void set_lead_ms(float lead_ms) { lead_ms_ = lead_ms; }
  // The player's height, for the distance from the camera.
  void set_player_height(float metres) { player_height_ = metres; }

  // mask: mask_width * mask_height bytes, 0-255 person probability, picture
  // coordinates as the pose (may be null). time_s: when the frame was taken.
  // depth_out: kWidth * kHeight millimetres.
  void Build(const WebcamPose& pose, const uint8_t* mask, uint32_t mask_width,
             uint32_t mask_height, double time_s, uint16_t* depth_out);

  float distance() const { return distance_; }

 private:
  static constexpr uint32_t kW = kWidth / 2;
  static constexpr uint32_t kH = kHeight / 2;
  static constexpr float kFocal = 525.0f / 2;  // Kinect 1, at half size

  struct Point {
    float x, y, z;  // half-size pixels, metres towards the camera (negative)
    float confidence;
  };

  void UpdatePoints(const WebcamPose& pose, double time_s);
  void UpdateDistance();
  void UpdateArmReach();
  void Background(std::vector<float>& depth) const;

  float lead_ms_ = 70.0f;
  float player_height_ = 1.65f;
  float distance_ = 2.4f;
  float cam_height_ = 0.9f;
  bool have_points_ = false;
  std::array<Point, kJointCount> points_{};     // smoothed, as seen
  std::array<Point, kJointCount> predicted_{};  // lead_ms_ ahead
  std::array<float, kJointCount> vx_{}, vy_{};  // half-size pixels / second
  double last_time_ = 0.0;
  // Real arm part lengths (metres), the longest they have looked.
  float arm_len_[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
  float arm_reach_[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
  uint32_t noise_seed_ = 1;

  // Per-frame scratch at half size.
  std::vector<float> depth_;
  std::vector<float> mask_;
  std::vector<uint8_t> shape_;
  std::vector<int32_t> edge_;
};

// The webcam itself (nui_webcam_mac.mm on macOS; none elsewhere).
class WebcamKinect {
 public:
  static WebcamKinect* Get();
  // Opens the camera (asking for permission the first time) and starts
  // building frames. Returns whether a camera is there.
  bool Start();
  void Stop();
  // The newest frame, if newer than *frame_number.
  bool Read(uint16_t* depth_mm, uint8_t* rgb, uint32_t* frame_number);
  float frames_per_second() const;
  std::string status() const;
};

}  // namespace xboxkrnl
}  // namespace kernel
}  // namespace xe

#endif  // XENIA_KERNEL_XBOXKRNL_NUI_WEBCAM_H_
