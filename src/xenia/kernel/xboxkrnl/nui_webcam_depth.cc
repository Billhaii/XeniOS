/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/kernel/xboxkrnl/nui_webcam.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace xe {
namespace kernel {
namespace xboxkrnl {

namespace {

struct Bone {
  WebcamJoint a, b;
  float radius;  // metres
};

// The body as rounded tubes between joints. A bone from a joint to itself is
// a ball (head, hands, feet).
constexpr Bone kBones[] = {
    // Torso.
    {kJointLeftShoulder, kJointLeftHip, 0.12f},
    {kJointRightShoulder, kJointRightHip, 0.12f},
    {kJointNeck, kJointRoot, 0.16f},
    {kJointLeftShoulder, kJointRightShoulder, 0.09f},
    {kJointLeftHip, kJointRightHip, 0.12f},
    // Neck and head.
    {kJointNeck, kJointNose, 0.07f},
    {kJointLeftEar, kJointRightEar, 0.10f},
    {kJointNose, kJointNose, 0.11f},
    // Arms and hands.
    {kJointLeftShoulder, kJointLeftElbow, 0.06f},
    {kJointLeftElbow, kJointLeftWrist, 0.05f},
    {kJointLeftWrist, kJointLeftWrist, 0.07f},
    {kJointRightShoulder, kJointRightElbow, 0.06f},
    {kJointRightElbow, kJointRightWrist, 0.05f},
    {kJointRightWrist, kJointRightWrist, 0.07f},
    // Legs and feet.
    {kJointLeftHip, kJointLeftKnee, 0.085f},
    {kJointLeftKnee, kJointLeftAnkle, 0.065f},
    {kJointLeftAnkle, kJointLeftAnkle, 0.07f},
    {kJointRightHip, kJointRightKnee, 0.085f},
    {kJointRightKnee, kJointRightAnkle, 0.065f},
    {kJointRightAnkle, kJointRightAnkle, 0.07f},
};
constexpr size_t kBoneCount = sizeof(kBones) / sizeof(kBones[0]);

constexpr float kVisible = 0.2f;

float Length(float x, float y) { return std::sqrt(x * x + y * y); }

}  // namespace

WebcamDepthSynth::WebcamDepthSynth()
    : depth_(kW * kH), mask_(kW * kH), shape_(kW * kH), edge_(kW * kH) {}

void WebcamDepthSynth::UpdatePoints(const WebcamPose& pose, double time_s) {
  std::array<Point, kJointCount> seen;
  for (uint32_t i = 0; i < kJointCount; ++i) {
    seen[i] = {pose.x[i] * kW, pose.y[i] * kH, 0.0f, pose.confidence[i]};
  }
  // Neck and root from the shoulders and hips if the pose lacks them.
  auto middle = [&](WebcamJoint m, WebcamJoint a, WebcamJoint b) {
    if (seen[m].confidence < kVisible && seen[a].confidence >= kVisible &&
        seen[b].confidence >= kVisible) {
      seen[m] = {(seen[a].x + seen[b].x) / 2, (seen[a].y + seen[b].y) / 2,
                 0.0f, std::min(seen[a].confidence, seen[b].confidence)};
    }
  };
  middle(kJointNeck, kJointLeftShoulder, kJointRightShoulder);
  middle(kJointRoot, kJointLeftHip, kJointRightHip);

  const double dt = time_s - last_time_;
  if (!have_points_) {
    points_ = seen;
    vx_.fill(0.0f);
    vy_.fill(0.0f);
  } else {
    for (uint32_t i = 0; i < kJointCount; ++i) {
      Point& p = points_[i];
      const Point& s = seen[i];
      // Light smoothing against jitter; fast moves go through at once.
      float jump = std::max(std::abs(s.x - p.x), std::abs(s.y - p.y));
      float alpha = std::clamp(jump / 8.0f, 0.7f, 1.0f);
      float old_x = p.x, old_y = p.y;
      p.x += alpha * (s.x - p.x);
      p.y += alpha * (s.y - p.y);
      p.confidence = s.confidence;
      if (dt > 0.005 && dt < 0.25 && s.confidence >= kVisible) {
        float vx = float((p.x - old_x) / dt), vy = float((p.y - old_y) / dt);
        vx_[i] = 0.6f * vx + 0.4f * vx_[i];
        vy_[i] = 0.6f * vy + 0.4f * vy_[i];
      } else {
        vx_[i] = vy_[i] = 0.0f;
      }
    }
  }
  have_points_ = true;
  last_time_ = time_s;
  // Where each point will be lead_ms_ from now, not further than a fast move
  // covers, so a glitch can't fling a limb.
  const float lead = std::max(lead_ms_, 0.0f) / 1000.0f;
  for (uint32_t i = 0; i < kJointCount; ++i) {
    predicted_[i] = points_[i];
    predicted_[i].x += std::clamp(vx_[i] * lead, -30.0f, 30.0f);
    predicted_[i].y += std::clamp(vy_[i] * lead, -30.0f, 30.0f);
  }
}

void WebcamDepthSynth::UpdateDistance() {
  // Pixels per metre from the torso (neck to hip centre is about a third of
  // the player's height), then distance = focal length / pixels per metre.
  const Point& neck = points_[kJointNeck];
  const Point& root = points_[kJointRoot];
  const Point& ls = points_[kJointLeftShoulder];
  const Point& rs = points_[kJointRightShoulder];
  float ppm = 0.0f;
  if (neck.confidence >= kVisible && root.confidence >= kVisible) {
    ppm = Length(neck.x - root.x, neck.y - root.y) / (0.32f * player_height_);
  } else if (ls.confidence >= kVisible && rs.confidence >= kVisible) {
    ppm = Length(ls.x - rs.x, ls.y - rs.y) / (0.22f * player_height_);
  }
  if (ppm > 1.0f) {
    float d = std::clamp(kFocal / ppm, 1.0f, 3.8f);
    distance_ += 0.15f * (d - distance_);
  }
  // The feet stand on the floor: the camera's height above it.
  float feet = -1.0f;
  for (WebcamJoint j : {kJointLeftAnkle, kJointRightAnkle}) {
    if (points_[j].confidence >= kVisible && points_[j].y < kH) {
      feet = std::max(feet, points_[j].y);
    }
  }
  if (feet > kH / 2.0f + 4.0f) {
    float h = std::clamp(distance_ * (feet - kH / 2.0f) / kFocal + 0.08f,
                         0.3f, 1.8f);
    cam_height_ += 0.1f * (h - cam_height_);
  }
}

void WebcamDepthSynth::UpdateArmReach() {
  // An arm keeps its real length, so the shorter it looks in the picture, the
  // more it points at the camera: reach = sqrt(real^2 - seen^2). Without this
  // a hand pushed at the camera stayed in the body's plane and the game's
  // tracker could not tell it from the chest (the Kinect push to press a
  // button did nothing).
  const float ppm = kFocal / distance_;
  float shoulders = 0.36f;
  const Point& ls = predicted_[kJointLeftShoulder];
  const Point& rs = predicted_[kJointRightShoulder];
  if (ls.confidence >= kVisible && rs.confidence >= kVisible) {
    shoulders = Length(ls.x - rs.x, ls.y - rs.y) / ppm;
  }
  const WebcamJoint arms[2][3] = {
      {kJointLeftShoulder, kJointLeftElbow, kJointLeftWrist},
      {kJointRightShoulder, kJointRightElbow, kJointRightWrist}};
  for (int side = 0; side < 2; ++side) {
    Point& sh = predicted_[arms[side][0]];
    Point& el = predicted_[arms[side][1]];
    Point& wr = predicted_[arms[side][2]];
    if (std::min({sh.confidence, el.confidence, wr.confidence}) < kVisible) {
      arm_reach_[side][0] = arm_reach_[side][1] = 0.0f;
      continue;
    }
    float seen_upper = Length(el.x - sh.x, el.y - sh.y) / ppm;
    float seen_fore = Length(wr.x - el.x, wr.y - el.y) / ppm;
    float* real = arm_len_[side];
    if (real[0] <= 0.0f) {
      real[0] = std::max(0.85f * shoulders, 0.22f);
      real[1] = std::max(0.8f * shoulders, 0.2f);
    }
    // The longest each part has looked (side-on), slowly forgetting.
    real[0] = std::clamp(std::max(seen_upper, real[0] * 0.998f), 0.18f, 0.42f);
    real[1] = std::clamp(std::max(seen_fore, real[1] * 0.998f), 0.16f, 0.40f);
    float reach_el =
        -std::sqrt(std::max(real[0] * real[0] - seen_upper * seen_upper, 0.0f));
    float reach_wr =
        reach_el -
        std::sqrt(std::max(real[1] * real[1] - seen_fore * seen_fore, 0.0f));
    // A side-on arm's noise gives a few centimetres: none.
    if (std::abs(reach_el) < 0.06f) reach_el = 0.0f;
    if (std::abs(reach_wr) < 0.08f) reach_wr = 0.0f;
    arm_reach_[side][0] += 0.6f * (reach_el - arm_reach_[side][0]);
    arm_reach_[side][1] += 0.6f * (reach_wr - arm_reach_[side][1]);
    el.z = sh.z + arm_reach_[side][0];
    wr.z = sh.z + arm_reach_[side][1];
  }
}

void WebcamDepthSynth::Background(std::vector<float>& depth) const {
  // A wall behind the player and the floor below the camera.
  const float wall = std::clamp(distance_ * 1000.0f + 1500.0f, 3000.0f, 4000.0f);
  for (uint32_t y = 0; y < kH; ++y) {
    float dy = y + 0.5f - kH / 2.0f;
    float row = wall;
    if (dy > 0.5f) {
      row = std::min(wall, cam_height_ * 1000.0f * kFocal / dy);
    }
    std::fill(depth.begin() + y * kW, depth.begin() + (y + 1) * kW, row);
  }
}

void WebcamDepthSynth::Build(const WebcamPose& pose, const uint8_t* mask,
                             uint32_t mask_width, uint32_t mask_height,
                             double time_s, uint16_t* depth_out) {
  if (pose.found) {
    UpdatePoints(pose, time_s);
    UpdateDistance();
    UpdateArmReach();
  } else {
    have_points_ = false;
  }
  Background(depth_);

  if (pose.found) {
    const float ppm = kFocal / distance_;
    const float base = distance_ * 1000.0f;
    // The bones that are seen, with their ends where prediction put them.
    struct Seg {
      float ax, ay, az, bx, by, bz, r_px, r_mm;
      float shift_ax, shift_ay, shift_bx, shift_by;
    } segs[kBoneCount];
    size_t seg_count = 0;
    float min_x = 1e9f, min_y = 1e9f, max_x = -1e9f, max_y = -1e9f, r_max = 0;
    for (const Bone& bone : kBones) {
      const Point& a = predicted_[bone.a];
      const Point& b = predicted_[bone.b];
      if (a.confidence < kVisible || b.confidence < kVisible) {
        continue;
      }
      Seg& s = segs[seg_count++];
      s = {a.x, a.y, a.z, b.x, b.y, b.z, bone.radius * ppm,
           bone.radius * 1000.0f,
           a.x - points_[bone.a].x, a.y - points_[bone.a].y,
           b.x - points_[bone.b].x, b.y - points_[bone.b].y};
      min_x = std::min({min_x, a.x, b.x});
      max_x = std::max({max_x, a.x, b.x});
      min_y = std::min({min_y, a.y, b.y});
      max_y = std::max({max_y, a.y, b.y});
      r_max = std::max(r_max, s.r_px);
    }
    if (seg_count) {
      const float margin = 2.5f * r_max + 2.0f;
      const int x0 = std::max(0, int(min_x - margin));
      const int x1 = std::min(int(kW), int(max_x + margin) + 1);
      const int y0 = std::max(0, int(min_y - margin));
      const int y1 = std::min(int(kH), int(max_y + margin) + 1);
      std::fill(shape_.begin(), shape_.end(), 0);
      std::vector<float> body(kW * kH, 0.0f);
      for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
          const float px = x + 0.5f, py = y + 0.5f;
          // Nearest bone, and the nearest-to-camera tube the pixel is in.
          float best_cost = 1e9f, best_center = 0, best_r = 0;
          float best_sx = 0, best_sy = 0;
          float tube = 1e9f;
          for (size_t i = 0; i < seg_count; ++i) {
            const Seg& s = segs[i];
            float vx = s.bx - s.ax, vy = s.by - s.ay;
            float vv = vx * vx + vy * vy;
            float t = vv > 1e-6f
                          ? std::clamp(((px - s.ax) * vx + (py - s.ay) * vy) / vv,
                                       0.0f, 1.0f)
                          : 0.0f;
            float dist = Length(px - (s.ax + t * vx), py - (s.ay + t * vy));
            float cost = dist / std::max(s.r_px, 0.5f);
            float center = base + std::clamp((s.az + t * (s.bz - s.az)) * 1000.0f,
                                             -800.0f, 500.0f);
            if (cost < 1.0f) {
              // Rounded: the tube's edge is further away than its middle.
              float d_mm = dist / ppm * 1000.0f;
              float round =
                  s.r_mm - std::sqrt(std::max(s.r_mm * s.r_mm - d_mm * d_mm, 0.0f));
              tube = std::min(tube, center + round);
            }
            if (cost < best_cost) {
              best_cost = cost;
              best_center = center;
              best_r = s.r_mm;
              best_sx = s.shift_ax + t * (s.shift_bx - s.shift_ax);
              best_sy = s.shift_ay + t * (s.shift_by - s.shift_ay);
            }
          }
          bool in_shape;
          if (mask) {
            // The silhouette is from the camera frame and the bones are
            // predicted ahead: take it from where this part of the body was.
            float sx = (px - best_sx) / kW * mask_width - 0.5f;
            float sy = (py - best_sy) / kH * mask_height - 0.5f;
            int ix = int(std::floor(sx)), iy = int(std::floor(sy));
            float fx = sx - ix, fy = sy - iy;
            auto at = [&](int mx, int my) -> float {
              if (mx < 0 || my < 0 || mx >= int(mask_width) ||
                  my >= int(mask_height)) {
                return 0.0f;
              }
              return mask[my * mask_width + mx] * (1.0f / 255.0f);
            };
            float m = (at(ix, iy) * (1 - fx) + at(ix + 1, iy) * fx) * (1 - fy) +
                      (at(ix, iy + 1) * (1 - fx) + at(ix + 1, iy + 1) * fx) * fy;
            // The real outline near the body (hair, clothes, real limb
            // widths), plus thin cores where the mask lags behind a fast limb.
            in_shape = (m > 0.5f && best_cost < 2.5f) || best_cost < 0.5f;
          } else {
            in_shape = best_cost < 1.0f;
          }
          if (in_shape) {
            size_t i = size_t(y) * kW + x;
            shape_[i] = 1;
            body[i] = tube < 1e8f ? tube : best_center + best_r;
          }
        }
      }
      // The outline curves away from the camera: up to 6 cm deeper at the
      // edge (chamfer distance to the outside, 3 per pixel).
      for (uint32_t i = 0; i < kW * kH; ++i) {
        edge_[i] = shape_[i] ? 1 << 20 : 0;
      }
      for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
          int32_t& e = edge_[y * kW + x];
          if (!e) continue;
          int32_t v = e;
          v = std::min(v, (x ? edge_[y * kW + x - 1] : 0) + 3);
          v = std::min(v, (y ? edge_[(y - 1) * kW + x] : 0) + 3);
          v = std::min(v, (x && y ? edge_[(y - 1) * kW + x - 1] : 0) + 4);
          v = std::min(v, (y && x + 1 < kW ? edge_[(y - 1) * kW + x + 1] : 0) + 4);
          e = v;
        }
      }
      for (int y = int(kH) - 1; y >= 0; --y) {
        for (int x = int(kW) - 1; x >= 0; --x) {
          int32_t& e = edge_[y * kW + x];
          if (!e) continue;
          int32_t v = e;
          v = std::min(v, (x + 1 < int(kW) ? edge_[y * kW + x + 1] : 0) + 3);
          v = std::min(v, (y + 1 < int(kH) ? edge_[(y + 1) * kW + x] : 0) + 3);
          v = std::min(v, (x + 1 < int(kW) && y + 1 < int(kH)
                               ? edge_[(y + 1) * kW + x + 1]
                               : 0) +
                              4);
          v = std::min(v, (x && y + 1 < int(kH) ? edge_[(y + 1) * kW + x - 1] : 0) +
                              4);
          e = v;
        }
      }
      for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
          size_t i = size_t(y) * kW + x;
          if (!shape_[i]) continue;
          float inside_m = (edge_[i] / 3.0f) / ppm;
          float edge = std::clamp(1.0f - inside_m / 0.08f, 0.0f, 1.0f);
          depth_[i] = std::min(depth_[i], body[i] + 60.0f * edge * edge);
        }
      }
    }
  }

  // A little sensor noise, the Kinect's range, and back to full size.
  for (uint32_t y = 0; y < kHeight; ++y) {
    const float* row = &depth_[(y / 2) * kW];
    uint16_t* out = depth_out + y * kWidth;
    for (uint32_t x = 0; x < kWidth; ++x) {
      noise_seed_ = noise_seed_ * 1664525u + 1013904223u;
      float noise = (int((noise_seed_ >> 24) & 7) - 3.5f);
      out[x] = uint16_t(std::clamp(row[x / 2] + noise, 400.0f, 4095.0f));
    }
  }
}

}  // namespace xboxkrnl
}  // namespace kernel
}  // namespace xe

#include "xenia/base/platform.h"

#if !XE_PLATFORM_MAC
// Only macOS has a built-in webcam source (nui_webcam_mac.mm, Apple Vision).
namespace xe {
namespace kernel {
namespace xboxkrnl {
WebcamKinect* WebcamKinect::Get() {
  static WebcamKinect webcam;
  return &webcam;
}
bool WebcamKinect::Start() { return false; }
void WebcamKinect::Stop() {}
bool WebcamKinect::Read(uint16_t*, uint8_t*, uint32_t*) { return false; }
float WebcamKinect::frames_per_second() const { return 0.0f; }
std::string WebcamKinect::status() const {
  return "No built-in webcam source on this platform.";
}
}  // namespace xboxkrnl
}  // namespace kernel
}  // namespace xe
#endif  // !XE_PLATFORM_MAC
