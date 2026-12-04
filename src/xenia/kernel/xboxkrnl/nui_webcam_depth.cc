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
// Smoothing factor of a low-pass filter at cutoff_hz for a step of dt_s.
inline float Alpha(float cutoff_hz, float dt_s) {
  const float tau = 1.0f / (6.2831853f * cutoff_hz);
  return 1.0f / (1.0f + tau / dt_s);
}

float Length(float x, float y) { return std::sqrt(x * x + y * y); }

}  // namespace

WebcamDepthSynth::WebcamDepthSynth()
    : depth_(kW * kH), body_(kW * kH), shape_(kW * kH), edge_(kW * kH) {}

float WebcamDepthSynth::distance() const {
  for (const Person& person : people_) {
    if (person.drawn) {
      return person.distance;
    }
  }
  return 0.0f;
}

bool WebcamDepthSynth::Anchor(const WebcamPose& pose, float& x, float& y) {
  // Where a person is, to tell them from the others from frame to frame.
  for (WebcamJoint j : {kJointNeck, kJointRoot, kJointNose,
                        kJointLeftShoulder, kJointRightShoulder}) {
    if (pose.confidence[j] >= kVisible) {
      x = pose.x[j] * kW;
      y = pose.y[j] * kH;
      return true;
    }
  }
  return false;
}

void WebcamDepthSynth::Match(const WebcamPose* poses, size_t pose_count,
                             int (&person_of_pose)[kMaxPlayers]) {
  // Each pose goes to the person who was nearest last frame, closest pairs
  // first; a pose with nobody near starts a new person.
  for (int& p : person_of_pose) p = -1;
  bool taken[kMaxPlayers] = {};
  float ax[kMaxPlayers], ay[kMaxPlayers];
  bool has_anchor[kMaxPlayers] = {};
  for (size_t i = 0; i < pose_count; ++i) {
    has_anchor[i] = Anchor(poses[i], ax[i], ay[i]);
  }
  for (;;) {
    float best = 60.0f;  // half-size pixels, about half a metre at 2.5 m
    int best_pose = -1, best_person = -1;
    for (size_t i = 0; i < pose_count; ++i) {
      if (person_of_pose[i] >= 0 || !has_anchor[i]) continue;
      for (uint32_t p = 0; p < kMaxPlayers; ++p) {
        const Person& person = people_[p];
        if (taken[p] || !person.active) continue;
        const Point& n = person.points[kJointNeck].confidence >= kVisible
                             ? person.points[kJointNeck]
                             : person.points[kJointRoot];
        float d = Length(n.x - ax[i], n.y - ay[i]);
        if (d < best) {
          best = d;
          best_pose = int(i);
          best_person = int(p);
        }
      }
    }
    if (best_pose < 0) break;
    person_of_pose[best_pose] = best_person;
    taken[best_person] = true;
  }
  for (size_t i = 0; i < pose_count; ++i) {
    if (person_of_pose[i] >= 0) continue;
    // A newcomer takes a free slot, else the one gone the longest.
    int slot = -1;
    for (uint32_t p = 0; p < kMaxPlayers && slot < 0; ++p) {
      if (!taken[p] && !people_[p].active) slot = int(p);
    }
    for (uint32_t p = 0; p < kMaxPlayers && slot < 0; ++p) {
      if (taken[p]) continue;
      if (slot < 0 || people_[p].missed > people_[slot].missed) slot = int(p);
    }
    if (slot < 0) continue;
    people_[slot] = Person();
    person_of_pose[i] = slot;
    taken[slot] = true;
  }
}

void WebcamDepthSynth::UpdatePoints(Person& person, const WebcamPose& pose,
                                    double time_s) {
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

  const double dt = time_s - person.last_time;
  if (!person.active) {
    person.points = seen;
    person.vx.fill(0.0f);
    person.vy.fill(0.0f);
  } else {
    const float dt_s = float(std::clamp(dt, 0.005, 0.25));
    for (uint32_t i = 0; i < kJointCount; ++i) {
      Point& p = person.points[i];
      Point s = seen[i];
      // A joint lost for a moment (a blurred hand) stays where it was rather
      // than vanishing: a hand gone for one frame made the game's tracker
      // lose it, and a hand cursor held still jumped away.
      if (s.confidence < kVisible) {
        if (p.confidence >= kVisible && person.held[i] < 8) {
          ++person.held[i];
          person.vx[i] *= 0.5f;
          person.vy[i] *= 0.5f;
          continue;
        }
        p = s;
        person.vx[i] = person.vy[i] = person.speed[i] = 0.0f;
        continue;
      }
      person.held[i] = 0;
      if (p.confidence < kVisible) {
        p = s;
        person.vx[i] = person.vy[i] = person.speed[i] = 0.0f;
        continue;
      }
      // One-euro filter: strong smoothing while a joint is still (the
      // camera's pose wobbles a few pixels, and the game read that as a
      // shaking hand), almost none while it moves fast (no delay).
      float raw_speed = Length(s.x - p.x, s.y - p.y) / dt_s;
      person.speed[i] += Alpha(1.5f, dt_s) * (raw_speed - person.speed[i]);
      float cutoff = 1.2f + 0.025f * person.speed[i];
      float alpha = Alpha(cutoff, dt_s);
      float old_x = p.x, old_y = p.y;
      p.x += alpha * (s.x - p.x);
      p.y += alpha * (s.y - p.y);
      p.confidence = s.confidence;
      float vx = (p.x - old_x) / dt_s, vy = (p.y - old_y) / dt_s;
      person.vx[i] = 0.6f * vx + 0.4f * person.vx[i];
      person.vy[i] = 0.6f * vy + 0.4f * person.vy[i];
    }
  }
  person.active = true;
  person.last_time = time_s;
  // Where each point will be lead_ms_ from now, not further than a fast move
  // covers, so a glitch can't fling a limb.
  const float lead = std::max(lead_ms_, 0.0f) / 1000.0f;
  for (uint32_t i = 0; i < kJointCount; ++i) {
    person.predicted[i] = person.points[i];
    person.predicted[i].x += std::clamp(person.vx[i] * lead, -30.0f, 30.0f);
    person.predicted[i].y += std::clamp(person.vy[i] * lead, -30.0f, 30.0f);
  }
}

void WebcamDepthSynth::UpdateDistance(Person& person) {
  // Pixels per metre from the torso (neck to hip centre is about a third of
  // the player's height), then distance = focal length / pixels per metre.
  const Point& neck = person.points[kJointNeck];
  const Point& root = person.points[kJointRoot];
  const Point& ls = person.points[kJointLeftShoulder];
  const Point& rs = person.points[kJointRightShoulder];
  float ppm = 0.0f;
  if (neck.confidence >= kVisible && root.confidence >= kVisible) {
    ppm = Length(neck.x - root.x, neck.y - root.y) / (0.32f * player_height_);
  } else if (ls.confidence >= kVisible && rs.confidence >= kVisible) {
    ppm = Length(ls.x - rs.x, ls.y - rs.y) / (0.22f * player_height_);
  }
  if (ppm > 1.0f) {
    float d = std::clamp(kFocal / ppm, 1.0f, 3.8f);
    person.distance += 0.15f * (d - person.distance);
  }
  // The feet stand on the floor: the camera's height above it.
  float feet = -1.0f;
  for (WebcamJoint j : {kJointLeftAnkle, kJointRightAnkle}) {
    if (person.points[j].confidence >= kVisible && person.points[j].y < kH) {
      feet = std::max(feet, person.points[j].y);
    }
  }
  if (feet > kH / 2.0f + 4.0f) {
    float h = std::clamp(person.distance * (feet - kH / 2.0f) / kFocal + 0.08f,
                         0.3f, 1.8f);
    cam_height_ += 0.1f * (h - cam_height_);
  }
}

void WebcamDepthSynth::UpdateArmReach(Person& person) {
  // An arm keeps its real length, so the shorter it looks in the picture, the
  // more it points at the camera: reach = sqrt(real^2 - seen^2). Without this
  // a hand pushed at the camera stayed in the body's plane and the game's
  // tracker could not tell it from the chest (the Kinect push to press a
  // button did nothing).
  const float ppm = kFocal / person.distance;
  float shoulders = 0.36f;
  const Point& ls = person.predicted[kJointLeftShoulder];
  const Point& rs = person.predicted[kJointRightShoulder];
  if (ls.confidence >= kVisible && rs.confidence >= kVisible) {
    shoulders = Length(ls.x - rs.x, ls.y - rs.y) / ppm;
  }
  const WebcamJoint arms[2][3] = {
      {kJointLeftShoulder, kJointLeftElbow, kJointLeftWrist},
      {kJointRightShoulder, kJointRightElbow, kJointRightWrist}};
  for (int side = 0; side < 2; ++side) {
    Point& sh = person.predicted[arms[side][0]];
    Point& el = person.predicted[arms[side][1]];
    Point& wr = person.predicted[arms[side][2]];
    float* reach = person.arm_reach[side];
    if (std::min({sh.confidence, el.confidence, wr.confidence}) < kVisible) {
      reach[0] = reach[1] = 0.0f;
      continue;
    }
    float seen_upper = Length(el.x - sh.x, el.y - sh.y) / ppm;
    float seen_fore = Length(wr.x - el.x, wr.y - el.y) / ppm;
    float* real = person.arm_len[side];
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
    reach[0] += 0.6f * (reach_el - reach[0]);
    reach[1] += 0.6f * (reach_wr - reach[1]);
    el.z = sh.z + reach[0];
    wr.z = sh.z + reach[1];
  }
}

void WebcamDepthSynth::Background(std::vector<float>& depth) const {
  // A wall behind the players, and the floor below the camera if asked for
  // (games took the floor near the feet as part of the player).
  const float wall =
      std::clamp(far_distance_ * 1000.0f + 1500.0f, 3000.0f, 4000.0f);
  for (uint32_t y = 0; y < kH; ++y) {
    float dy = y + 0.5f - kH / 2.0f;
    float row = wall;
    if (floor_ && dy > 0.5f) {
      row = std::min(wall, cam_height_ * 1000.0f * kFocal / dy);
    }
    std::fill(depth.begin() + y * kW, depth.begin() + (y + 1) * kW, row);
  }
}

void WebcamDepthSynth::Build(const WebcamPose* poses, size_t pose_count,
                             const uint8_t* mask, uint32_t mask_width,
                             uint32_t mask_height, double time_s,
                             uint16_t* depth_out) {
  // Follow up to kMaxPlayers people from the last frame to this one.
  const WebcamPose* found[kMaxPlayers];
  size_t found_count = 0;
  for (size_t i = 0; i < pose_count && found_count < kMaxPlayers; ++i) {
    if (poses[i].found) found[found_count++] = &poses[i];
  }
  WebcamPose matched[kMaxPlayers];
  for (size_t i = 0; i < found_count; ++i) matched[i] = *found[i];
  int person_of_pose[kMaxPlayers];
  Match(matched, found_count, person_of_pose);
  for (Person& person : people_) person.drawn = false;
  for (size_t i = 0; i < found_count; ++i) {
    if (person_of_pose[i] < 0) continue;
    Person& person = people_[person_of_pose[i]];
    UpdatePoints(person, matched[i], time_s);
    UpdateDistance(person);
    UpdateArmReach(person);
    person.drawn = true;
    person.missed = 0;
  }
  players_drawn_ = 0;
  float far = 0.0f;
  for (Person& person : people_) {
    if (person.drawn) {
      ++players_drawn_;
      far = std::max(far, person.distance);
    } else if (person.active && ++person.missed > 15) {
      person.active = false;  // gone for half a second: forget them
    }
  }
  if (far > 0.0f) far_distance_ = far;
  Background(depth_);

  // The bones that are seen, of everyone, with their ends where prediction
  // put them, and each person's box (pixels near nobody are skipped).
  struct Seg {
    float ax, ay, az, bx, by, bz, r_px, r_mm, base;
    float shift_ax, shift_ay, shift_bx, shift_by;
    // Pixels further than 2.5 radii from the bone can't be its (box test).
    float x0, y0, x1, y1;
    float vx, vy, inv_vv, inv_r2;
  };
  struct Group {
    size_t first, count;
    int x0, y0, x1, y1;
  };
  Seg segs[kMaxPlayers * (kBoneCount + 2)];
  Group groups[kMaxPlayers];
  size_t seg_count = 0, group_count = 0;
  int x0 = int(kW), y0 = int(kH), x1 = 0, y1 = 0;
  for (const Person& person : people_) {
    if (!person.drawn) continue;
    const float ppm = kFocal / person.distance;
    const float base = person.distance * 1000.0f;
    Group& g = groups[group_count];
    g.first = seg_count;
    float min_x = 1e9f, min_y = 1e9f, max_x = -1e9f, max_y = -1e9f, r_max = 0;
    // a and b where prediction put them, a_now and b_now where they are in
    // the camera frame (the silhouette is taken from there).
    auto add = [&](const Point& a, const Point& b, const Point& a_now,
                   const Point& b_now, float radius) {
      Seg& s = segs[seg_count++];
      const float r_px = std::max(radius * ppm, 0.5f);
      const float reach = 2.5f * r_px + 1.0f;
      const float vx = b.x - a.x, vy = b.y - a.y, vv = vx * vx + vy * vy;
      s = {a.x, a.y, a.z, b.x, b.y, b.z, r_px, radius * 1000.0f, base,
           a.x - a_now.x, a.y - a_now.y, b.x - b_now.x, b.y - b_now.y,
           std::min(a.x, b.x) - reach, std::min(a.y, b.y) - reach,
           std::max(a.x, b.x) + reach, std::max(a.y, b.y) + reach,
           vx, vy, vv > 1e-6f ? 1.0f / vv : 0.0f, 1.0f / (r_px * r_px)};
      min_x = std::min({min_x, a.x, b.x});
      max_x = std::max({max_x, a.x, b.x});
      min_y = std::min({min_y, a.y, b.y});
      max_y = std::max({max_y, a.y, b.y});
      r_max = std::max(r_max, s.r_px);
    };
    for (const Bone& bone : kBones) {
      const Point& a = person.predicted[bone.a];
      const Point& b = person.predicted[bone.b];
      if (a.confidence < kVisible || b.confidence < kVisible) continue;
      add(a, b, person.points[bone.a], person.points[bone.b], bone.radius);
    }
    // The hands past the wrists, on along the forearm: the camera's pose has
    // no hand, and without one the game's tracker often only guessed where
    // the hand was (and the Kinect cursor follows the hand).
    for (auto [el_j, wr_j] : {std::pair{kJointLeftElbow, kJointLeftWrist},
                              std::pair{kJointRightElbow, kJointRightWrist}}) {
      const Point& el = person.predicted[el_j];
      const Point& wr = person.predicted[wr_j];
      if (el.confidence < kVisible || wr.confidence < kVisible) continue;
      Point hand = wr;
      hand.x += 0.4f * (wr.x - el.x);
      hand.y += 0.4f * (wr.y - el.y);
      hand.z += 0.4f * (wr.z - el.z);
      Point hand_now = person.points[wr_j];
      hand_now.x += hand.x - wr.x;
      hand_now.y += hand.y - wr.y;
      add(wr, hand, person.points[wr_j], hand_now, 0.045f);
    }
    g.count = seg_count - g.first;
    if (!g.count) continue;
    const float margin = 2.5f * r_max + 2.0f;
    g.x0 = std::max(0, int(min_x - margin));
    g.x1 = std::min(int(kW), int(max_x + margin) + 1);
    g.y0 = std::max(0, int(min_y - margin));
    g.y1 = std::min(int(kH), int(max_y + margin) + 1);
    x0 = std::min(x0, g.x0);
    y0 = std::min(y0, g.y0);
    x1 = std::max(x1, g.x1);
    y1 = std::max(y1, g.y1);
    ++group_count;
  }

  if (group_count) {
    std::fill(shape_.begin(), shape_.end(), 0);
    for (int y = y0; y < y1; ++y) {
      for (int x = x0; x < x1; ++x) {
        const float px = x + 0.5f, py = y + 0.5f;
        // Nearest bone, and the nearest-to-camera tube the pixel is in
        // (someone in front covers who is behind).
        float best_cost = 1e9f, best_center = 0, best_r = 0;
        float best_sx = 0, best_sy = 0;
        float tube = 1e9f;
        for (size_t g = 0; g < group_count; ++g) {
          const Group& group = groups[g];
          if (x < group.x0 || x >= group.x1 || y < group.y0 || y >= group.y1) {
            continue;
          }
          for (size_t i = group.first; i < group.first + group.count; ++i) {
            const Seg& s = segs[i];
            if (px < s.x0 || px > s.x1 || py < s.y0 || py > s.y1) continue;
            float t = std::clamp(((px - s.ax) * s.vx + (py - s.ay) * s.vy) *
                                     s.inv_vv,
                                 0.0f, 1.0f);
            float dx = px - (s.ax + t * s.vx), dy = py - (s.ay + t * s.vy);
            // Squared distance in radii: no square roots for far pixels.
            float cost2 = (dx * dx + dy * dy) * s.inv_r2;
            const bool in_tube = cost2 < 1.0f;
            const bool nearest = cost2 < best_cost * best_cost;
            if (!in_tube && !nearest) continue;
            float center =
                s.base + std::clamp((s.az + t * (s.bz - s.az)) * 1000.0f,
                                    -800.0f, 500.0f);
            if (in_tube) {
              // Rounded: the tube's edge is further away than its middle.
              float d2_mm = cost2 * s.r_mm * s.r_mm;
              float round =
                  s.r_mm - std::sqrt(std::max(s.r_mm * s.r_mm - d2_mm, 0.0f));
              tube = std::min(tube, center + round);
            }
            if (nearest) {
              best_cost = std::sqrt(cost2);
              best_center = center;
              best_r = s.r_mm;
              best_sx = s.shift_ax + t * (s.shift_bx - s.shift_ax);
              best_sy = s.shift_ay + t * (s.shift_by - s.shift_ay);
            }
          }
        }
        if (best_cost > 1e8f) continue;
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
          // The real outline near the body (hair, clothes, real limb widths),
          // plus thin cores where the mask lags behind a fast limb.
          in_shape = (m > 0.5f && best_cost < 2.5f) || best_cost < 0.5f;
        } else {
          in_shape = best_cost < 1.0f;
        }
        if (in_shape) {
          size_t i = size_t(y) * kW + x;
          shape_[i] = 1;
          body_[i] = tube < 1e8f ? tube : best_center + best_r;
        }
      }
    }
    // The outline curves away from the camera: up to 6 cm deeper at the edge
    // (chamfer distance to the outside, 3 per pixel).
    for (uint32_t i = 0; i < kW * kH; ++i) {
      edge_[i] = shape_[i] ? 1 << 20 : 0;
    }
    auto at = [&](int x, int y) -> int32_t {
      return (x < 0 || y < 0 || x >= int(kW) || y >= int(kH))
                 ? 0
                 : edge_[size_t(y) * kW + x];
    };
    for (int y = 0; y < int(kH); ++y) {
      for (int x = 0; x < int(kW); ++x) {
        int32_t& e = edge_[size_t(y) * kW + x];
        if (!e) continue;
        e = std::min({e, at(x - 1, y) + 3, at(x, y - 1) + 3,
                      at(x - 1, y - 1) + 4, at(x + 1, y - 1) + 4});
      }
    }
    for (int y = int(kH) - 1; y >= 0; --y) {
      for (int x = int(kW) - 1; x >= 0; --x) {
        int32_t& e = edge_[size_t(y) * kW + x];
        if (!e) continue;
        e = std::min({e, at(x + 1, y) + 3, at(x, y + 1) + 3,
                      at(x + 1, y + 1) + 4, at(x - 1, y + 1) + 4});
      }
    }
    for (int y = y0; y < y1; ++y) {
      for (int x = x0; x < x1; ++x) {
        size_t i = size_t(y) * kW + x;
        if (!shape_[i]) continue;
        // Pixels per metre at this pixel's own depth.
        float ppm = kFocal / (body_[i] * 0.001f);
        float inside_m = (edge_[i] / 3.0f) / ppm;
        float edge = std::clamp(1.0f - inside_m / 0.08f, 0.0f, 1.0f);
        depth_[i] = std::min(depth_[i], body_[i] + 60.0f * edge * edge);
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
