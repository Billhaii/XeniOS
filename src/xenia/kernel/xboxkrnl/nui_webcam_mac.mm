/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

// The Mac's webcam as the emulated Kinect, inside Xenia: AVFoundation for the
// camera, Apple Vision for the player's body pose and outline (it runs on the
// Neural Engine, so it costs little CPU and stays at full speed with Xenia
// fullscreen), and WebcamDepthSynth for the Kinect depth picture.

#include "xenia/kernel/xboxkrnl/nui_webcam.h"

#import <AVFoundation/AVFoundation.h>
#import <CoreVideo/CoreVideo.h>
#import <Vision/Vision.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "xenia/base/clock.h"
#include "xenia/base/cvar.h"
#include "xenia/base/filesystem.h"
#include "xenia/base/logging.h"

DEFINE_double(nui_webcam_lead_ms, 70.0,
              "Built-in webcam Kinect: draw the body this many milliseconds "
              "ahead of what the camera saw, to make up for the delay of the "
              "camera and the game's tracker (raise it if scoring is late).",
              "NUI");
DEFINE_double(nui_webcam_player_height, 1.65,
              "Built-in webcam Kinect: the player's height in metres, for how "
              "far from the camera they stand.",
              "NUI");
DEFINE_double(nui_webcam_game_fps, 0.0,
              "Most webcam frames a second handed to the game (0: all, about "
              "30). Fewer lets a game whose Kinect tracking falls behind "
              "catch up instead of running late.",
              "NUI");
DEFINE_int32(nui_webcam_max_players, 4,
             "Most people the webcam Kinect shows the game (1-4). 1 for a "
             "single player keeps a picture or someone passing by from "
             "becoming a second player.",
             "NUI");
DEFINE_bool(nui_webcam_floor, false,
            "Show the floor in the webcam Kinect's depth picture. Off, the "
            "player stands in front of a wall only: games took the floor near "
            "the feet as part of the player's outline.",
            "NUI");
DECLARE_bool(nui_skeleton_log);
DECLARE_path(log_file);
DEFINE_string(nui_webcam_device, "",
              "Built-in webcam Kinect: a camera whose name contains this text. "
              "Empty: the built-in camera, else the first one.",
              "NUI");

namespace xe {
namespace kernel {
namespace xboxkrnl {
class WebcamEngine;
}  // namespace xboxkrnl
}  // namespace kernel
}  // namespace xe

@interface XeWebcamDelegate
    : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate>
@property(nonatomic, assign) xe::kernel::xboxkrnl::WebcamEngine* engine;
@end

namespace xe {
namespace kernel {
namespace xboxkrnl {

namespace {

double NowSeconds() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

constexpr uint32_t kWidth = WebcamDepthSynth::kWidth;
constexpr uint32_t kHeight = WebcamDepthSynth::kHeight;

// Vision's joint names in WebcamJoint order.
VNHumanBodyPoseObservationJointName JointName(uint32_t joint) {
  switch (joint) {
    case kJointNose:
      return VNHumanBodyPoseObservationJointNameNose;
    case kJointLeftEar:
      return VNHumanBodyPoseObservationJointNameLeftEar;
    case kJointRightEar:
      return VNHumanBodyPoseObservationJointNameRightEar;
    case kJointNeck:
      return VNHumanBodyPoseObservationJointNameNeck;
    case kJointLeftShoulder:
      return VNHumanBodyPoseObservationJointNameLeftShoulder;
    case kJointRightShoulder:
      return VNHumanBodyPoseObservationJointNameRightShoulder;
    case kJointLeftElbow:
      return VNHumanBodyPoseObservationJointNameLeftElbow;
    case kJointRightElbow:
      return VNHumanBodyPoseObservationJointNameRightElbow;
    case kJointLeftWrist:
      return VNHumanBodyPoseObservationJointNameLeftWrist;
    case kJointRightWrist:
      return VNHumanBodyPoseObservationJointNameRightWrist;
    case kJointRoot:
      return VNHumanBodyPoseObservationJointNameRoot;
    case kJointLeftHip:
      return VNHumanBodyPoseObservationJointNameLeftHip;
    case kJointRightHip:
      return VNHumanBodyPoseObservationJointNameRightHip;
    case kJointLeftKnee:
      return VNHumanBodyPoseObservationJointNameLeftKnee;
    case kJointRightKnee:
      return VNHumanBodyPoseObservationJointNameRightKnee;
    case kJointLeftAnkle:
      return VNHumanBodyPoseObservationJointNameLeftAnkle;
    case kJointRightAnkle:
    default:
      return VNHumanBodyPoseObservationJointNameRightAnkle;
  }
}

}  // namespace

class WebcamEngine {
 public:
  bool Start();
  void Stop();
  void Process(CVPixelBufferRef frame, double time_s, double camera_age_s);
  bool Read(uint16_t* depth_mm, uint8_t* rgb, uint32_t* frame_number);
  float fps() const { return fps_.load(); }
  std::string status() {
    std::lock_guard<std::mutex> lock(status_mutex_);
    return status_;
  }

 private:
  void SetStatus(std::string text) {
    std::lock_guard<std::mutex> lock(status_mutex_);
    status_ = std::move(text);
  }
  bool OpenSession();
  void LogInput(const WebcamPose* pose, double camera_age_s);
  std::FILE* input_log_ = nullptr;
  bool input_log_opened_ = false;
  uint64_t input_log_flush_ms_ = 0;
  double last_read_ = 0.0;

  std::mutex start_mutex_;
  bool started_ = false;
  AVCaptureSession* session_ = nil;
  XeWebcamDelegate* delegate_ = nil;
  dispatch_queue_t queue_ = nullptr;
  VNDetectHumanBodyPoseRequest* pose_request_ = nil;
  VNGeneratePersonSegmentationRequest* mask_request_ = nil;

  WebcamDepthSynth synth_;
  std::vector<uint8_t> mask_;
  std::vector<uint16_t> work_depth_ = std::vector<uint16_t>(kWidth * kHeight);
  std::vector<uint8_t> work_rgb_ = std::vector<uint8_t>(kWidth * kHeight * 3);

  std::mutex frame_mutex_;
  std::vector<uint16_t> depth_ = std::vector<uint16_t>(kWidth * kHeight);
  std::vector<uint8_t> rgb_ = std::vector<uint8_t>(kWidth * kHeight * 3);
  uint32_t frame_ = 0;
  double frame_time_ = 0.0;  // when the newest frame was finished

  // Where the delay goes, logged every few seconds: the camera's own (light
  // to picture), our work, and how long a frame waits for the game.
  struct Stats {
    uint32_t frames = 0, reads = 0, players = 0;
    double camera_age = 0, work = 0, work_max = 0, wait = 0;
  };
  std::mutex stats_mutex_;
  Stats stats_;
  double stats_start_ = 0.0;

  std::atomic<float> fps_{0.0f};
  uint32_t counted_ = 0;
  double count_start_ = 0.0;
  std::mutex status_mutex_;
  std::string status_ = "Not started.";
};

bool WebcamEngine::OpenSession() {
  // Built without ARC: objects made with alloc are released by hand, the
  // others belong to this pool.
  @autoreleasepool {
  NSArray<AVCaptureDeviceType>* types = @[
    AVCaptureDeviceTypeBuiltInWideAngleCamera, AVCaptureDeviceTypeExternal,
    AVCaptureDeviceTypeContinuityCamera
  ];
  AVCaptureDeviceDiscoverySession* discovery = [AVCaptureDeviceDiscoverySession
      discoverySessionWithDeviceTypes:types
                            mediaType:AVMediaTypeVideo
                             position:AVCaptureDevicePositionUnspecified];
  AVCaptureDevice* device = nil;
  NSString* wanted =
      [NSString stringWithUTF8String:cvars::nui_webcam_device.c_str()];
  for (AVCaptureDevice* candidate in discovery.devices) {
    XELOGI("Kinect webcam: camera found: {}",
           candidate.localizedName.UTF8String);
    if (wanted.length &&
        [candidate.localizedName rangeOfString:wanted
                                       options:NSCaseInsensitiveSearch]
                .location != NSNotFound) {
      device = candidate;
      break;
    }
    if (!device ||
        (candidate.deviceType == AVCaptureDeviceTypeBuiltInWideAngleCamera &&
         device.deviceType != AVCaptureDeviceTypeBuiltInWideAngleCamera)) {
      device = candidate;
    }
  }
  if (!device) {
    SetStatus("No camera found.");
    XELOGW("Kinect webcam: no camera found");
    return false;
  }

  NSError* error = nil;
  AVCaptureDeviceInput* input = [AVCaptureDeviceInput deviceInputWithDevice:device
                                                                      error:&error];
  if (!input) {
    SetStatus("The camera could not be opened.");
    XELOGW("Kinect webcam: cannot open {}: {}", device.localizedName.UTF8String,
           error ? error.localizedDescription.UTF8String : "unknown error");
    return false;
  }
  session_ = [[AVCaptureSession alloc] init];
  [session_ beginConfiguration];
  if ([session_ canSetSessionPreset:AVCaptureSessionPreset640x480]) {
    session_.sessionPreset = AVCaptureSessionPreset640x480;
  } else if ([session_ canSetSessionPreset:AVCaptureSessionPreset1280x720]) {
    session_.sessionPreset = AVCaptureSessionPreset1280x720;
  }
  if (![session_ canAddInput:input]) {
    [session_ commitConfiguration];
    SetStatus("The camera could not be used.");
    return false;
  }
  [session_ addInput:input];

  AVCaptureVideoDataOutput* output = [[AVCaptureVideoDataOutput alloc] init];
  output.videoSettings = @{
    (NSString*)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA)
  };
  // Only the newest picture: an old one waiting would be delay.
  output.alwaysDiscardsLateVideoFrames = YES;
  queue_ = dispatch_queue_create(
      "xenia.kinect.webcam",
      dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,
                                              QOS_CLASS_USER_INTERACTIVE, 0));
  delegate_ = [[XeWebcamDelegate alloc] init];
  delegate_.engine = this;
  [output setSampleBufferDelegate:delegate_ queue:queue_];
  if (![session_ canAddOutput:output]) {
    [output release];
    [session_ commitConfiguration];
    SetStatus("The camera could not be used.");
    return false;
  }
  [session_ addOutput:output];
  [output release];  // the session keeps it
  [session_ commitConfiguration];

  pose_request_ = [[VNDetectHumanBodyPoseRequest alloc] init];
  mask_request_ = [[VNGeneratePersonSegmentationRequest alloc] init];
  mask_request_.qualityLevel = VNGeneratePersonSegmentationRequestQualityLevelBalanced;
  mask_request_.outputPixelFormat = kCVPixelFormatType_OneComponent8;

  count_start_ = xe::kernel::xboxkrnl::NowSeconds();
  // A steady 30 pictures a second. In a dim room the camera otherwise
  // lengthens its exposure and slows to 10-15, and each picture comes later.
  // Locked across startRunning so the session preset doesn't undo it.
  bool locked = [device lockForConfiguration:&error];
  if (locked) {
    bool can_30 = false;
    for (AVFrameRateRange* range in
         device.activeFormat.videoSupportedFrameRateRanges) {
      if (range.minFrameRate <= 30.0 && range.maxFrameRate >= 30.0) {
        can_30 = true;
      }
    }
    if (can_30) {
      device.activeVideoMinFrameDuration = CMTimeMake(1, 30);
      device.activeVideoMaxFrameDuration = CMTimeMake(1, 30);
      XELOGI("Kinect webcam: camera held at 30 fps");
    }
  }
  [session_ startRunning];
  if (locked) {
    [device unlockForConfiguration];
  }
  SetStatus(std::string("Webcam: ") + device.localizedName.UTF8String);
  XELOGI("Kinect webcam: using {}", device.localizedName.UTF8String);
  return true;
  }  // @autoreleasepool
}

bool WebcamEngine::Start() {
  std::lock_guard<std::mutex> lock(start_mutex_);
  if (started_) {
    return true;
  }
  synth_.set_lead_ms(float(cvars::nui_webcam_lead_ms));
  synth_.set_player_height(float(cvars::nui_webcam_player_height));
  synth_.set_floor(cvars::nui_webcam_floor);
  AVAuthorizationStatus access =
      [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
  if (access == AVAuthorizationStatusDenied ||
      access == AVAuthorizationStatusRestricted) {
    SetStatus("Camera access is off for Xenia (System Settings > Privacy & "
              "Security > Camera).");
    XELOGW("Kinect webcam: camera access denied; allow it in System Settings "
           "> Privacy & Security > Camera");
    return false;
  }
  started_ = true;
  if (access == AVAuthorizationStatusNotDetermined) {
    // macOS asks the player; the camera starts once they allow it. The Kinect
    // is present meanwhile, so the game keeps waiting for frames.
    SetStatus("Waiting for camera permission.");
    [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo
                             completionHandler:^(BOOL granted) {
                               if (granted) {
                                 std::lock_guard<std::mutex> start_lock(
                                     start_mutex_);
                                 if (started_ && !session_) {
                                   OpenSession();
                                 }
                               } else {
                                 SetStatus("Camera access was not allowed.");
                                 XELOGW("Kinect webcam: camera access not "
                                        "allowed");
                               }
                             }];
    return true;
  }
  if (!OpenSession()) {
    started_ = false;
    return false;
  }
  return true;
}

void WebcamEngine::Stop() {
  std::lock_guard<std::mutex> lock(start_mutex_);
  if (session_) {
    [session_ stopRunning];
    [session_ release];
    session_ = nil;
  }
  if (delegate_) {
    delegate_.engine = nullptr;
    [delegate_ release];
    delegate_ = nil;
  }
  started_ = false;
  fps_ = 0.0f;
  SetStatus("Stopped.");
}

void WebcamEngine::Process(CVPixelBufferRef frame, double time_s,
                           double camera_age_s) {
  @autoreleasepool {
    const size_t frame_width = CVPixelBufferGetWidth(frame);
    const size_t frame_height = CVPixelBufferGetHeight(frame);
    if (!frame_width || !frame_height) {
      return;
    }
    // The Kinect's 4:3 picture: the middle of a wider camera frame.
    double crop_w = double(frame_width), crop_h = double(frame_height);
    if (crop_w * 3 > crop_h * 4) {
      crop_w = crop_h * 4 / 3;
    } else {
      crop_h = crop_w * 3 / 4;
    }
    const double crop_x = (frame_width - crop_w) / 2;
    const double crop_y = (frame_height - crop_h) / 2;

    VNImageRequestHandler* handler = [[[VNImageRequestHandler alloc]
        initWithCVPixelBuffer:frame
                      options:@{}] autorelease];
    NSError* error = nil;
    if (![handler performRequests:@[ pose_request_, mask_request_ ]
                            error:&error]) {
      static bool logged = false;
      if (!logged) {
        logged = true;
        XELOGW("Kinect webcam: Vision failed: {}",
               error ? error.localizedDescription.UTF8String : "unknown");
      }
    }

    // Everyone's pose (up to WebcamDepthSynth::kMaxPlayers, the most
    // confident first), in the 4:3 picture's coordinates.
    NSArray<VNHumanBodyPoseObservation*>* people = [pose_request_.results
        sortedArrayUsingComparator:^NSComparisonResult(
            VNHumanBodyPoseObservation* a, VNHumanBodyPoseObservation* b) {
          return a.confidence > b.confidence   ? NSOrderedAscending
                 : a.confidence < b.confidence ? NSOrderedDescending
                                               : NSOrderedSame;
        }];
    const size_t max_players = size_t(std::clamp<int32_t>(
        cvars::nui_webcam_max_players, 1, WebcamDepthSynth::kMaxPlayers));
    WebcamPose poses[WebcamDepthSynth::kMaxPlayers];
    size_t pose_count = 0;
    for (VNHumanBodyPoseObservation* observation in people) {
      if (pose_count >= max_players) {
        break;
      }
      WebcamPose& pose = poses[pose_count];
      uint32_t seen = 0;
      for (uint32_t j = 0; j < kJointCount; ++j) {
        VNRecognizedPoint* point =
            [observation recognizedPointForJointName:JointName(j) error:nil];
        if (!point || point.confidence <= 0.0f) {
          continue;
        }
        // Vision's origin is the bottom left.
        double px = point.location.x * frame_width;
        double py = (1.0 - point.location.y) * frame_height;
        pose.x[j] = float((px - crop_x) / crop_w);
        pose.y[j] = float((py - crop_y) / crop_h);
        pose.confidence[j] = point.confidence;
        if (point.confidence >= 0.2f) {
          ++seen;
        }
      }
      // A few stray points are not a player (a poster, a reflection).
      if (seen >= 6) {
        pose.found = true;
        ++pose_count;
      } else {
        pose = WebcamPose();
      }
    }

    // A body much smaller in the picture than the biggest is not a player:
    // a poster, a photo, the dancer on a TV, a toy. The game took one for a
    // second person standing 3.6 m away, 80 cm tall.
    if (pose_count > 1) {
      float size[WebcamDepthSynth::kMaxPlayers] = {};
      float biggest = 0.0f;
      for (size_t i = 0; i < pose_count; ++i) {
        const WebcamPose& p = poses[i];
        auto seen = [&](WebcamJoint j) { return p.confidence[j] >= 0.2f; };
        auto span = [&](WebcamJoint a, WebcamJoint b) {
          return std::hypot(p.x[a] - p.x[b], (p.y[a] - p.y[b]) * 0.75f);
        };
        if (seen(kJointNeck) && seen(kJointRoot)) {
          size[i] = span(kJointNeck, kJointRoot);
        } else if (seen(kJointLeftShoulder) && seen(kJointRightShoulder)) {
          size[i] = 1.45f * span(kJointLeftShoulder, kJointRightShoulder);
        }
        biggest = std::max(biggest, size[i]);
      }
      size_t kept = 0;
      for (size_t i = 0; i < pose_count; ++i) {
        if (size[i] >= 0.45f * biggest) {
          poses[kept++] = poses[i];
        }
      }
      for (size_t i = kept; i < pose_count; ++i) {
        poses[i] = WebcamPose();
      }
      pose_count = kept;
    }

    // The person mask, cropped to the same 4:3 picture.
    const uint8_t* mask = nullptr;
    uint32_t mask_w = 0, mask_h = 0;
    VNPixelBufferObservation* mask_observation =
        mask_request_.results.firstObject;
    if (mask_observation && mask_observation.pixelBuffer) {
      CVPixelBufferRef buffer = mask_observation.pixelBuffer;
      CVPixelBufferLockBaseAddress(buffer, kCVPixelBufferLock_ReadOnly);
      const size_t full_w = CVPixelBufferGetWidth(buffer);
      const size_t full_h = CVPixelBufferGetHeight(buffer);
      const size_t stride = CVPixelBufferGetBytesPerRow(buffer);
      const auto* base =
          static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(buffer));
      if (base && full_w && full_h) {
        const size_t x0 = size_t(crop_x / frame_width * full_w);
        const size_t y0 = size_t(crop_y / frame_height * full_h);
        mask_w = uint32_t(std::max<double>(1, crop_w / frame_width * full_w));
        mask_h = uint32_t(std::max<double>(1, crop_h / frame_height * full_h));
        mask_w = uint32_t(std::min<size_t>(mask_w, full_w - x0));
        mask_h = uint32_t(std::min<size_t>(mask_h, full_h - y0));
        mask_.resize(size_t(mask_w) * mask_h);
        for (uint32_t y = 0; y < mask_h; ++y) {
          std::memcpy(&mask_[size_t(y) * mask_w], base + (y0 + y) * stride + x0,
                      mask_w);
        }
        mask = mask_.data();
      }
      CVPixelBufferUnlockBaseAddress(buffer, kCVPixelBufferLock_ReadOnly);
    }

    synth_.Build(poses, pose_count, mask, mask_w, mask_h, time_s,
                 work_depth_.data());
    if (cvars::nui_skeleton_log) {
      LogInput(pose_count ? &poses[0] : nullptr, camera_age_s);
    }

    // The colour picture, 640x480 RGB from the camera's BGRA.
    CVPixelBufferLockBaseAddress(frame, kCVPixelBufferLock_ReadOnly);
    const auto* bgra =
        static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(frame));
    const size_t stride = CVPixelBufferGetBytesPerRow(frame);
    if (bgra) {
      for (uint32_t y = 0; y < kHeight; ++y) {
        const size_t sy = std::min(size_t(crop_y + (y + 0.5) * crop_h / kHeight),
                                   frame_height - 1);
        const uint8_t* row = bgra + sy * stride;
        uint8_t* out = &work_rgb_[size_t(y) * kWidth * 3];
        for (uint32_t x = 0; x < kWidth; ++x) {
          const size_t sx = std::min(
              size_t(crop_x + (x + 0.5) * crop_w / kWidth), frame_width - 1);
          out[x * 3 + 0] = row[sx * 4 + 2];
          out[x * 3 + 1] = row[sx * 4 + 1];
          out[x * 3 + 2] = row[sx * 4 + 0];
        }
      }
    }
    CVPixelBufferUnlockBaseAddress(frame, kCVPixelBufferLock_ReadOnly);

    {
      std::lock_guard<std::mutex> lock(frame_mutex_);
      depth_.swap(work_depth_);
      rgb_.swap(work_rgb_);
      ++frame_;
      frame_time_ = xe::kernel::xboxkrnl::NowSeconds();
    }
    ++counted_;
    double now = xe::kernel::xboxkrnl::NowSeconds();
    {
      std::lock_guard<std::mutex> lock(stats_mutex_);
      const double work = now - time_s;
      ++stats_.frames;
      stats_.camera_age += camera_age_s;
      stats_.work += work;
      stats_.work_max = std::max(stats_.work_max, work);
      stats_.players = std::max<uint32_t>(stats_.players, uint32_t(pose_count));
      if (stats_start_ == 0.0) {
        stats_start_ = now;
      } else if (now - stats_start_ >= 5.0) {
        const double span = now - stats_start_;
        const double n = std::max<uint32_t>(stats_.frames, 1);
        XELOGI(
            "Kinect webcam: {:.1f} fps, camera delay {:.0f} ms, processing "
            "{:.0f} ms (max {:.0f}), game takes {:.1f} frames/s, a frame "
            "waits {:.0f} ms for the game, up to {} players",
            stats_.frames / span, 1000.0 * stats_.camera_age / n,
            1000.0 * stats_.work / n, 1000.0 * stats_.work_max,
            stats_.reads / span,
            stats_.reads ? 1000.0 * stats_.wait / stats_.reads : 0.0,
            stats_.players);
        stats_ = Stats();
        stats_start_ = now;
      }
    }
    if (now - count_start_ >= 1.0) {
      fps_ = float(counted_ / (now - count_start_));
      counted_ = 0;
      count_start_ = now;
    }
  }
}

// The player's wrists as the camera saw them, on the same clock as
// xenia-skeleton.csv (the game's skeletons), so the two show the game's delay.
void WebcamEngine::LogInput(const WebcamPose* pose, double camera_age_s) {
  const uint64_t ms = Clock::QueryHostUptimeMillis();
  if (!input_log_opened_) {
    input_log_opened_ = true;
    std::filesystem::path folder =
        cvars::log_file.empty()
            ? xe::filesystem::GetExecutableFolder()
            : std::filesystem::path(cvars::log_file).parent_path();
    input_log_ = xe::filesystem::OpenFile(folder / "xenia-webcam.csv", "w");
    if (input_log_) {
      std::fputs("ms,wrist_l_x,wrist_l_y,wrist_r_x,wrist_r_y,neck_x,neck_y\n",
                 input_log_);
    }
  }
  if (!input_log_ || !pose) {
    return;
  }
  // When the light hit the camera, not when the picture got here.
  const uint64_t seen_ms = ms - uint64_t(camera_age_s * 1000.0);
  std::fprintf(input_log_, "%llu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
               static_cast<unsigned long long>(seen_ms),
               pose->x[kJointLeftWrist], pose->y[kJointLeftWrist],
               pose->x[kJointRightWrist], pose->y[kJointRightWrist],
               pose->x[kJointNeck], pose->y[kJointNeck]);
  if (ms - input_log_flush_ms_ >= 1000) {
    input_log_flush_ms_ = ms;
    std::fflush(input_log_);
  }
}

bool WebcamEngine::Read(uint16_t* depth_mm, uint8_t* rgb,
                        uint32_t* frame_number) {
  std::lock_guard<std::mutex> lock(frame_mutex_);
  if (!frame_ || frame_ == *frame_number) {
    return false;
  }
  if (cvars::nui_webcam_game_fps > 0.0) {
    const double now = xe::kernel::xboxkrnl::NowSeconds();
    if (now - last_read_ < 0.95 / cvars::nui_webcam_game_fps) {
      return false;
    }
    last_read_ = now;
  }
  std::memcpy(depth_mm, depth_.data(), depth_.size() * sizeof(uint16_t));
  std::memcpy(rgb, rgb_.data(), rgb_.size());
  *frame_number = frame_;
  {
    std::lock_guard<std::mutex> stats_lock(stats_mutex_);
    ++stats_.reads;
    stats_.wait += xe::kernel::xboxkrnl::NowSeconds() - frame_time_;
  }
  return true;
}

namespace {
WebcamEngine& Engine() {
  static WebcamEngine engine;
  return engine;
}
}  // namespace

WebcamKinect* WebcamKinect::Get() {
  static WebcamKinect webcam;
  return &webcam;
}
bool WebcamKinect::Start() { return Engine().Start(); }
void WebcamKinect::Stop() { Engine().Stop(); }
bool WebcamKinect::Read(uint16_t* depth_mm, uint8_t* rgb,
                        uint32_t* frame_number) {
  return Engine().Read(depth_mm, rgb, frame_number);
}
float WebcamKinect::frames_per_second() const { return Engine().fps(); }
std::string WebcamKinect::status() const { return Engine().status(); }

}  // namespace xboxkrnl
}  // namespace kernel
}  // namespace xe

@implementation XeWebcamDelegate
- (void)captureOutput:(AVCaptureOutput*)output
    didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
           fromConnection:(AVCaptureConnection*)connection {
  CVPixelBufferRef frame = CMSampleBufferGetImageBuffer(sampleBuffer);
  if (frame && self.engine) {
    // How old the picture already is: its timestamp is on the host clock.
    double age = CMTimeGetSeconds(
        CMTimeSubtract(CMClockGetTime(CMClockGetHostTimeClock()),
                       CMSampleBufferGetPresentationTimeStamp(sampleBuffer)));
    if (!(age >= 0.0 && age < 5.0)) {
      age = 0.0;
    }
    self.engine->Process(frame, xe::kernel::xboxkrnl::NowSeconds(), age);
  }
}
@end
