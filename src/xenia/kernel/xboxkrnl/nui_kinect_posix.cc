/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

// The emulated Kinect's camera on macOS and Linux: frames from
// webcam_kinect.py, which turns a webcam into a Kinect for Xbox 360 (MediaPipe
// finds the player and it draws a 640x480 depth picture in millimetres around
// them). It writes each frame into a shared file, guarded by a sequence
// number that is odd while a frame is being written:
//
//   +0  uint32 magic 'XWKC' (0x434B5758)   +4  uint32 version (1)
//   +8  uint32 width (640)                 +12 uint32 height (480)
//   +16 uint32 sequence                    +20 uint32 frame number
//   +24 uint64 reserved
//   +32 RGB, 640 * 480 * 3 bytes, then depth, 640 * 480 uint16 (mm), little
//       endian
//
// The file is "XeniaWebcamKinect" in $TMPDIR (where Python's
// tempfile.gettempdir() puts it on macOS), /dev/shm or /tmp.

#include "xenia/kernel/xboxkrnl/nui_kinect.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/base/platform.h"
#include "xenia/kernel/xboxkrnl/nui_webcam.h"

#if XE_PLATFORM_MAC
#define XE_NUI_WEBCAM_SOURCE_DEFAULT "builtin"
#else
#define XE_NUI_WEBCAM_SOURCE_DEFAULT "file"
#endif
DEFINE_string(nui_webcam_source, XE_NUI_WEBCAM_SOURCE_DEFAULT,
              "Where the webcam Kinect's frames come from: builtin (the Mac's "
              "camera read by Xenia itself, with Apple Vision) or file "
              "(webcam_kinect.py through nui_webcam_file).",
              "NUI");
DEFINE_string(nui_webcam_file, "",
              "Shared file webcam_kinect.py writes its frames to. Empty: "
              "XeniaWebcamKinect in $TMPDIR, /dev/shm or /tmp.",
              "NUI");

namespace xe {
namespace kernel {
namespace xboxkrnl {

namespace {

constexpr uint32_t kMagic = 0x434B5758;  // "XWKC"
constexpr uint32_t kVersion = 1;
constexpr size_t kHeaderBytes = 32;
constexpr size_t kRgbBytes = size_t(KinectCamera::kWidth) *
                             KinectCamera::kHeight * 3;
constexpr size_t kDepthBytes = size_t(KinectCamera::kWidth) *
                               KinectCamera::kHeight * 2;
constexpr size_t kFileBytes = kHeaderBytes + kRgbBytes + kDepthBytes;

std::vector<std::string> CandidatePaths() {
  std::vector<std::string> paths;
  if (!cvars::nui_webcam_file.empty()) {
    paths.push_back(cvars::nui_webcam_file);
    return paths;
  }
  auto add_dir = [&paths](std::string dir) {
    if (dir.empty()) {
      return;
    }
    if (dir.back() != '/') {
      dir += '/';
    }
    paths.push_back(dir + "XeniaWebcamKinect");
  };
  if (const char* tmp = std::getenv("TMPDIR"); tmp && *tmp) {
    add_dir(tmp);
  }
#if defined(__APPLE__)
  // An app opened from the Finder may have no TMPDIR, but the per-user
  // temporary folder (Python's tempfile.gettempdir() in Terminal) is this.
  char user_temp[1024];
  size_t length = confstr(_CS_DARWIN_USER_TEMP_DIR, user_temp, sizeof(user_temp));
  if (length > 0 && length <= sizeof(user_temp)) {
    add_dir(user_temp);
  }
#endif
  paths.push_back("/dev/shm/XeniaWebcamKinect");
  paths.push_back("/tmp/XeniaWebcamKinect");
  return paths;
}

uint32_t LoadU32(const volatile uint8_t* p) {
  // The writer is a little-endian host (x86-64 or Apple silicon), like us.
  uint32_t v;
  std::memcpy(&v, const_cast<const uint8_t*>(p), sizeof(v));
  return v;
}

}  // namespace

struct KinectCamera::Impl {
  std::mutex mutex;
  bool started = false;
  bool builtin = false;  // WebcamKinect, not webcam_kinect.py's file
  uint32_t builtin_frame = 0;
  const uint8_t* view = nullptr;
  std::string path;
  uint32_t last_seq = 0;
  uint32_t frame = 0;
  // Frames per second, counted over a second.
  uint32_t counted = 0;
  std::chrono::steady_clock::time_point count_start;
  float fps = 0.0f;
  std::chrono::steady_clock::time_point last_frame_time;
  bool reported_waiting = false;

  void Unmap() {
    if (view) {
      munmap(const_cast<uint8_t*>(view), kFileBytes);
      view = nullptr;
    }
  }

  // Maps the shared file if webcam_kinect.py has made it.
  bool Map() {
    if (view) {
      return true;
    }
    for (const std::string& candidate : CandidatePaths()) {
      int fd = open(candidate.c_str(), O_RDONLY);
      if (fd < 0) {
        continue;
      }
      struct stat st;
      if (fstat(fd, &st) != 0 || size_t(st.st_size) < kFileBytes) {
        close(fd);
        continue;
      }
      void* mapped = mmap(nullptr, kFileBytes, PROT_READ, MAP_SHARED, fd, 0);
      close(fd);
      if (mapped == MAP_FAILED) {
        continue;
      }
      auto bytes = static_cast<const uint8_t*>(mapped);
      if (LoadU32(bytes) != kMagic || LoadU32(bytes + 4) != kVersion ||
          LoadU32(bytes + 8) != KinectCamera::kWidth ||
          LoadU32(bytes + 12) != KinectCamera::kHeight) {
        XELOGW("Kinect: {} is not a webcam_kinect.py frame file", candidate);
        munmap(mapped, kFileBytes);
        continue;
      }
      view = bytes;
      path = candidate;
      last_seq = LoadU32(view + 16) & ~1u;
      XELOGI("Kinect: reading webcam frames from {}", path);
      return true;
    }
    if (!reported_waiting) {
      reported_waiting = true;
      XELOGW(
          "Kinect: no frames from webcam_kinect.py yet (start it; looking for "
          "XeniaWebcamKinect in $TMPDIR, /dev/shm and /tmp)");
    }
    return false;
  }
};

KinectHardware DetectKinectHardware() {
  // No USB Kinect here: webcam_kinect.py stands in for it.
  return {};
}

void LogKinectReport() {
  XELOGI("Kinect: webcam source (webcam_kinect.py), frame file candidates:");
  for (const std::string& candidate : CandidatePaths()) {
    XELOGI("Kinect:   {}{}", candidate,
           access(candidate.c_str(), R_OK) == 0 ? " (present)" : "");
  }
}

void LogKinectDevices() {}

KinectCamera* KinectCamera::Get() {
  static KinectCamera camera;
  return &camera;
}

KinectCamera::~KinectCamera() {
  Stop();
  delete impl_;
}

bool KinectCamera::Start(const std::string& mode) {
  if (!impl_) {
    impl_ = new Impl();
  }
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (mode == "kinect2" || mode == "none") {
    return false;
  }
  if (!impl_->started) {
    impl_->started = true;
    impl_->count_start = std::chrono::steady_clock::now();
    impl_->last_frame_time = impl_->count_start;
    if (cvars::nui_webcam_source == "builtin") {
      if (WebcamKinect::Get()->Start()) {
        impl_->builtin = true;
        XELOGI("Kinect: built-in webcam source ({})",
               WebcamKinect::Get()->status());
        return true;
      }
      XELOGW("Kinect: built-in webcam unavailable ({}), using "
             "webcam_kinect.py's frames",
             WebcamKinect::Get()->status());
    }
    LogKinectReport();
    // The sensor is present from the start, so a game started before
    // webcam_kinect.py still finds a Kinect; frames come once it runs.
    impl_->Map();
  }
  return true;
}

bool KinectCamera::Restart(const std::string& mode) {
  Stop();
  return Start(mode);
}

bool KinectCamera::Read(uint16_t* depth_mm, uint8_t* rgb,
                        uint32_t* frame_number) {
  if (!impl_) {
    return false;
  }
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (!impl_->started) {
    return false;
  }
  if (impl_->builtin) {
    if (!WebcamKinect::Get()->Read(depth_mm, rgb, &impl_->builtin_frame)) {
      return false;
    }
    ++impl_->frame;
    if (impl_->frame == *frame_number) {
      ++impl_->frame;
    }
    *frame_number = impl_->frame;
    return true;
  }
  auto now = std::chrono::steady_clock::now();
  if (!impl_->view) {
    // Look for the file again now and then (webcam_kinect.py started later).
    static std::chrono::steady_clock::time_point last_try;
    if (now - last_try < std::chrono::seconds(1)) {
      return false;
    }
    last_try = now;
    if (!impl_->Map()) {
      return false;
    }
  }
  const volatile uint8_t* view = impl_->view;
  bool got = false;
  for (int attempt = 0; attempt < 4 && !got; ++attempt) {
    uint32_t s1 = LoadU32(view + 16);
    std::atomic_thread_fence(std::memory_order_acquire);
    if ((s1 & 1u) || s1 == impl_->last_seq) {
      break;
    }
    std::memcpy(rgb, impl_->view + kHeaderBytes, kRgbBytes);
    std::memcpy(depth_mm, impl_->view + kHeaderBytes + kRgbBytes, kDepthBytes);
    std::atomic_thread_fence(std::memory_order_acquire);
    if (LoadU32(view + 16) == s1) {
      impl_->last_seq = s1;
      got = true;
    }
  }
  double elapsed =
      std::chrono::duration<double>(now - impl_->count_start).count();
  if (elapsed >= 1.0) {
    impl_->fps = float(impl_->counted / elapsed);
    impl_->counted = 0;
    impl_->count_start = now;
  }
  if (!got) {
    // webcam_kinect.py restarted: it made a new file, so map it again.
    if (now - impl_->last_frame_time > std::chrono::seconds(3)) {
      impl_->last_frame_time = now;
      impl_->Unmap();
      impl_->reported_waiting = false;
    }
    return false;
  }
  impl_->last_frame_time = now;
  ++impl_->counted;
  ++impl_->frame;
  if (impl_->frame == *frame_number) {
    ++impl_->frame;
  }
  *frame_number = impl_->frame;
  return true;
}

void KinectCamera::Stop() {
  if (!impl_) {
    return;
  }
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (impl_->builtin) {
    WebcamKinect::Get()->Stop();
    impl_->builtin = false;
  }
  impl_->Unmap();
  impl_->started = false;
  impl_->fps = 0.0f;
}

void KinectCamera::SetView(int, double) {}

KinectCamera::Status KinectCamera::GetStatus() {
  Status status;
  if (!impl_) {
    status.message = "Not started.";
    return status;
  }
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (impl_->started && impl_->builtin) {
    status.kind = KinectSensorKind::kKinect1;
    status.streaming = true;
    status.frames_per_second = WebcamKinect::Get()->frames_per_second();
    status.message = WebcamKinect::Get()->status();
  } else if (impl_->started) {
    status.kind = KinectSensorKind::kKinect1;
    status.streaming = impl_->view != nullptr;
    status.frames_per_second = impl_->fps;
    status.message = impl_->view ? "Webcam (webcam_kinect.py)"
                                 : "Waiting for webcam_kinect.py.";
  } else {
    status.message = "Stopped.";
  }
  return status;
}

// No Kinect microphone array here: the title gets silence
// (xboxkrnl_audio.cc).
KinectMicrophones* KinectMicrophones::Get() {
  static KinectMicrophones microphones;
  return &microphones;
}
std::vector<std::string> KinectMicrophones::ListDevices() { return {}; }
bool KinectMicrophones::Start() { return false; }
bool KinectMicrophones::Restart() { return false; }
bool KinectMicrophones::Read(int32_t (*)[kChannels], uint32_t) {
  return false;
}
void KinectMicrophones::Stop() {}
std::string KinectMicrophones::device_name() { return {}; }
float KinectMicrophones::level() { return 0.0f; }
KinectMicrophones::~KinectMicrophones() = default;

}  // namespace xboxkrnl
}  // namespace kernel
}  // namespace xe
