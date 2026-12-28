#include "encoder.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <utility>

#include "encoder_cpu.h"
#include "encoder_weights.h"

#ifdef ARCJET_ENABLE_GPU
#include "encoder_gpu_ze.h"
#endif

namespace arcjet::vision {
namespace {

// What ARCJET_VISION_BACKEND asks for; `note` is appended to the log line.
struct Choice {
  Encoder::Backend backend = Encoder::Backend::kAuto;
  std::string note;
};

Choice choice_from_env() {
  Choice c;
  const char* v = std::getenv("ARCJET_VISION_BACKEND");
  if (v == nullptr || v[0] == '\0') return c;
  c.note = std::string("ARCJET_VISION_BACKEND=") + v;
  if (std::strcmp(v, "cpu") == 0) {
    c.backend = Encoder::Backend::kCpu;
  } else if (std::strcmp(v, "gpu") == 0) {
    c.backend = Encoder::Backend::kGpu;
  } else {
    c.note += " is not cpu or gpu, ignored";
  }
  return c;
}

// One line on stderr: "[vision] encoder backend: <cpu|gpu> (<reason>[; <note>])".
void log_backend(const char* backend, const std::string& reason, const std::string& note) {
  std::fprintf(stderr, "[vision] encoder backend: %s (%s%s%s)\n", backend, reason.c_str(),
               note.empty() ? "" : "; ", note.c_str());
}

std::unique_ptr<Encoder> open_impl(const std::string& path, Encoder::Backend want,
                                   const std::string& note, std::string* error,
                                   arcjet::runtime::ZeDeviceSession* shared_session) {
  WeightFile file;  // mapped, not read
  std::string err;
  if (!file.open(path, &err)) {
    if (error != nullptr) *error = err;
    return nullptr;
  }
  const auto open_cpu = [&file] {
    Weights weights;
    weights.load(file);
    return std::make_unique<CpuEncoder>(std::move(weights));
  };
  if (want == Encoder::Backend::kCpu) {
    log_backend("cpu", "CPU requested", note);
    return open_cpu();
  }
  std::string why;
#ifdef ARCJET_ENABLE_GPU
  bool out_of_memory = false;
  if (std::unique_ptr<GpuEncoder> gpu =
          make_gpu_encoder(file, &why, &out_of_memory, shared_session)) {
    log_backend("gpu", gpu->device_name(), note);
    return gpu;
  }
  if (out_of_memory && want == Encoder::Backend::kGpuOnly) {
    std::fprintf(stderr, "[vision] the encoder did not open: %s\n", why.c_str());
    throw std::bad_alloc();
  }
#else
  (void)shared_session;
  why = "this build has no GPU backend";
#endif
  if (want == Encoder::Backend::kGpuOnly) {
    if (error != nullptr) *error = "GPU unavailable: " + why;
    return nullptr;
  }
  std::string reason = "GPU unavailable: " + why;
  if (want == Encoder::Backend::kGpu) reason += "; GPU was requested";
  log_backend("cpu", reason, note);
  return open_cpu();
}

}  // namespace

std::string Encoder::problem(const std::string& safetensors_path, Backend backend) {
  std::string why;
  WeightFile file;
  if (!file.open(safetensors_path, &why)) return why;
  if (backend != Backend::kGpuOnly) return {};
#ifdef ARCJET_ENABLE_GPU
  return missing_vision_kernels();
#else
  return "this build has no GPU backend";
#endif
}

std::unique_ptr<Encoder> Encoder::open(const std::string& safetensors_path, std::string* error) {
  const Choice c = choice_from_env();
  return open_impl(safetensors_path, c.backend, c.note, error, nullptr);
}

std::unique_ptr<Encoder> Encoder::open(const std::string& safetensors_path, Backend backend,
                                       std::string* error,
                                       arcjet::runtime::ZeDeviceSession* shared_session) {
  return open_impl(safetensors_path, backend, std::string(), error, shared_session);
}

}  // namespace arcjet::vision
