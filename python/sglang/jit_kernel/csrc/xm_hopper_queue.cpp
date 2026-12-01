/*
 * SPDX-License-Identifier: MIT
 *
 * Independent Hopper CE publication against an observed CUDA primary VASpace.
 * Driver ABI: NVIDIA open-gpu-kernel-modules 595.99.02, commit
 * e394a404108a9ce5bba988c1dddf694dabbd4a43 (headers only; no driver changes).
 *
 * RM/UVM resource choreography is adapted from maxime-peim/libmc, commit
 * b49ff2cf9cf325f7e579d4e0777505db8bb8cd16, Copyright (c) 2026 Cisco and/or
 * its affiliates, MIT. The submission format is also described by
 * libcuda-research 516ea834dd1859a841ba5178d7fd02e048347e2b.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#include "xm_hopper_queue.h"
#include "xm_hopper_queue_lifecycle.h"

#include <cuda.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <exception>

#include "nvos.h"
#include "nvmisc.h"
#include "nv-ioctl.h"
#include "nv_escape.h"
#include "nv-unix-nvos-params-wrappers.h"
#include "uvm_ioctl.h"
#include "alloc/alloc_channel.h"
#include "class/cl0040.h"
#include "class/cl0080.h"
#include "class/cl2080.h"
#include "class/cl90f1.h"
#include "class/cla06c.h"
#include "class/clb0b5sw.h"
#include "class/clc661.h"
#include "class/clc86f.h"
#include "class/clc8b5.h"
#include "ctrl/ctrl2080/ctrl2080ce.h"
#include "ctrl/ctrl0080/ctrl0080gpu.h"
#include "ctrl/ctrlc36f.h"
#include "ctrl/ctrla06f/ctrla06fgpfifo.h"

namespace {
constexpr uint64_t kControlBytes = 2ULL << 20;
constexpr uint64_t kChannelReserveBytes = 4ULL << 20;
constexpr uint32_t kEntries = 512;
constexpr uint64_t kUserdOffset = 0x2000;
constexpr uint64_t kMmioBytes = 0x10000;
constexpr char kDriverRevision[] = "e394a404108a9ce5bba988c1dddf694dabbd4a43";
thread_local std::string last_error;
thread_local std::string json_output;
thread_local bool observing = false;

int fail(const std::string& what) { last_error = what; return -1; }

template<class F> int abi_status(F body) noexcept {
  try { return body(); }
  catch (const std::exception& error) { return fail(std::string("native publisher exception: ") + error.what()); }
  catch (...) { return fail("native publisher exception"); }
}
template<class F> const char* abi_json(F body) noexcept {
  try { return body(); }
  catch (const std::exception& error) { fail(std::string("native publisher exception: ") + error.what()); return nullptr; }
  catch (...) { fail("native publisher exception"); return nullptr; }
}

std::string status_message(const char* what, int rc, uint32_t status) {
  char buffer[192];
  snprintf(buffer, sizeof(buffer), "%s: syscall=%d errno=%d (%s) rmStatus=0x%x",
           what, rc, errno, strerror(errno), status);
  return buffer;
}

bool is_uvm_fd(int fd) {
  char link[64], target[128];
  snprintf(link, sizeof(link), "/proc/self/fd/%d", fd);
  ssize_t size = readlink(link, target, sizeof(target) - 1);
  if (size < 0) return false;
  target[size] = 0;
  return strcmp(target, "/dev/nvidia-uvm") == 0;
}

struct Allocation {
  NvHandle client, parent, object;
  NvU32 cls;
};
struct ContextObservation {
  int ctl_fd = -1, uvm_fd = -1;
  NvHandle client = 0, vaspace = 0;
  NvProcessorUuid uuid = {};
};
struct Observations {
  std::mutex lock;
  std::vector<Allocation> objects;
  std::vector<ContextObservation> contexts;
  uint64_t allocations_seen = 0, registrations_seen = 0;
};
Observations& observations() { static Observations value; return value; }

void observe_ioctl(int fd, unsigned long request, void* arg) {
  if (!arg || observing) return;
  observing = true;
  auto& state = observations();
  if (_IOC_TYPE(request) == 'F' && _IOC_NR(request) == NV_ESC_RM_ALLOC) {
    Allocation item = {};
    NvU32 status = ~0u;
    if (_IOC_SIZE(request) == sizeof(NVOS64_PARAMETERS)) {
      const auto& p = *static_cast<const NVOS64_PARAMETERS*>(arg);
      item = {p.hRoot, p.hObjectParent, p.hObjectNew, p.hClass}; status = p.status;
    } else if (_IOC_SIZE(request) == sizeof(NVOS21_PARAMETERS)) {
      const auto& p = *static_cast<const NVOS21_PARAMETERS*>(arg);
      item = {p.hRoot, p.hObjectParent, p.hObjectNew, p.hClass}; status = p.status;
    }
    if (status == 0) {
      std::lock_guard<std::mutex> guard(state.lock);
      state.objects.push_back(item);
      state.allocations_seen++;
    }
  } else if (request == UVM_REGISTER_GPU_VASPACE && is_uvm_fd(fd)) {
    const auto& p = *static_cast<const UVM_REGISTER_GPU_VASPACE_PARAMS*>(arg);
    if (p.rmStatus == 0) {
      std::lock_guard<std::mutex> guard(state.lock);
      state.contexts.push_back({p.rmCtrlFd, fd, p.hClient, p.hVaSpace, p.gpuUuid});
      state.registrations_seen++;
    }
  } else if (_IOC_TYPE(request) == 'F' && _IOC_NR(request) == NV_ESC_RM_FREE &&
             _IOC_SIZE(request) == sizeof(NVOS00_PARAMETERS)) {
    const auto& p = *static_cast<const NVOS00_PARAMETERS*>(arg);
    if (p.status == 0) {
      std::lock_guard<std::mutex> guard(state.lock);
      for (auto& object : state.objects)
        if (object.client == p.hRoot && object.object == p.hObjectOld) object.object = 0;
      for (auto& context : state.contexts)
        if (context.client == p.hRoot && (context.vaspace == p.hObjectOld ||
                                        context.client == p.hObjectOld)) context.vaspace = 0;
    }
  }
  observing = false;
}

int raw_ioctl(int fd, unsigned long request, void* arg) {
  return static_cast<int>(syscall(SYS_ioctl, fd, request, arg));
}

template<class T> int rm_control(int fd, NvHandle client, NvHandle object,
                                NvU32 cmd, T* params, const char* label) {
  NVOS54_PARAMETERS p = {};
  p.hClient = client; p.hObject = object; p.cmd = cmd;
  p.params = reinterpret_cast<NvP64>(params); p.paramsSize = sizeof(T);
  int rc = raw_ioctl(fd, _IOWR('F', NV_ESC_RM_CONTROL, NVOS54_PARAMETERS), &p);
  if (rc != 0 || p.status != 0) return fail(status_message(label, rc, p.status));
  return 0;
}

template<class T> NvHandle rm_alloc(int fd, NvHandle client, NvHandle parent,
                                  NvU32 cls, T* params, const char* label) {
  NVOS64_PARAMETERS p = {};
  p.hRoot = client; p.hObjectParent = parent; p.hClass = cls;
  p.pAllocParms = reinterpret_cast<NvP64>(params);
  p.paramsSize = sizeof(T);
  int rc = raw_ioctl(fd, _IOWR('F', NV_ESC_RM_ALLOC, NVOS64_PARAMETERS), &p);
  if (rc != 0 || p.status != 0) { fail(status_message(label, rc, p.status)); return 0; }
  return p.hObjectNew;
}

int rm_free(int fd, NvHandle client, NvHandle parent, NvHandle object) {
  if (!object) return 0;
  NVOS00_PARAMETERS p = {};
  p.hRoot = client; p.hObjectParent = parent; p.hObjectOld = object;
  int rc = raw_ioctl(fd, _IOWR('F', NV_ESC_RM_FREE, NVOS00_PARAMETERS), &p);
  if (rc != 0 || p.status != 0) return fail(status_message("RM_FREE", rc, p.status));
  return 0;
}

struct Queue {
  std::mutex lock;
  int device = -1, ctl_fd = -1, uvm_fd = -1;
  CUcontext primary = nullptr;
  ContextObservation context;
  NvHandle device_handle = 0, subdevice = 0, control_memory = 0, usermode = 0;
  NvHandle tsg = 0, channel = 0, ce = 0;
  NvU32 engine_type = 0, token = 0;
  void* control_cpu = nullptr;
  void* channel_reserve = nullptr;
  void* mmio_cpu = nullptr;
  uint64_t control_gpu = 0;
  bool control_external_range = false, registered = false, scheduled = false;
  bool destroying = false;
  volatile uint32_t* ring = nullptr;
  volatile uint32_t* gpget = nullptr;
  volatile uint32_t* gpput = nullptr;
  volatile uint32_t* doorbell = nullptr;
  uint32_t put = 0;
  uint64_t publications = 0, published_dwords = 0, doorbells = 0;
};

struct QueueRegistry {
  std::mutex lock;
  std::unordered_map<uint64_t, std::shared_ptr<Queue>> queues;
  uint64_t next = 1;
};
QueueRegistry& queues() { static QueueRegistry value; return value; }
std::shared_ptr<Queue> find_queue(uint64_t handle) {
  auto& registry = queues();
  std::lock_guard<std::mutex> guard(registry.lock);
  auto found = registry.queues.find(handle);
  return found == registry.queues.end() ? nullptr : found->second;
}

void* rm_map(Queue& q, NvHandle memory, NvHandle parent, uint64_t size,
             NvU32 flags, const char* label) {
  char path[64]; snprintf(path, sizeof(path), "/dev/nvidia%d", q.device);
  int map_fd = open(path, O_RDWR | O_CLOEXEC);
  if (map_fd < 0) { fail(std::string("open ") + path + ": " + strerror(errno)); return nullptr; }
  nv_ioctl_nvos33_parameters_with_fd p = {};
  p.params.hClient = q.context.client; p.params.hDevice = parent;
  p.params.hMemory = memory; p.params.length = size; p.params.flags = flags;
  p.fd = map_fd;
  int rc = raw_ioctl(q.ctl_fd, _IOWR('F', NV_ESC_RM_MAP_MEMORY,
                                    nv_ioctl_nvos33_parameters_with_fd), &p);
  if (rc != 0 || p.params.status != 0) {
    close(map_fd); fail(status_message(label, rc, p.params.status)); return nullptr;
  }
  void* cpu = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, map_fd, 0);
  int error = errno;
  close(map_fd);
  if (cpu == MAP_FAILED) { errno = error; fail(std::string(label) + " mmap: " + strerror(errno)); return nullptr; }
  return cpu;
}

int map_control_into_uvm(Queue& q) {
  // The CPU BAR1 alias is a fresh mmap owned by this provider. Its VA does not
  // overlap a CUDA allocation and serves as the GPU VA of our external range.
  q.control_gpu = reinterpret_cast<uint64_t>(q.control_cpu);
  UVM_CREATE_EXTERNAL_RANGE_PARAMS create = {};
  create.base = q.control_gpu; create.length = kControlBytes;
  int rc = raw_ioctl(q.uvm_fd, UVM_CREATE_EXTERNAL_RANGE, &create);
  if (rc != 0 || create.rmStatus != 0)
    return fail(status_message("UVM_CREATE_EXTERNAL_RANGE(control)", rc, create.rmStatus));
  q.control_external_range = true;
  auto p = std::make_unique<UVM_MAP_EXTERNAL_ALLOCATION_PARAMS>();
  memset(p.get(), 0, sizeof(*p));
  p->base = q.control_gpu; p->length = kControlBytes;
  p->gpuAttributesCount = 1; p->rmCtrlFd = q.ctl_fd;
  p->hClient = q.context.client; p->hMemory = q.control_memory;
  p->perGpuAttributes[0].gpuUuid = q.context.uuid;
  p->perGpuAttributes[0].gpuMappingType = UvmGpuMappingTypeReadWriteAtomic;
  rc = raw_ioctl(q.uvm_fd, UVM_MAP_EXTERNAL_ALLOCATION, p.get());
  if (rc != 0 || p->rmStatus != 0)
    return fail(status_message("UVM_MAP_EXTERNAL_ALLOCATION(control)", rc, p->rmStatus));
  return 0;
}

struct CleanupOperations {
  int unschedule(Queue& q) {
    NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS p = {}; p.bEnable = 0;
    return rm_control(q.ctl_fd, q.context.client, q.channel,
                      NVA06F_CTRL_CMD_GPFIFO_SCHEDULE, &p, "unschedule owned CE");
  }
  int unregister_channel(Queue& q) {
    UVM_UNREGISTER_CHANNEL_PARAMS p = {};
    p.hClient = q.context.client; p.hChannel = q.channel;
    int rc = raw_ioctl(q.uvm_fd, UVM_UNREGISTER_CHANNEL, &p);
    if (rc != 0 || p.rmStatus != 0)
      return fail(status_message("UVM_UNREGISTER_CHANNEL(owned)", rc, p.rmStatus));
    return 0;
  }
  int free_ce(Queue& q) { return rm_free(q.ctl_fd, q.context.client, q.channel, q.ce); }
  int free_channel(Queue& q) { return rm_free(q.ctl_fd, q.context.client, q.tsg, q.channel); }
  int free_group(Queue& q) { return rm_free(q.ctl_fd, q.context.client, q.device_handle, q.tsg); }
  int free_control_range(Queue& q) {
    UVM_FREE_PARAMS p = {}; p.base = q.control_gpu;
    int rc = raw_ioctl(q.uvm_fd, UVM_FREE, &p);
    if (rc != 0 || p.rmStatus != 0)
      return fail(status_message("UVM_FREE(owned control range)", rc, p.rmStatus));
    return 0;
  }
  int unmap(void* pointer, size_t bytes, const char* label) {
    if (munmap(pointer, bytes) != 0) return fail(std::string(label) + ": " + strerror(errno));
    return 0;
  }
  int unmap_control_cpu(Queue& q) { return unmap(q.control_cpu, kControlBytes, "munmap owned control"); }
  int unmap_mmio_cpu(Queue& q) { return unmap(q.mmio_cpu, kMmioBytes, "munmap owned MMIO"); }
  int unmap_channel_reserve(Queue& q) { return unmap(q.channel_reserve, kChannelReserveBytes, "munmap channel reserve"); }
  int free_usermode(Queue& q) { return rm_free(q.ctl_fd, q.context.client, q.subdevice, q.usermode); }
  int free_control_memory(Queue& q) { return rm_free(q.ctl_fd, q.context.client, q.device_handle, q.control_memory); }
  int release_primary(Queue& q) {
    CUresult rc = cuDevicePrimaryCtxRelease(q.device);
    if (rc != CUDA_SUCCESS) {
      const char* message = nullptr; cuGetErrorString(rc, &message);
      return fail(std::string("release retained CUDA primary context: ") + (message ? message : "CUDA error"));
    }
    return 0;
  }
  int close_fd(int fd) {
    // Linux has already released the descriptor when close reports EINTR.
    // The lifecycle helper consumes its number before this callback so even
    // other reported errors cannot retry a descriptor reused by another thread.
    if (close(fd) != 0 && errno != EINTR)
      return fail(std::string("close consumed duplicate fd: ") + strerror(errno));
    return 0;
  }
};

int cleanup(Queue& q) {
  CleanupOperations ops;
  return xm_hopper::cleanup_owned_queue(q, ops);
}

int create_queue(Queue& q, int device) {
  std::ifstream version("/proc/driver/nvidia/version");
  std::ostringstream version_string; version_string << version.rdbuf();
  if (version_string.str().find("595.99.02") == std::string::npos)
    return fail("native publisher requires driver 595.99.02 and its pinned headers");
  q.device = device;
  CUcontext current = nullptr;
  CUdevice current_device = -1;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current ||
      cuCtxGetDevice(&current_device) != CUDA_SUCCESS || current_device != device)
    return fail("initialize the requested CUDA primary context after LD_PRELOAD before create");
  CUcontext primary = nullptr;
  if (cuDevicePrimaryCtxRetain(&primary, device) != CUDA_SUCCESS)
    return fail("cuDevicePrimaryCtxRetain failed");
  if (primary != current) {
    cuDevicePrimaryCtxRelease(device);
    return fail("native publisher currently requires the current primary CUDA context");
  }
  q.primary = primary;
  int major = 0, minor = 0;
  cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
  cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device);
  if (major != 9 || minor != 0) return fail("native publisher requires Hopper SM90");
  CUuuid uuid;
  if (cuDeviceGetUuid(&uuid, device) != CUDA_SUCCESS) return fail("cuDeviceGetUuid failed");
  {
    auto& state = observations();
    std::lock_guard<std::mutex> guard(state.lock);
    for (auto it = state.contexts.rbegin(); it != state.contexts.rend(); ++it) {
      if (it->vaspace && memcmp(uuid.bytes, it->uuid.uuid, sizeof(uuid.bytes)) == 0) {
        if (q.context.vaspace && (q.context.vaspace != it->vaspace || q.context.client != it->client))
          return fail("multiple active observed VASpaces for this GPU; refusing ambiguous ownership");
        q.context = *it;
      }
    }
    for (auto it = state.objects.rbegin(); it != state.objects.rend(); ++it) {
      if (it->client == q.context.client && it->object == q.context.vaspace && it->cls == FERMI_VASPACE_A)
        q.device_handle = it->parent;
    }
    for (auto it = state.objects.rbegin(); it != state.objects.rend(); ++it) {
      if (it->client == q.context.client && it->parent == q.device_handle && it->cls == NV20_SUBDEVICE_0) {
        q.subdevice = it->object; break;
      }
    }
  }
  if (!q.context.vaspace || !q.device_handle || !q.subdevice)
    return fail("observer did not capture CUDA RM VASpace/device/subdevice; use LD_PRELOAD before cuInit");
  q.ctl_fd = fcntl(q.context.ctl_fd, F_DUPFD_CLOEXEC, 3);
  q.uvm_fd = fcntl(q.context.uvm_fd, F_DUPFD_CLOEXEC, 3);
  if (q.ctl_fd < 0 || q.uvm_fd < 0) return fail("duplicating observed CUDA RM/UVM fds failed");

  NV0080_CTRL_GPU_GET_CLASSLIST_V2_PARAMS classlist = {};
  if (rm_control(q.ctl_fd, q.context.client, q.device_handle,
                 NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2, &classlist, "GPU_GET_CLASSLIST_V2") != 0) return -1;
  for (NvU32 required : {NvU32(HOPPER_CHANNEL_GPFIFO_A), NvU32(HOPPER_DMA_COPY_A), NvU32(HOPPER_USERMODE_A)}) {
    bool found = false;
    for (NvU32 i = 0; i < classlist.numClasses && i < NV0080_CTRL_GPU_CLASSLIST_MAX_SIZE; ++i)
      found |= classlist.classList[i] == required;
    if (!found) return fail("required Hopper native class not exposed by this GPU/driver");
  }
  NV2080_CTRL_CE_GET_ALL_CAPS_PARAMS caps = {};
  if (rm_control(q.ctl_fd, q.context.client, q.subdevice,
                 NV2080_CTRL_CMD_CE_GET_ALL_CAPS, &caps, "CE_GET_ALL_CAPS") != 0) return -1;
  bool engine_found = false;
  for (NvU32 lce = 0; lce < NV2080_CTRL_MAX_CES; ++lce) {
    if (((caps.present >> lce) & 1) &&
        !NV2080_CTRL_CE_GET_CAP(caps.capsTbl[lce], NV2080_CTRL_CE_CAPS_CE_GRCE) &&
        NV2080_CTRL_CE_GET_CAP(caps.capsTbl[lce], NV2080_CTRL_CE_CAPS_CE_SYSMEM)) {
      q.engine_type = NV2080_ENGINE_TYPE_COPY(lce); engine_found = true; break;
    }
  }
  if (!engine_found) return fail("no sysmem-capable independent CE runlist exposed");
  NV_MEMORY_ALLOCATION_PARAMS memory = {};
  memory.owner = q.context.client; memory.type = NVOS32_TYPE_IMAGE;
  memory.flags = NVOS32_ALLOC_FLAGS_IGNORE_BANK_PLACEMENT | NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED |
      NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE | NVOS32_ALLOC_FLAGS_MEMORY_HANDLE_PROVIDED |
      NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM;
  memory.attr = DRF_DEF(OS32, _ATTR, _LOCATION, _VIDMEM) |
      DRF_DEF(OS32, _ATTR, _PHYSICALITY, _ALLOW_NONCONTIGUOUS);
  memory.size = kControlBytes; memory.alignment = 4096;
  q.control_memory = rm_alloc(q.ctl_fd, q.context.client, q.device_handle,
                             NV01_MEMORY_LOCAL_USER, &memory, "allocate owned ring/USERD");
  if (!q.control_memory) return -1;
  q.control_cpu = rm_map(q, q.control_memory, q.device_handle, kControlBytes,
      DRF_DEF(OS33, _FLAGS, _CACHING_TYPE, _WRITECOMBINED), "map owned ring/USERD");
  if (!q.control_cpu || map_control_into_uvm(q) != 0) return -1;
  memset(q.control_cpu, 0, kControlBytes);
  asm volatile("sfence" ::: "memory");
  q.ring = static_cast<volatile uint32_t*>(q.control_cpu);
  q.gpget = reinterpret_cast<volatile uint32_t*>(static_cast<char*>(q.control_cpu) + kUserdOffset + 0x88);
  q.gpput = reinterpret_cast<volatile uint32_t*>(static_cast<char*>(q.control_cpu) + kUserdOffset + 0x8c);
  NV_HOPPER_USERMODE_A_PARAMS usermode_params = {};
  usermode_params.bBar1Mapping = 1;
  q.usermode = rm_alloc(q.ctl_fd, q.context.client, q.subdevice,
                       HOPPER_USERMODE_A, &usermode_params, "allocate owned usermode mapping");
  if (!q.usermode) return -1;
  q.mmio_cpu = rm_map(q, q.usermode, q.subdevice, kMmioBytes, 0, "map owned doorbell");
  if (!q.mmio_cpu) return -1;
  q.doorbell = reinterpret_cast<volatile uint32_t*>(static_cast<char*>(q.mmio_cpu) + 0x90);
  NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS group = {};
  group.engineType = q.engine_type; group.hVASpace = q.context.vaspace;
  q.tsg = rm_alloc(q.ctl_fd, q.context.client, q.device_handle,
                  KEPLER_CHANNEL_GROUP_A, &group, "allocate owned CE TSG on CUDA VASpace");
  if (!q.tsg) return -1;
  NV_CHANNEL_ALLOC_PARAMS channel = {};
  channel.gpFifoOffset = q.control_gpu; channel.gpFifoEntries = kEntries;
  channel.engineType = q.engine_type;
  channel.hUserdMemory[0] = q.control_memory; channel.userdOffset[0] = kUserdOffset;
  q.channel = rm_alloc(q.ctl_fd, q.context.client, q.tsg,
                      HOPPER_CHANNEL_GPFIFO_A, &channel, "allocate owned CE channel");
  if (!q.channel) return -1;
  NVB0B5_ALLOCATION_PARAMETERS ce_params = {};
  ce_params.version = NVB0B5_ALLOCATION_PARAMETERS_VERSION_1;
  ce_params.engineType = q.engine_type;
  q.ce = rm_alloc(q.ctl_fd, q.context.client, q.channel,
                 HOPPER_DMA_COPY_A, &ce_params, "bind owned CE object");
  if (!q.ce) return -1;
  NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS token = {};
  if (rm_control(q.ctl_fd, q.context.client, q.channel,
                 NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN, &token, "owned work-submit token") != 0) return -1;
  q.token = token.workSubmitToken;
  q.channel_reserve = mmap(nullptr, kChannelReserveBytes, PROT_NONE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (q.channel_reserve == MAP_FAILED) { q.channel_reserve = nullptr; return fail("mmap owned channel VA reserve failed"); }
  UVM_REGISTER_CHANNEL_PARAMS registration = {};
  registration.gpuUuid = q.context.uuid; registration.rmCtrlFd = q.ctl_fd;
  registration.hClient = q.context.client; registration.hChannel = q.channel;
  registration.base = reinterpret_cast<uint64_t>(q.channel_reserve);
  registration.length = kChannelReserveBytes;
  int rc = raw_ioctl(q.uvm_fd, UVM_REGISTER_CHANNEL, &registration);
  if (rc != 0 || registration.rmStatus != 0)
    return fail(status_message("UVM_REGISTER_CHANNEL(owned CE)", rc, registration.rmStatus));
  q.registered = true;
  NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS schedule = {}; schedule.bEnable = 1;
  if (rm_control(q.ctl_fd, q.context.client, q.channel,
                 NVA06F_CTRL_CMD_GPFIFO_SCHEDULE, &schedule, "schedule owned CE") != 0) return -1;
  q.scheduled = true;
  return 0;
}
}  // namespace

// The x86_64 ABI shim forwards the original three argument registers verbatim.
// Reading va_arg would be undefined for ioctl requests such as FIOCLEX that
// legitimately have no third C argument. The kernel already knows when the
// opaque third register must be ignored, so this path makes no such inference.
#if !defined(__linux__) || !defined(__x86_64__)
#error "the pinned native publisher requires Linux x86_64"
#endif
asm(".text\n"
    ".global ioctl\n"
    ".type ioctl,@function\n"
    "ioctl:\n"
    "jmp xm_hopper_ioctl_dispatch\n"
    ".size ioctl,.-ioctl\n");

extern "C" int xm_hopper_ioctl_dispatch(int fd, unsigned long request,
                                         unsigned long argument_bits) noexcept {
  void* argument = reinterpret_cast<void*>(argument_bits);
  int result = raw_ioctl(fd, request, argument);
  int saved_errno = errno;
  if (result == 0) {
    try { observe_ioctl(fd, request, argument); } catch (...) { observing = false; }
  }
  errno = saved_errno;
  return result;
}

extern "C" int xm_hopper_create(int device, uint64_t* handle) {
  return abi_status([&]() -> int {
  last_error.clear();
  if (!handle || device < 0) return fail("invalid create arguments");
  *handle = 0;
  auto queue = std::make_shared<Queue>();
  int result = 0;
  try { result = create_queue(*queue, device); }
  catch (const std::exception& error) { result = fail(error.what()); }
  if (result != 0) {
    const std::string initialization_error = last_error;
    if (cleanup(*queue) == 0) { last_error = initialization_error; return -1; }
    const std::string cleanup_error = last_error;
    auto& retained = queues();
    std::lock_guard<std::mutex> guard(retained.lock);
    const uint64_t id = retained.next++;
    retained.queues.emplace(id, queue); *handle = id;
    last_error = initialization_error + "; cleanup retained owner for retry: " + cleanup_error;
    return -1;
  }
  auto& registry = queues();
  std::lock_guard<std::mutex> guard(registry.lock);
  uint64_t id = registry.next++;
  registry.queues.emplace(id, queue); *handle = id;
  return 0;
  });
}

extern "C" int xm_hopper_publish(uint64_t handle, uint64_t command_gpu_ptr, uint32_t dwords) {
  return abi_status([&]() -> int {
  auto q = find_queue(handle);
  if (!q) return fail("unknown native queue handle");
  if (!command_gpu_ptr || (command_gpu_ptr & 3) || (command_gpu_ptr >> 57) ||
      !dwords || dwords >= (1u << 21)) return fail("invalid native command pointer/length");
  std::lock_guard<std::mutex> guard(q->lock);
  if (q->destroying || !q->scheduled || !q->ring || !q->gpget || !q->gpput || !q->doorbell)
    return fail("native queue has been closed");
  // A complete native command buffer has already passed the GPU producer's
  // system-scope release. One publication adds exactly two GP entries.
  uint32_t get = *q->gpget;
  if (get >= kEntries) return fail("owned GPGet out of bounds");
  uint32_t used = (q->put - get) & (kEntries - 1);
  if (kEntries - used - 1 < 2) return fail("owned GPFIFO is full; retry after completion");
  uint32_t ext = q->put;
  uint32_t normal = (q->put + 1) & (kEntries - 1);
  q->ring[ext * 2] = static_cast<uint32_t>((command_gpu_ptr >> 40) & 0x1ffff) << 8;
  q->ring[ext * 2 + 1] = 0x04;  // SET_PB_SEGMENT_EXTENDED_BASE
  q->ring[normal * 2] = static_cast<uint32_t>(command_gpu_ptr) & 0xfffffffc;
  q->ring[normal * 2 + 1] = (dwords << 10) | static_cast<uint32_t>((command_gpu_ptr >> 32) & 0xff);
  asm volatile("sfence" ::: "memory");
  q->put = (q->put + 2) & (kEntries - 1);
  *q->gpput = q->put;
  asm volatile("sfence" ::: "memory");
  *q->doorbell = q->token;
  asm volatile("sfence" ::: "memory");
  q->publications++; q->published_dwords += dwords; q->doorbells++;
  return 0;
  });
}

extern "C" int xm_hopper_destroy(uint64_t handle) {
  return abi_status([&]() -> int {
  auto& registry = queues();
  std::shared_ptr<Queue> q;
  {
    std::lock_guard<std::mutex> guard(registry.lock);
    auto found = registry.queues.find(handle);
    if (found == registry.queues.end()) return fail("unknown native queue handle");
    q = found->second;
  }
  std::lock_guard<std::mutex> guard(q->lock);
  CleanupOperations ops;
  return xm_hopper::destroy_owned_queue(*q, ops, [&] {
    std::lock_guard<std::mutex> registry_guard(registry.lock);
    auto found = registry.queues.find(handle);
    if (found != registry.queues.end() && found->second == q) registry.queues.erase(found);
  });
  });
}

extern "C" const char* xm_hopper_last_error() { return last_error.c_str(); }

extern "C" int xm_hopper_statistics(uint64_t handle, uint64_t* five_counters) {
  return abi_status([&]() -> int {
  auto q = find_queue(handle);
  if (!q || !five_counters) return fail("invalid native queue statistics arguments");
  std::lock_guard<std::mutex> guard(q->lock);
  five_counters[0] = q->control_memory ? kControlBytes : 0;
  five_counters[1] = 0;
  five_counters[2] = q->mmio_cpu ? kMmioBytes : 0;
  five_counters[3] = q->publications;
  five_counters[4] = q->doorbells;
  return 0;
  });
}

extern "C" const char* xm_hopper_metadata(uint64_t handle) {
  return abi_json([&]() -> const char* {
  auto q = find_queue(handle);
  if (!q) { fail("unknown native queue handle"); return nullptr; }
  std::lock_guard<std::mutex> guard(q->lock);
  std::ostringstream out;
  out << "{\"driver\":\"595.99.02\",\"driver_source_revision\":\"" << kDriverRevision
      << "\",\"context_source\":\"ioctl_observer_primary_cuda_vaspace\","
      << "\"cuda_owned_queue_writes\":0,\"cpu_transfer_interpretations\":0,"
      << "\"explicit_rm_hbm_bytes\":" << (q->control_memory ? kControlBytes : 0) << ",\"explicit_rm_host_bytes\":0,"
      << "\"mmio_mapping_bytes\":" << (q->mmio_cpu ? kMmioBytes : 0)
      << ",\"cpu_bar1_mapping_bytes\":" << (q->control_cpu ? kControlBytes : 0)
      << ",\"channel_va_reservation_bytes\":" << (q->channel_reserve ? kChannelReserveBytes : 0)
      << ",\"rm_owned_objects\":" << (!!q->control_memory + !!q->usermode + !!q->tsg + !!q->channel + !!q->ce)
      << ",\"closing\":" << (q->destroying ? "true" : "false") << ",\"gpfifo_entries\":" << kEntries
      << ",\"engine_type\":" << q->engine_type << ",\"publications\":" << q->publications
      << ",\"native_doorbell_writes\":" << q->doorbells
      << ",\"gpfifo_entries_per_publication\":2,\"published_dwords\":" << q->published_dwords
      << ",\"control_gpu_va\":" << q->control_gpu << ",\"work_submit_token\":" << q->token << "}";
  json_output = out.str(); return json_output.c_str();
  });
}

extern "C" const char* xm_hopper_observer_metadata() {
  return abi_json([&]() -> const char* {
  auto& state = observations();
  std::lock_guard<std::mutex> guard(state.lock);
  std::ostringstream out;
  out << "{\"rm_allocations_observed\":" << state.allocations_seen
      << ",\"uvm_vaspace_registrations_observed\":" << state.registrations_seen
      << ",\"contexts\":[";
  bool first = true;
  for (const auto& context : state.contexts) {
    if (!context.vaspace) continue;
    if (!first) out << ',';
    first = false;
    out << "{\"rm_client\":" << context.client << ",\"vaspace\":" << context.vaspace
        << ",\"rm_fd\":" << context.ctl_fd << ",\"uvm_fd\":" << context.uvm_fd << "}";
  }
  out << "]}"; json_output = out.str(); return json_output.c_str();
  });
}
