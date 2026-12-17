// Compares kernel performance with physical vs logical addressing on the
// Vulkan backend, and host/shared USM against device USM with logical
// addressing.
#include <sycl/sycl.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

template <class F> double time_ms(sycl::queue &q, int iters, F &&f) {
  f();
  q.wait();
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i)
    f();
  q.wait();
  auto end = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(end - start).count() /
         iters;
}

static double saxpy(sycl::queue &q, float *x, float *y, size_t n, int iters) {
  return time_ms(q, iters, [&] {
    q.parallel_for(sycl::range{n},
                   [=](sycl::id<1> i) { y[i] = 2.0f * x[i] + y[i]; });
  });
}

static double nbody(sycl::queue &q, sycl::float4 *pos, sycl::float4 *acc,
                    size_t n, int iters) {
  return time_ms(q, iters, [&] {
    q.parallel_for(sycl::range{n}, [=](sycl::id<1> i) {
      sycl::float4 p = pos[i];
      sycl::float4 a{0.0f};
      for (size_t j = 0; j < n; ++j) {
        sycl::float4 d = pos[j] - p;
        float r2 = d.x() * d.x() + d.y() * d.y() + d.z() * d.z() + 1e-3f;
        float inv = sycl::rsqrt(r2);
        a += d * (pos[j].w() * inv * inv * inv);
      }
      acc[i] = a;
    });
  });
}

int main() {
  sycl::queue q{sycl::property::queue::in_order{}};
  const char *mode = std::getenv("ACPP_VK_LOGICAL_ADDRESSING");
  bool logical = mode && std::string{mode} == "1";
  std::printf("device=%s mode=%s\n",
              q.get_device().get_info<sycl::info::device::name>().c_str(),
              logical ? "logical" : "physical");

  constexpr size_t n = 1 << 24;
  constexpr int iters = 20;
  {
    float *x = sycl::malloc_device<float>(n, q);
    float *y = sycl::malloc_device<float>(n, q);
    q.fill(x, 1.0f, n);
    q.fill(y, 2.0f, n);
    std::printf("saxpy_device_ms=%.3f\n", saxpy(q, x, y, n, iters));
    sycl::free(x, q);
    sycl::free(y, q);
  }

  constexpr size_t bodies = 16384;
  {
    auto *pos = sycl::malloc_device<sycl::float4>(bodies, q);
    auto *acc = sycl::malloc_device<sycl::float4>(bodies, q);
    q.fill(pos, sycl::float4{1.0f, 2.0f, 3.0f, 1.0f}, bodies);
    std::printf("nbody_device_ms=%.3f\n", nbody(q, pos, acc, bodies, 5));
    sycl::free(pos, q);
    sycl::free(acc, q);
  }

  if (logical) {
    for (auto kind : {sycl::usm::alloc::host, sycl::usm::alloc::shared}) {
      const char *name = kind == sycl::usm::alloc::host ? "host" : "shared";
      float *x = sycl::malloc<float>(n, q, kind);
      float *y = sycl::malloc<float>(n, q, kind);
      for (size_t i = 0; i < n; ++i) {
        x[i] = 1.0f;
        y[i] = 2.0f;
      }
      std::printf("saxpy_%s_ms=%.3f\n", name, saxpy(q, x, y, n, iters));
      sycl::free(x, q);
      sycl::free(y, q);
    }
  }
  return 0;
}
