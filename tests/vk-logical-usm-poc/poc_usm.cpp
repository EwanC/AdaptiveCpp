// Proof of concept tests for host/shared USM on the Vulkan backend with
// logical addressing. Run with ACPP_VK_LOGICAL_ADDRESSING=1.
#include <sycl/sycl.hpp>

#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

static int failures = 0;

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

static void run(const char *name, const std::function<void()> &test) {
  int before = failures;
  std::printf("[ RUN  ] %s\n", name);
  try {
    test();
  } catch (sycl::exception &e) {
    std::printf("  FAIL exception: %s\n", e.what());
    ++failures;
  }
  std::printf("[ %s ] %s\n", failures == before ? " OK " : "FAIL", name);
}

struct Holder {
  float *in;
  float *out;
  int scale;
};

int main(int argc, char **argv) {
  sycl::queue q;
  std::string filter = argc > 1 ? argv[1] : "";
  auto selected = [&](const char *name) {
    return filter.empty() || std::string{name}.find(filter) != std::string::npos;
  };
  std::printf("Device: %s\n",
              q.get_device().get_info<sycl::info::device::name>().c_str());
  std::printf("usm_host_allocations=%d usm_shared_allocations=%d\n",
              q.get_device().has(sycl::aspect::usm_host_allocations),
              q.get_device().has(sycl::aspect::usm_shared_allocations));

  constexpr size_t n = 1024;

  if (selected("device_usm"))
  run("device_usm", [&] {
    float *a = sycl::malloc_device<float>(n, q);
    std::vector<float> h(n);
    q.parallel_for(sycl::range{n}, [=](sycl::id<1> i) { a[i] = i[0] * 2.0f; });
    q.memcpy(h.data(), a, n * sizeof(float)).wait();
    for (size_t i = 0; i < n; ++i)
      CHECK(h[i] == i * 2.0f);
    sycl::free(a, q);
  });

  if (selected("host_usm_vector_add"))
  run("host_usm_vector_add", [&] {
    float *a = sycl::malloc_host<float>(n, q);
    float *b = sycl::malloc_host<float>(n, q);
    float *c = sycl::malloc_host<float>(n, q);
    CHECK(sycl::get_pointer_type(a, q.get_context()) == sycl::usm::alloc::host);
    for (size_t i = 0; i < n; ++i) {
      a[i] = i;
      b[i] = 2.0f * i;
    }
    q.parallel_for(sycl::range{n}, [=](sycl::id<1> i) { c[i] = a[i] + b[i]; })
        .wait();
    for (size_t i = 0; i < n; ++i)
      CHECK(c[i] == 3.0f * i);
    sycl::free(a, q);
    sycl::free(b, q);
    sycl::free(c, q);
  });

  if (selected("shared_usm_roundtrip"))
  run("shared_usm_roundtrip", [&] {
    int *s = sycl::malloc_shared<int>(n, q);
    CHECK(sycl::get_pointer_type(s, q.get_context()) ==
          sycl::usm::alloc::shared);
    for (size_t i = 0; i < n; ++i)
      s[i] = i;
    q.parallel_for(sycl::range{n}, [=](sycl::id<1> i) { s[i] += 1; }).wait();
    for (size_t i = 0; i < n; ++i)
      CHECK(s[i] == static_cast<int>(i) + 1);
    // Host write between launches is seen by the next kernel
    for (size_t i = 0; i < n; ++i)
      s[i] = 7;
    q.parallel_for(sycl::range{n}, [=](sycl::id<1> i) { s[i] *= 3; }).wait();
    for (size_t i = 0; i < n; ++i)
      CHECK(s[i] == 21);
    sycl::free(s, q);
  });

  if (selected("interior_pointers"))
  run("interior_pointers", [&] {
    float *base = sycl::malloc_shared<float>(n, q);
    for (size_t k : {size_t{0}, size_t{1}, size_t{3}, size_t{17}, size_t{500}}) {
      std::fill(base, base + n, -1.0f);
      float *p = base + k;
      q.parallel_for(sycl::range{16}, [=](sycl::id<1> i) { p[i] = i[0]; })
          .wait();
      for (size_t i = 0; i < n; ++i) {
        float expected = (i >= k && i < k + 16) ? float(i - k) : -1.0f;
        CHECK(base[i] == expected);
      }
    }
    // Byte granular offsets with a char kernel
    char *bytes = sycl::malloc_shared<char>(64, q);
    std::memset(bytes, 0, 64);
    char *bp = bytes + 5;
    q.single_task([=] { bp[0] = 'x'; bp[2] = 'y'; }).wait();
    CHECK(bytes[5] == 'x' && bytes[7] == 'y' && bytes[4] == 0 && bytes[6] == 0);
    sycl::free(bytes, q);
    sycl::free(base, q);
  });

  if (selected("aliasing"))
  run("aliasing", [&] {
    // Two pointer arguments into the same allocation, a store through one is
    // read back through the other.
    int *data = sycl::malloc_shared<int>(16, q);
    int *out = sycl::malloc_shared<int>(4, q);
    for (int i = 0; i < 16; ++i)
      data[i] = 0;
    int *p = data;
    int *same = data;
    int *overlap = data + 1;
    q.single_task([=] {
       p[1] = 5;
       out[0] = same[1];
       out[1] = overlap[0];
       overlap[1] = 9;
       out[2] = p[2];
     }).wait();
    CHECK(out[0] == 5);
    CHECK(out[1] == 5);
    CHECK(out[2] == 9);
    sycl::free(data, q);
    sycl::free(out, q);
  });

  if (selected("aliasing_shift"))
  run("aliasing_shift", [&] {
    // In place shift through overlapping pointers: each iteration reads the
    // previous iteration's store. Reordering loads before stores, as allowed
    // if the arguments were assumed not to alias, gives a different result.
    constexpr int m = 64;
    int *data = sycl::malloc_shared<int>(m, q);
    for (int i = 0; i < m; ++i)
      data[i] = 0;
    int *src = data;
    int *dst = data + 1;
    q.single_task([=] {
       for (int i = 0; i < m - 1; ++i)
         dst[i] = src[i] + 1;
     }).wait();
    for (int i = 0; i < m; ++i)
      CHECK(data[i] == i);
    // Parallel version where work-items touch disjoint halves of one
    // allocation through different arguments.
    int *lo = data;
    int *hi = data + m / 2;
    q.parallel_for(sycl::range{m / 2}, [=](sycl::id<1> i) {
       hi[i] = lo[i] * 2;
     }).wait();
    for (int i = 0; i < m / 2; ++i)
      CHECK(data[m / 2 + i] == 2 * i);
    sycl::free(data, q);
  });

  if (selected("mixed_allocations"))
  run("mixed_allocations", [&] {
    float *d = sycl::malloc_device<float>(n, q);
    float *h = sycl::malloc_host<float>(n, q);
    float *s = sycl::malloc_shared<float>(n, q);
    for (size_t i = 0; i < n; ++i)
      h[i] = i;
    q.parallel_for(sycl::range{n}, [=](sycl::id<1> i) { d[i] = h[i] * 2.0f; });
    q.parallel_for(sycl::range{n}, [=](sycl::id<1> i) { s[i] = d[i] + h[i]; })
        .wait();
    for (size_t i = 0; i < n; ++i)
      CHECK(s[i] == 3.0f * i);
    sycl::free(d, q);
    sycl::free(h, q);
    sycl::free(s, q);
  });

  if (selected("struct_capture"))
  run("struct_capture", [&] {
    Holder hold{sycl::malloc_shared<float>(n, q), sycl::malloc_host<float>(n, q),
                3};
    for (size_t i = 0; i < n; ++i)
      hold.in[i] = i;
    q.parallel_for(sycl::range{n}, [=](sycl::id<1> i) {
       hold.out[i] = hold.in[i] * hold.scale;
     }).wait();
    for (size_t i = 0; i < n; ++i)
      CHECK(hold.out[i] == 3.0f * i);
    sycl::free(hold.in, q);
    sycl::free(hold.out, q);
  });

  if (selected("mixed_access_types"))
  run("mixed_access_types", [&] {
    // One pointer accessed as both float and int
    float *f = sycl::malloc_shared<float>(n, q);
    for (size_t i = 0; i < n; ++i)
      f[i] = 1.0f;
    q.parallel_for(sycl::range{n}, [=](sycl::id<1> i) {
       int *as_int = reinterpret_cast<int *>(f);
       if (i[0] % 2)
         as_int[i] = 42;
       else
         f[i] += 1.0f;
     }).wait();
    for (size_t i = 0; i < n; ++i) {
      if (i % 2) {
        int v;
        std::memcpy(&v, &f[i], sizeof(v));
        CHECK(v == 42);
      } else {
        CHECK(f[i] == 2.0f);
      }
    }
    sycl::free(f, q);
  });

  if (selected("memcpy_fill"))
  run("memcpy_fill", [&] {
    float *h = sycl::malloc_host<float>(n, q);
    float *d = sycl::malloc_device<float>(n, q);
    std::vector<float> v(n, 0.0f);
    q.fill(h, 4.0f, n).wait();
    for (size_t i = 0; i < n; ++i)
      CHECK(h[i] == 4.0f);
    q.memcpy(d, h, n * sizeof(float)).wait();
    q.memcpy(v.data(), d, n * sizeof(float)).wait();
    for (size_t i = 0; i < n; ++i)
      CHECK(v[i] == 4.0f);
    q.memset(h, 0, n * sizeof(float)).wait();
    for (size_t i = 0; i < n; ++i)
      CHECK(h[i] == 0.0f);
    sycl::free(h, q);
    sycl::free(d, q);
  });

  if (selected("pointer_chasing_rejected"))
  run("pointer_chasing_rejected", [&] {
    int **table = sycl::malloc_shared<int *>(1, q);
    int *target = sycl::malloc_shared<int>(1, q);
    *target = 0;
    *table = target;
    bool threw = false;
    sycl::queue eq{q.get_device(), [&](sycl::exception_list errors) {
                     for (auto &e : errors) {
                       try {
                         std::rethrow_exception(e);
                       } catch (sycl::exception &ex) {
                         threw = true;
                         std::printf("  expected error: %s\n", ex.what());
                       }
                     }
                   }};
    try {
      eq.single_task([=] { *table[0] = 1; });
      eq.wait_and_throw();
    } catch (sycl::exception &e) {
      threw = true;
      std::printf("  expected error: %s\n", e.what());
    }
    CHECK(threw);
    sycl::free(table, q);
    sycl::free(target, q);
  });

  std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
  return failures ? 1 : 0;
}
