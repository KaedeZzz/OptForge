#include <optforge/cuda/device_buffer.hpp>
#include <optforge/host_buffer.hpp>

#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using optforge::HostBuffer;
using optforge::cuda::DeviceBuffer;

bool check(bool passed, const char* message) {
    if (!passed) {
        std::cerr << message << '\n';
    }
    return passed;
}

static_assert(!std::is_copy_constructible_v<DeviceBuffer<float>>);
static_assert(!std::is_copy_assignable_v<DeviceBuffer<float>>);
static_assert(std::is_nothrow_move_constructible_v<DeviceBuffer<float>>);
static_assert(std::is_nothrow_move_assignable_v<DeviceBuffer<float>>);

template <typename T>
bool test_device_buffer() {
    const DeviceBuffer<T> empty;
    if (!check(empty.size() == 0 && empty.data() == nullptr,
               "Default DeviceBuffer should be empty")) {
        return false;
    }

    constexpr std::size_t n = 1024;
    DeviceBuffer<T> d_buf(n);
    if (!check(d_buf.size() == n && d_buf.data() != nullptr,
               "Allocated DeviceBuffer should have valid pointer")) {
        return false;
    }

    // Verify zero-initialization via cudaMemset
    HostBuffer<T> h_check(n);
    for (T& v : h_check.span()) {
        v = static_cast<T>(42);
    }
    d_buf.copy_to_host(h_check.span());
    for (T v : h_check.span()) {
        if (!check(v == T{0}, "DeviceBuffer should be zero-initialized")) {
            return false;
        }
    }

    // Verify H2D -> D2H round-trip
    HostBuffer<T> h_src(n);
    for (std::size_t i = 0; i < n; ++i) {
        h_src.data()[i] = static_cast<T>(i) * static_cast<T>(0.5) - static_cast<T>(10);
    }
    d_buf.copy_from_host(h_src.span());

    const T* const original_ptr = d_buf.data();
    DeviceBuffer<T> moved(std::move(d_buf));
    if (!check(moved.data() == original_ptr && moved.size() == n,
               "Move construction should keep GPU pointer") ||
        !check(d_buf.data() == nullptr && d_buf.size() == 0,
               "Moved-from DeviceBuffer should be empty")) {
        return false;
    }

    HostBuffer<T> h_dst(n);
    moved.copy_to_host(h_dst.span());
    for (std::size_t i = 0; i < n; ++i) {
        if (!check(h_dst.data()[i] == h_src.data()[i],
                   "H2D -> D2H round-trip data mismatch")) {
            return false;
        }
    }

    // Size mismatch should throw
    std::vector<T> wrong_size(n / 2);
    bool threw = false;
    try {
        moved.copy_from_host(wrong_size);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    return check(threw, "Mismatched copy_from_host size should throw");
}

} // namespace

int main() {
    if (!test_device_buffer<float>() || !test_device_buffer<double>()) {
        return 1;
    }
    return 0;
}
