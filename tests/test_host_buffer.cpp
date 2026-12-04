#include <optforge/host_buffer.hpp>

#include <cstdint>
#include <iostream>
#include <type_traits>

namespace {

using optforge::HostBuffer;

bool check(bool passed, const char* message) {
    if (!passed) {
        std::cerr << message << '\n';
    }
    return passed;
}

static_assert(!std::is_copy_constructible_v<HostBuffer<float>>);
static_assert(!std::is_copy_assignable_v<HostBuffer<float>>);
static_assert(!std::is_copy_constructible_v<HostBuffer<double>>);
static_assert(!std::is_copy_assignable_v<HostBuffer<double>>);

template <typename T>
bool test_basic_buffer() {
    const HostBuffer<T> empty_default;
    if (!check(empty_default.size() == 0 && empty_default.data() == nullptr &&
                   empty_default.span().empty(),
               "Default-constructed HostBuffer should be empty")) {
        return false;
    }

    const HostBuffer<T> empty_zero(0);
    if (!check(empty_zero.size() == 0 && empty_zero.data() == nullptr &&
                   empty_zero.span().empty(),
               "Zero-sized HostBuffer should not allocate")) {
        return false;
    }

    constexpr std::size_t count = 17;
    HostBuffer<T> buffer(count);
    if (!check(buffer.size() == count && buffer.data() != nullptr,
               "Allocated HostBuffer should have expected size and non-null data")) {
        return false;
    }

    const auto address = reinterpret_cast<std::uintptr_t>(buffer.data());
    if (!check(address % HostBuffer<T>::kAlignment == 0,
               "HostBuffer memory must be 64-byte aligned")) {
        return false;
    }

    for (T value : buffer.span()) {
        if (!check(value == T{0}, "HostBuffer elements should be zero-initialized")) {
            return false;
        }
    }

    auto writable = buffer.span();
    for (std::size_t i = 0; i < writable.size(); ++i) {
        writable[i] = static_cast<T>(i + 1);
    }

    const HostBuffer<T>& const_ref = buffer;
    auto readonly = const_ref.span();
    for (std::size_t i = 0; i < readonly.size(); ++i) {
        if (!check(readonly[i] == static_cast<T>(i + 1),
                   "Const span should observe values written via mutable span")) {
            return false;
        }
    }

    return true;
}

} // namespace

int main() {
    if (!test_basic_buffer<float>() || !test_basic_buffer<double>()) {
        return 1;
    }
    return 0;
}
