#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <new>
#include <span>

namespace optforge {

template <std::floating_point T>
class HostBuffer {
public:
    static constexpr std::size_t kAlignment = 64;

    HostBuffer() = default;

    explicit HostBuffer(std::size_t count) {
        if (count == 0) {
            return;
        }
        data_ = static_cast<T*>(::operator new(count * sizeof(T), 
        std::align_val_t{kAlignment}));
        size_ = count;

        std::fill_n(data_, size_, T{0});
    }

    ~HostBuffer() {
        if (data_ != nullptr) {
            ::operator delete(data_, std::align_val_t{kAlignment});
        }
    }

    HostBuffer(HostBuffer&& other) noexcept {
        data_ = other.data_;
        size_ = other.size_;
        other.data_ = nullptr;
        other.size_ = 0;
    }

    HostBuffer& operator=(HostBuffer&& other) noexcept {
        if (this == &other) {
            return *this;
        }
        if (data_ != nullptr) {
            ::operator delete(data_, std::align_val_t{kAlignment});
        }
        data_ = other.data_;
        size_ = other.size_;
        other.data_ = nullptr;
        other.size_ = 0;
        return *this;
    }

    HostBuffer(const HostBuffer&) = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;

    std::size_t size() const noexcept { return size_; }
    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }

    std::span<T> span() noexcept { return std::span<T>{data_, size_}; }
    std::span<const T> span() const noexcept { return std::span<const T>{data_, size_}; }

private:
    T* data_ = nullptr;
    std::size_t size_ = 0;
};
}