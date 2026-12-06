#pragma once

#include <cuda_runtime.h>

#include <concepts>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>

namespace optforge::cuda {

inline void cuda_check(cudaError_t err, const char* context) {
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string(context) + ": " + cudaGetErrorString(err)
        );
    }
}

template <std::floating_point T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;

    explicit DeviceBuffer(std::size_t count) {
        if (count == 0) {
            return;
        }
        const std::size_t bytes = count * sizeof(T);
        cuda_check(cudaMalloc(&data_, bytes), "cudaMalloc failed");
        cuda_check(cudaMemset(data_, 0, bytes), "cudaMemset failed");
        size_ = count;
    }

    ~DeviceBuffer() {
        if (data_ != nullptr) {
            cudaFree(data_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : data_(other.data_), size_(other.size_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this == &other) {
            return *this;
        }
        if (data_ != nullptr) {
            cudaFree(data_);
        }
        data_ = other.data_;
        size_ = other.size_;
        other.data_ = nullptr;
        other.size_ = 0;
        return *this;
    }

    void copy_from_host(std::span<const T> src) {
        if (src.size() != size_) {
            throw std::invalid_argument("Host source size must match DeviceBuffer size");
        }
        if (size_ == 0) {
            return;
        }
        cuda_check(cudaMemcpy(data_, src.data(), size_ * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpyHostToDevice failed");
    }

    void copy_to_host(std::span<T> dst) const {
        if (dst.size() != size_) {
            throw std::invalid_argument("Host destination size must match DeviceBuffer size");
        }
        if (size_ == 0) {
            return;
        }
        cuda_check(cudaMemcpy(dst.data(), data_, size_ * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpyDeviceToHost failed");
    }

    std::size_t size() const noexcept { return size_; }
    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }

private:
    T* data_ = nullptr;
    std::size_t size_ = 0;
};

} // namespace optforge::cuda