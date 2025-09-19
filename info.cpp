#include <iostream>
#include <hip/hip_runtime.h>

int main() {
    int deviceCount = 0;
    hipGetDeviceCount(&deviceCount);

    if (deviceCount == 0) {
        std::cerr << "No HIP devices found." << std::endl;
        return -1;
    }

    hipDeviceProp_t props;
    hipGetDeviceProperties(&props, 0); // 获取设备 0 的属性

    std::cout << "Device Name: " << props.name << std::endl;
    std::cout << "Max Shared Memory Per Block: " << props.maxSharedMemoryPerMultiProcessor << " bytes" << std::endl;
    
    // 还有一个相关的属性：
    std::cout << "Max Shared Memory Per Multiprocessor: " << props.maxSharedMemoryPerMultiProcessor << " bytes" << std::endl;

    return 0;
}

