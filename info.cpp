#include <hip/hip_runtime.h>
#include <iostream>

int main() {
    int device;
    hipGetDevice(&device);  // 获取当前设备 ID

    hipDeviceProp_t prop;
    hipGetDeviceProperties(&prop, device);

    std::cout << "Device name: " << prop.name << std::endl;
    std::cout << "MultiProcessorCount (SM 数量): " << prop.multiProcessorCount << std::endl;
    std::cout << "Shared Memory per block: " << prop.sharedMemPerBlock << " bytes" << std::endl;
    std::cout << "Warp size: " << prop.warpSize << std::endl;
    std::cout << "Max threads per block: " << prop.maxThreadsPerBlock << std::endl;
    std::cout << "Max threads dim: " 
              << prop.maxThreadsDim[0] << " x " 
              << prop.maxThreadsDim[1] << " x " 
              << prop.maxThreadsDim[2] << std::endl;
    std::cout << "L2 cache size: " << prop.l2CacheSize << " bytes" << std::endl;

    return 0;
}
