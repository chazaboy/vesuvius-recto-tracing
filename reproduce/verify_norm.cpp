#include "transforms/cpu/normalization.hpp"
#include <iostream>
#include <vector>
#include <cstdio>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
int main() {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    vcr::transforms::Normalize op;
    op.mode = vcr::transforms::Normalization::Robust;
    const size_t dim = 17 * 128 * 128;
    std::vector<unsigned char> bytes(dim);
    std::vector<float> values(dim);
    while (std::cin.read(reinterpret_cast<char*>(bytes.data()),dim)) {
        std::copy(bytes.begin(),bytes.end(),values.begin());
        vcr::transforms::normalization_detail::normalize_order(values.data(),dim,op,nullptr);
        std::cout.write(reinterpret_cast<const char*>(values.data()),dim*sizeof(float));
    }
    return std::cin.gcount() ? 1 : 0;
}
