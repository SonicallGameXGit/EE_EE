#pragma once
#include <cstdint>

int32_t flipBytesInt32(const int32_t value) {
    return (value << 24) & 0xFF000000 |
           (value << 8)  & 0x00FF0000 |
           (value >> 8)  & 0x0000FF00 |
           (value >> 24) & 0x000000FF;
}