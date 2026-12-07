#pragma once
#include <cstdio>
#include <vector>
#include <optional>
#include <filesystem>
#include <cstring>
#include <glm/gtc/random.hpp>
#include <raylib.h>

std::optional<std::vector<float>> augmentImage(
    const std::vector<float> &image,
    size_t width, size_t height
) {
    if (width == 0 || height == 0 || width > image.size() / height || width * height != image.size()) {
        printf("MNIST image dimensions do not match its pixel count\n");
    }

    constexpr float pi = 3.14159265358979323846f;
    const float angle = glm::linearRand(-15.0f, 15.0f) * pi / 180.0f;
    const float scaleX = glm::linearRand(0.9f, 1.1f);
    const float scaleY = glm::linearRand(0.9f, 1.1f);
    const float translateX = glm::linearRand(-2.0f, 2.0f);
    const float translateY = glm::linearRand(-2.0f, 2.0f);
    const float cosine = glm::cos(angle);
    const float sine = glm::sin(angle);
    const float centerX = (static_cast<float>(width) - 1.0f) * 0.5f;
    const float centerY = (static_cast<float>(height) - 1.0f) * 0.5f;
    std::vector<float> transformed(image.size(), 0.0f);

    for (size_t y = 0; y < height; y++) {
        for (size_t x = 0; x < width; x++) {
            const float offsetX = static_cast<float>(x) - centerX - translateX;
            const float offsetY = static_cast<float>(y) - centerY - translateY;
            const float sourceX = (cosine * offsetX + sine * offsetY) / scaleX + centerX;
            const float sourceY = (-sine * offsetX + cosine * offsetY) / scaleY + centerY;
            const long x0 = static_cast<long>(glm::floor(sourceX));
            const long y0 = static_cast<long>(glm::floor(sourceY));
            const float fractionX = sourceX - static_cast<float>(x0);
            const float fractionY = sourceY - static_cast<float>(y0);
            float value = 0.0f;

            for (long dy = 0; dy <= 1; dy++) {
                for (long dx = 0; dx <= 1; dx++) {
                    const long sampleX = x0 + dx;
                    const long sampleY = y0 + dy;
                    if (sampleX < 0 || sampleY < 0 ||
                        static_cast<size_t>(sampleX) >= width ||
                        static_cast<size_t>(sampleY) >= height) {
                        continue;
                    }

                    const float weightX = dx == 0 ? 1.0f - fractionX : fractionX;
                    const float weightY = dy == 0 ? 1.0f - fractionY : fractionY;
                    value += image[static_cast<size_t>(sampleY) * width + static_cast<size_t>(sampleX)] * weightX * weightY;
                }
            }

            transformed[y * width + x] = glm::clamp(value, 0.0f, 1.0f);
        }
    }

    return transformed;
}

struct GeneralImage {
    std::vector<float> data;
    uint32_t width;
    uint32_t height;

    size_t id(const size_t x, const size_t y, const size_t channel) const {
        return (y * width + x) * 3 + channel;
    }
    size_t repeatedId(int32_t x, int32_t y, const size_t channel) const {
        x %= static_cast<int32_t>(width);
        y %= static_cast<int32_t>(height);
        if (x < 0) { x += static_cast<int32_t>(width); }
        if (y < 0) { y += static_cast<int32_t>(height); }
        return this->id(static_cast<size_t>(x), static_cast<size_t>(y), channel);
    }

    static std::optional<GeneralImage> loadFromFile(const std::filesystem::path &path) {
        Image img = LoadImage(path.string().c_str());
        if (img.data == nullptr) { return std::nullopt; }
        ImageFormat(&img, PIXELFORMAT_UNCOMPRESSED_R8G8B8);
    
        int dataSize = GetPixelDataSize(img.width, img.height, img.format);
        GeneralImage gi = GeneralImage{ .data = std::vector<float>(dataSize / sizeof(uint8_t)), .width = static_cast<uint32_t>(img.width), .height = static_cast<uint32_t>(img.height) };
        for (size_t i = 0; i < gi.data.size(); i++) {
            gi.data[i] = static_cast<float>(static_cast<uint8_t*>(img.data)[i]) / 255.0f;
        }
    
        UnloadImage(img);
        return gi;
    }
    bool saveToFile(const std::filesystem::path &path) const {
        Image img;
        img.data = malloc(this->data.size() * sizeof(uint8_t));
        for (size_t i = 0; i < this->data.size(); i++) {
            static_cast<uint8_t*>(img.data)[i] = static_cast<uint8_t>(glm::clamp(this->data[i], 0.0f, 1.0f) * 255.0f);
        }
        img.width = this->width;
        img.height = this->height;
        img.mipmaps = 1;
        img.format = PIXELFORMAT_UNCOMPRESSED_R8G8B8;
    
        bool success = ExportImage(img, path.string().c_str());
        free(img.data);
        return success;
    }
};