#pragma once
#include <cstdio>
#include <vector>
#include <optional>
#include <glm/gtc/random.hpp>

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