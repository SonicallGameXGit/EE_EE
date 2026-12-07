#include <cstdio>
#include <util/image.hpp>

int main() {
    std::optional<GeneralImage> image = GeneralImage::loadFromFile("./assets/cnn/butterfly.png");
    if (!image.has_value()) {
        fprintf(stderr, "Failed to load image\n");
        return 1;
    }

    constexpr size_t kernelWidth = 7, kernelHeight = 7;
    // constexpr float kernel[kernelHeight][kernelWidth] = {
    //     { 0.00000067f, 0.00002292f, 0.00019117f, 0.00038771f, 0.00019117f, 0.00002292f, 0.00000067f },
    //     { 0.00002292f, 0.00078634f, 0.00655965f, 0.01330373f, 0.00655965f, 0.00078634f, 0.00002292f },
    //     { 0.00019117f, 0.00655965f, 0.05472157f, 0.11098164f, 0.05472157f, 0.00655965f, 0.00019117f },
    //     { 0.00038771f, 0.01330373f, 0.11098164f, 0.22508352f, 0.11098164f, 0.01330373f, 0.00038771f },
    //     { 0.00019117f, 0.00655965f, 0.05472157f, 0.11098164f, 0.05472157f, 0.00655965f, 0.00019117f },
    //     { 0.00002292f, 0.00078634f, 0.00655965f, 0.01330373f, 0.00655965f, 0.00078634f, 0.00002292f },
    //     { 0.00000067f, 0.00002292f, 0.00019117f, 0.00038771f, 0.00019117f, 0.00002292f, 0.00000067f }
    // };
    // constexpr float kernelSum = 1.0f;
    constexpr float kernel[kernelHeight][kernelWidth] = {
        { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f },
        { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f },
        { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f },
        { -1.0f, -1.0f, -1.0f, 48.0f, -1.0f, -1.0f, -1.0f },
        { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f },
        { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f },
        { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f }
    };
    constexpr float kernelSum = 48.0f;

    const GeneralImage &loadedImage = image.value();
    GeneralImage newImage = image.value();
    for (int32_t y = 0; y < static_cast<int32_t>(loadedImage.height); y++) {
        for (int32_t x = 0; x < static_cast<int32_t>(loadedImage.width); x++) {
            newImage.data[newImage.id(x, y, 0)] = 0.0f;
            newImage.data[newImage.id(x, y, 1)] = 0.0f;
            newImage.data[newImage.id(x, y, 2)] = 0.0f;
            for (size_t dx = 0; dx < kernelWidth; dx++) {
                for (size_t dy = 0; dy < kernelHeight; dy++) {
                    int32_t sampleX = x - static_cast<int32_t>(dx) + static_cast<int32_t>(kernelWidth / 2);
                    int32_t sampleY = y - static_cast<int32_t>(dy) + static_cast<int32_t>(kernelWidth / 2);
                    float kernelValue = kernel[dy][dx];
                    newImage.data[newImage.id(x, y, 0)] += static_cast<float>(loadedImage.data[loadedImage.repeatedId(sampleX, sampleY, 0)]) * kernelValue;
                    newImage.data[newImage.id(x, y, 1)] += static_cast<float>(loadedImage.data[loadedImage.repeatedId(sampleX, sampleY, 1)]) * kernelValue;
                    newImage.data[newImage.id(x, y, 2)] += static_cast<float>(loadedImage.data[loadedImage.repeatedId(sampleX, sampleY, 2)]) * kernelValue;
                }
            }
            newImage.data[newImage.id(x, y, 0)] = glm::clamp(newImage.data[newImage.id(x, y, 0)] / kernelSum, 0.0f, 1.0f);
            newImage.data[newImage.id(x, y, 1)] = glm::clamp(newImage.data[newImage.id(x, y, 1)] / kernelSum, 0.0f, 1.0f);
            newImage.data[newImage.id(x, y, 2)] = glm::clamp(newImage.data[newImage.id(x, y, 2)] / kernelSum, 0.0f, 1.0f);
        }
    }

    if (!newImage.saveToFile("./assets/cnn/temp/butterfly_modified.png")) {
        fprintf(stderr, "Failed to save modified image\n");
        return 1;
    }

    printf("Hello, world!\n");
    return 0;
}