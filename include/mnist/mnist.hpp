#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <fstream>
#include <optional>
#include <random>
#include <stdexcept>
#include <util/bytes.hpp>

struct MNISTImages {
    char *path;
    int32_t imageWidth;
    int32_t imageHeight;
    std::vector<std::vector<float>> items;

    static std::optional<MNISTImages> fromFile(const char *path) {
        std::ifstream file = std::ifstream(path, std::ios::binary);
        if (!file.is_open()) {
            printf("Error: Failed to open file '%s'\n", path);
            return std::nullopt;
        }

        int32_t magicNumber;
        file.read(reinterpret_cast<char*>(&magicNumber), sizeof(magicNumber));
        magicNumber = flipBytesInt32(magicNumber);
        if (magicNumber != 2051) {
            printf("Error: Invalid magic number %d in file '%s'\n", magicNumber, path);
            return std::nullopt;
        }

        MNISTImages metadata;
        metadata.path = const_cast<char*>(path);
        int32_t numImages;
        file.read(reinterpret_cast<char*>(&numImages), sizeof(numImages));
        numImages = flipBytesInt32(numImages);
        const size_t imageCount = static_cast<size_t>(numImages);
        file.read(reinterpret_cast<char*>(&metadata.imageWidth), sizeof(metadata.imageWidth));
        metadata.imageWidth = flipBytesInt32(metadata.imageWidth);
        file.read(reinterpret_cast<char*>(&metadata.imageHeight), sizeof(metadata.imageHeight));
        metadata.imageHeight = flipBytesInt32(metadata.imageHeight);

        metadata.items = std::vector<std::vector<float>>();
        metadata.items.reserve(imageCount);
        for (size_t i = 0; i < imageCount; i++) {
            metadata.items.emplace_back(std::vector<float>());
            metadata.items[i].reserve(metadata.imageWidth * metadata.imageHeight);
            for (size_t j = 0; j < metadata.imageWidth * metadata.imageHeight; j++) {
                char pixel;
                file.read(&pixel, sizeof(pixel));
                metadata.items[i].push_back(static_cast<float>(static_cast<uint8_t>(pixel)) / 255.0f);
            }
        }
        return metadata;
    }
};
struct MNISTLabels {
    char *path;
    std::vector<int8_t> items;

    static std::optional<MNISTLabels> fromFile(const char *path) {
        std::ifstream file = std::ifstream(path, std::ios::binary);
        if (!file.is_open()) {
            printf("Error: Failed to open file '%s'\n", path);
            return std::nullopt;
        }

        int32_t magicNumber;
        file.read(reinterpret_cast<char*>(&magicNumber), sizeof(magicNumber));
        magicNumber = flipBytesInt32(magicNumber);
        if (magicNumber != 2049) {
            printf("Error: Invalid magic number %d in file '%s'\n", magicNumber, path);
            return std::nullopt;
        }

        MNISTLabels metadata;
        metadata.path = const_cast<char*>(path);
        int32_t numLabels;
        file.read(reinterpret_cast<char*>(&numLabels), sizeof(numLabels));
        numLabels = flipBytesInt32(numLabels);
        const size_t labelCount = static_cast<size_t>(numLabels);
        metadata.items = std::vector<int8_t>();
        metadata.items.reserve(labelCount);
        for (size_t i = 0; i < labelCount; i++) {
            char label;
            file.read(&label, sizeof(label));
            metadata.items.push_back(static_cast<int8_t>(label));
        }
        return metadata;
    }
};
