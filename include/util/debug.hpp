#pragma once
#include <network.hpp>

void printLayer(const Layer &layer) {
    printf("[");
    for (size_t i = 0; i < layer.neurons.size() - 1; i++) {
        printf("%f, ", layer.neurons[i].value);
    }
    printf("%f]\n", layer.neurons[layer.neurons.size() - 1].value);
}
void printFloats(const std::vector<float> &floats) {
    printf("[");
    for (size_t i = 0; i < floats.size() - 1; i++) {
        printf("%f, ", floats[i]);
    }
    printf("%f]\n", floats[floats.size() - 1]);
}