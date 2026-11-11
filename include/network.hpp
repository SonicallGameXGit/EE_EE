#pragma once
#include <vector>
#include <glm/gtc/random.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <utility>
#include <functional>

enum class ActivationType : uint8_t {
    Sigmoid, ReLU,
    
    Last = ReLU
};
namespace {
    static std::function<float(const float)> ActivationType_Functions_getActivateValue[] = {
        /* ActivationType::Sigmoid */ [](const float value) -> float {
            return 1.0f / (1.0f + glm::exp(-value));
        },
        /* ActivationType::ReLU */    [](const float value) -> float {
            return glm::max(value, 0.0f);
        },
    };
    static std::function<float(const float)> ActivationType_Functions_getActivationSlope[] = {
        /* ActivationType::Sigmoid */ [](const float activatedValue) -> float {
            return activatedValue * (1.0f - activatedValue);
        },
        /* ActivationType::ReLU */    [](const float activatedValue) -> float {
            return static_cast<float>(activatedValue > 0.0f);
        },
    };
}

struct Neuron {
    ActivationType activationType;
    float value;

    Neuron() : activationType(ActivationType::Sigmoid), value() {}
    explicit Neuron(const float value) : activationType(ActivationType::Sigmoid), value(value) {}
    ~Neuron() = default;

    float getActivatedValue(const float value) const {
        return ActivationType_Functions_getActivateValue[static_cast<size_t>(this->activationType)](value);
    }
    float getActivationSlope(const float activatedValue) const {
        return ActivationType_Functions_getActivationSlope[static_cast<size_t>(this->activationType)](activatedValue);
    }
};
struct Layer {
    std::vector<Neuron> neurons;
    // ! FIXME: This is a temporary solution, until I'll find anything better
    std::vector<float> deltas; // Store the chain rule outputs (aka. deltas) for backpropagation
    explicit Layer(const size_t numNeurons) : neurons(numNeurons), deltas(numNeurons, 0.0f) {}
    explicit Layer(const std::vector<Neuron> &neurons) : neurons(neurons), deltas(neurons.size(), 0.0f) {}
    ~Layer() = default;
};
struct Connection {
    Layer *const a;
    Layer *const b;
    std::vector<float> weights;

    Connection(Layer &a, Layer &b) : a(&a), b(&b), weights() {
        // +1 for bias weights
        const size_t capacity = (a.neurons.size() + 1) * b.neurons.size();
        this->weights.reserve(capacity);
        for (size_t i = 0; i < capacity; i++) {
            this->weights.push_back(glm::linearRand(-1.0f, 1.0f));
        }
    }
    Connection(Layer &a, Layer &b, std::vector<float> &&weights) : a(&a), b(&b), weights(std::move(weights)) {}
    ~Connection() = default;

    float getWeight(const size_t aIndex, const size_t bIndex) const {
        return this->weights[aIndex + bIndex * (this->a->neurons.size() + 1)];
    }
    float getBiasWeight(const size_t bIndex) const {
        return this->weights[this->a->neurons.size() + bIndex * (this->a->neurons.size() + 1)];
    }
    void setWeight(const size_t aIndex, const size_t bIndex, const float weight) {
        this->weights[aIndex + bIndex * (this->a->neurons.size() + 1)] = weight;
    }
    void setBiasWeight(const size_t bIndex, const float weight) {
        this->weights[this->a->neurons.size() + bIndex * (this->a->neurons.size() + 1)] = weight;
    }
    void forward() {
        for (size_t i = 0; i < this->b->neurons.size(); i++) {
            this->b->neurons[i].value = 0.0f;
            for (size_t j = 0; j < this->a->neurons.size(); j++) {
                this->b->neurons[i].value += this->a->neurons[j].value * this->getWeight(j, i);
            }
            this->b->neurons[i].value += this->getBiasWeight(i); // bias weight
            this->b->neurons[i].value = this->b->neurons[i].getActivatedValue(this->b->neurons[i].value);
        }
    }
};
struct Network {
    Layer inputLayer, outputLayer;
    std::vector<Layer> hiddenLayers;
    std::vector<Connection> connections;

    Network(const size_t numInputNeurons, const size_t numOutputNeurons, const std::vector<size_t> &numHiddenLayersNeurons) : inputLayer(numInputNeurons), outputLayer(numOutputNeurons), hiddenLayers(), connections() {
        std::transform(numHiddenLayersNeurons.begin(), numHiddenLayersNeurons.end(), std::back_inserter(hiddenLayers), [](const size_t &numNeurons) { return Layer(std::vector<Neuron>(numNeurons)); });

        this->connections.reserve(hiddenLayers.size() + 1);
        if (hiddenLayers.size() > 0) {
            this->connections.push_back(Connection(this->inputLayer, this->hiddenLayers[0]));
            for (size_t i = 0; i < hiddenLayers.size() - 1; i++) {
                this->connections.push_back(Connection(this->hiddenLayers[i], this->hiddenLayers[i + 1]));
            }
            this->connections.push_back(Connection(this->hiddenLayers[hiddenLayers.size() - 1], this->outputLayer));
        } else {
            this->connections.push_back(Connection(this->inputLayer, this->outputLayer));
        }
    }
    Network(const size_t numInputNeurons, const size_t numOutputNeurons, const std::vector<size_t> &numHiddenLayersNeurons, std::vector<std::vector<float>> &&loadedWeights) : Network(numInputNeurons, numOutputNeurons, numHiddenLayersNeurons) {
        if (loadedWeights.size() != this->connections.size()) {
            throw std::invalid_argument("Loaded network has an invalid number of connections");
        }
        for (size_t i = 0; i < this->connections.size(); i++) {
            if (loadedWeights[i].size() != this->connections[i].weights.size()) {
                throw std::invalid_argument("Loaded network has an invalid number of weights");
            }
            this->connections[i].weights = std::move(loadedWeights[i]);
        }
    }
    Network(const Network &) = delete;
    Network &operator=(const Network &) = delete;
    Network(Network &&other) : inputLayer(std::move(other.inputLayer)), outputLayer(std::move(other.outputLayer)), hiddenLayers(std::move(other.hiddenLayers)), connections() {
        this->connections.reserve(other.connections.size());
        Layer *previousLayer = &this->inputLayer;
        size_t connectionIndex = 0;
        for (Layer &hiddenLayer : this->hiddenLayers) {
            this->connections.emplace_back(*previousLayer, hiddenLayer, std::move(other.connections[connectionIndex++].weights));
            previousLayer = &hiddenLayer;
        }
        this->connections.emplace_back(*previousLayer, this->outputLayer, std::move(other.connections[connectionIndex].weights));
    }
    ~Network() = default;

    void forward() {
        for (size_t i = 0; i < this->connections.size(); i++) {
            this->connections[i].forward();
        }
    }
    void backward(const std::vector<float> &answers, const float learnRate) {
        if (answers.size() != this->outputLayer.neurons.size()) {
            printf("Error: answers size (%zu) does not match output layer size (%zu)\n", answers.size(), this->outputLayer.neurons.size());
            return;
        }

        // Pass 1. Backpropagate through all the connections to fill the neurons' deltas with the chain rule outputs (aka. deltas), required for proper weights updates for any number of layers
        // Backpropagate through the last (output) connection based on the answers
        Connection &lastConnection = this->connections[this->connections.size() - 1];
        for (size_t i = 0; i < lastConnection.b->neurons.size(); i++) {
            const float chainRuleOutput = lastConnection.b->neurons[i].value;
            // Explanation:
            // 1. The derivative of the loss function: "dL/dy = 2 * (y_true - y_pred)". Source: "L = (y_true - y_pred)^2"
            // 2. The derivative of the difference between the true and predicted values: "d(y_true - y_pred)/dy_pred = -1". Source: "y_true - y_pred"
            // 2.1. So instead of multiplying by -1, we can just negate the first term in the chain rule: "dL/dy_pred = -2 * (y_true - y_pred)"
            // 3. The derivative of the sigmoid function: "d(sigmoid(x))/dx = sigmoid(x) * (1 - sigmoid(x))". Source: "sigmoid(x) = 1 / (1 + exp(-x))"
            
            // chainRuleGeneralSlope, aka. dLoss/dz
            const float chainRuleGeneralSlope = -2.0f * (answers[i] - chainRuleOutput) * lastConnection.b->neurons[i].getActivationSlope(chainRuleOutput);
            lastConnection.b->deltas[i] = chainRuleGeneralSlope; // Store the chain rule output for backpropagation through the hidden layers
        }
        // Backpropagate through the hidden layers' connections based on the chain rule outputs from the next layer
        for (size_t i = this->connections.size() - 1; i > 0; i--) {
            const Connection &connection = this->connections[i];
            for (size_t j = 0; j < connection.a->neurons.size(); j++) {
                const float inputValue = this->connections[i].a->neurons[j].value;
                const float inputActivationSlope = this->connections[i].a->neurons[j].getActivationSlope(inputValue);
                this->connections[i].a->deltas[j] = 0.0f;
                for (size_t k = 0; k < connection.b->deltas.size(); k++) {
                    this->connections[i].a->deltas[j] += inputActivationSlope * connection.getWeight(j, k) * connection.b->deltas[k];
                }
            }
        }

        // Pass 2. Update the weights based on the chain rule outputs (aka. deltas) stored in the neurons' deltas
        // Update the weights of the last (output) connection
        for (size_t i = 0; i < lastConnection.b->neurons.size(); i++) {
            const float delta = lastConnection.b->deltas[i];
            for (size_t j = 0; j < lastConnection.a->neurons.size(); j++) {
                lastConnection.setWeight(j, i, lastConnection.getWeight(j, i) - delta * lastConnection.a->neurons[j].value * learnRate);
            }
            lastConnection.setBiasWeight(i, lastConnection.getBiasWeight(i) - delta * learnRate);
        }
        // Update the weights of the hidden layers' connections
        for (size_t i = this->connections.size() - 2; i != static_cast<size_t>(-1); i--) {
            Connection &connection = this->connections[i];
            for (size_t j = 0; j < connection.b->deltas.size(); j++) {
                const float delta = connection.b->deltas[j];
                for (size_t k = 0; k < connection.a->neurons.size(); k++) {
                    connection.setWeight(k, j, connection.getWeight(k, j) - delta * connection.a->neurons[k].value * learnRate);
                }
                connection.setBiasWeight(j, connection.getBiasWeight(j) - delta * learnRate);
            }
        }
    }
};

bool saveNetwork(const char *path, const Network &network) {
    std::ofstream file = std::ofstream(path, std::ios::binary);
    if (!file.is_open()) {
        printf("Error: Failed to open file '%s' for writing\n", path);
        return false;
    }

    // Write header
    const uint32_t numLayers = static_cast<uint32_t>(network.hiddenLayers.size() + 2);
    file.write(reinterpret_cast<const char*>(&numLayers), sizeof(numLayers));
    const uint32_t numConnections = static_cast<uint32_t>(network.connections.size());
    file.write(reinterpret_cast<const char*>(&numConnections), sizeof(numConnections));
    
    // Write number of neurons per-layer
    std::vector<uint32_t> layersNumNeurons = std::vector<uint32_t>();
    layersNumNeurons.reserve(numLayers);
    layersNumNeurons.push_back(network.inputLayer.neurons.size());
    for (const Layer &hiddenLayer : network.hiddenLayers) {
        layersNumNeurons.push_back(hiddenLayer.neurons.size());
    }
    layersNumNeurons.push_back(network.outputLayer.neurons.size());
    file.write(reinterpret_cast<char*>(layersNumNeurons.data()), layersNumNeurons.size() * sizeof(uint32_t));

    // Write each neuron's activation type in layer order
    std::vector<uint8_t> activationTypes = std::vector<uint8_t>();
    for (const Neuron &neuron : network.inputLayer.neurons) {
        activationTypes.push_back(static_cast<uint8_t>(neuron.activationType));
    }
    for (const Layer &layer : network.hiddenLayers) {
        for (const Neuron &neuron : layer.neurons) {
            activationTypes.push_back(static_cast<uint8_t>(neuron.activationType));
        }
    }
    for (const Neuron &neuron : network.outputLayer.neurons) {
        activationTypes.push_back(static_cast<uint8_t>(neuron.activationType));
    }
    file.write(reinterpret_cast<const char*>(activationTypes.data()), activationTypes.size() * sizeof(uint8_t));

    // Write connections/weights
    for (const Connection &connection : network.connections) {
        const uint32_t numWeights = connection.weights.size();
        file.write(reinterpret_cast<const char*>(&numWeights), sizeof(numWeights));
        file.write(reinterpret_cast<const char*>(connection.weights.data()), connection.weights.size() * sizeof(float));
    }

    file.close();
    if (!file) {
        printf("Error: Failed while writing network file '%s'\n", path);
        return false;
    }
    return true;
}
std::optional<Network> openNetwork(const char *path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        printf("Error: Failed to open network file '%s'\n", path);
        return std::nullopt;
    }

    // Read header
    uint32_t numLayers;
    uint32_t numConnections;
    file.read(reinterpret_cast<char*>(&numLayers), sizeof(numLayers));
    file.read(reinterpret_cast<char*>(&numConnections), sizeof(numConnections));
    if (!file) {
        printf("Error: Failed to read network header from '%s'\n", path);
        return std::nullopt;
    }
    if (numLayers < 2 || numConnections != numLayers - 1) {
        printf("Error: Invalid network topology in '%s'\n", path);
        return std::nullopt;
    }

    // Read layers' sizes
    std::vector<uint32_t> layerSizes = std::vector<uint32_t>(numLayers);
    file.read(reinterpret_cast<char*>(layerSizes.data()), layerSizes.size() * sizeof(uint32_t));
    if (!file) {
        printf("Error: Failed to read network layer sizes from '%s'\n", path);
        return std::nullopt;
    }

    size_t totalNeurons = 0;
    for (const uint32_t layerSize : layerSizes) {
        totalNeurons += layerSize;
    }
    std::vector<uint8_t> activationTypes = std::vector<uint8_t>(totalNeurons);
    file.read(reinterpret_cast<char*>(activationTypes.data()), activationTypes.size() * sizeof(uint8_t));
    if (!file) {
        printf("Error: Failed to read neuron activation types from '%s'\n", path);
        return std::nullopt;
    }
    for (const uint8_t activationType : activationTypes) {
        if (activationType > static_cast<uint8_t>(ActivationType::Last)) {
            printf("Error: Invalid neuron activation type in network file '%s'\n", path);
            return std::nullopt;
        }
    }

    std::vector<size_t> hiddenLayerSizes = std::vector<size_t>();
    for (size_t i = 1; i + 1 < layerSizes.size(); i++) {
        hiddenLayerSizes.push_back(layerSizes[i]);
    }

    std::vector<std::vector<float>> weights = std::vector<std::vector<float>>(numConnections);
    for (size_t i = 0; i < weights.size(); i++) {
        uint32_t numWeights;
        file.read(reinterpret_cast<char*>(&numWeights), sizeof(numWeights));
        if (!file) {
            printf("Error: Failed to read weight count from '%s'\n", path);
            return std::nullopt;
        }
        const uint64_t expectedWeightCount = (static_cast<uint64_t>(layerSizes[i]) + 1) * layerSizes[i + 1];
        if (numWeights != expectedWeightCount) {
            printf("Error: Invalid weight count in network file '%s'\n", path);
            return std::nullopt;
        }

        weights[i].resize(numWeights);
        file.read(reinterpret_cast<char*>(weights[i].data()), weights[i].size() * sizeof(float));
        if (!file) {
            printf("Error: Failed to read weights from network file '%s'\n", path);
            return std::nullopt;
        }
    }

    Network network(
        layerSizes.front(),
        layerSizes.back(),
        hiddenLayerSizes,
        std::move(weights)
    );
    size_t activationIndex = 0;
    for (Neuron &neuron : network.inputLayer.neurons) {
        neuron.activationType = static_cast<ActivationType>(activationTypes[activationIndex++]);
    }
    for (Layer &layer : network.hiddenLayers) {
        for (Neuron &neuron : layer.neurons) {
            neuron.activationType = static_cast<ActivationType>(activationTypes[activationIndex++]);
        }
    }
    for (Neuron &neuron : network.outputLayer.neurons) {
        neuron.activationType = static_cast<ActivationType>(activationTypes[activationIndex++]);
    }
    return std::optional<Network>(std::move(network));
}