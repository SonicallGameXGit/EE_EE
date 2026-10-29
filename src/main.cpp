#include <cstdio>
#include <vector>
#include <glm/gtc/random.hpp>

struct Neuron {
    float value;
    Neuron() : value() {}
    explicit Neuron(const float value) : value(value) {}
    ~Neuron() = default;

    void applySigmoid() {
        this->value = 1.0f / (1.0f + glm::exp(-this->value));
    }
    void applyBias(const float bias) {
        this->value += bias;
    }
};
struct Layer {
    std::vector<Neuron> neurons;
    float bias;

    explicit Layer(const size_t numNeurons, bool randomize) : neurons(), bias() {
        if (randomize) {
            this->neurons.reserve(numNeurons);
            for (size_t i = 0; i < numNeurons; i++) {
                this->neurons.emplace_back(glm::linearRand(-1.0f, 1.0f));
            }
            this->bias = glm::linearRand(-1.0f, 1.0f);
        } else {
            this->neurons.resize(numNeurons);
        }
    }
    ~Layer() = default;
};
struct Connection {
    Layer *const a;
    Layer *const b;
    std::vector<float> weights;

    Connection(Layer &a, Layer &b, const float bias) : a(&a), b(&b), weights() {
        const size_t capacity = a.neurons.size() * b.neurons.size();
        this->weights.reserve(capacity);
        for (size_t i = 0; i < capacity; i++) {
            this->weights.push_back(glm::linearRand(-1.0f, 1.0f));
        }
    }
    ~Connection() = default;

    void forward() {
        for (size_t i = 0; i < this->b->neurons.size(); i++) {
            this->b->neurons[i].value = 0.0f;
            for (size_t j = 0; j < this->a->neurons.size(); j++) {
                this->b->neurons[i].value += this->a->neurons[j].value * this->weights[j + i * this->a->neurons.size()];
            }
            this->b->neurons[i].applyBias(this->b->bias);
            this->b->neurons[i].applySigmoid();
        }
    }
};

int main() {
    Layer a = Layer(8, true);
    Layer b = Layer(10, false);
    Connection connection = Connection(a, b, 0.0f);
    connection.forward();
    for (const Neuron neuron : b.neurons) {
        printf("%f ", neuron.value);
    }
    printf("\n");

    return 0;
}