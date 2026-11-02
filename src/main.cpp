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
};
struct Layer {
    std::vector<Neuron> neurons;
    explicit Layer(const size_t numNeurons) : neurons(numNeurons) {}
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
            this->b->neurons[i].applySigmoid();
        }
    }
    void backward(const std::vector<float> &answers, const float learnRate) {
        if (answers.size() != this->b->neurons.size()) {
            printf("Error: answers size (%zu) does not match output layer size (%zu)\n", answers.size(), this->b->neurons.size());
            return;
        }

        for (size_t i = 0; i < this->b->neurons.size(); i++) {
            const float chainRuleOutput = this->b->neurons[i].value;
            const float chainRuleGeneralSlope = -2.0f * (answers[i] - chainRuleOutput) * chainRuleOutput * (1.0f - chainRuleOutput);
            for (size_t j = 0; j < this->a->neurons.size(); j++) {
                this->setWeight(j, i, this->getWeight(j, i) - chainRuleGeneralSlope * this->a->neurons[j].value * learnRate);
            }
            this->setBiasWeight(i, this->getBiasWeight(i) - chainRuleGeneralSlope * learnRate);
        }
    }
};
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

int main() {
    srand(time(nullptr));
    printf("Iterations: 100\nLearning Rate: 0.1\n\nCorrect Answers:\n");

    Layer a = Layer(8);
    for (size_t i = 0; i < a.neurons.size(); i++) {
        a.neurons[i].value = glm::linearRand(0.0f, 1.0f);
    }
    Layer b = Layer(10);
    std::vector<float> answers = std::vector<float>(b.neurons.size());
    answers[answers.size() / 2] = 1.0f;
    printFloats(answers);
    printf("\nUntrained Output:\n- Output: ");

    Connection connection = Connection(a, b);
    connection.forward();
    printLayer(b);
    printf("- Errors: ");
    std::vector<float> errors = std::vector<float>();
    errors.reserve(b.neurons.size());
    for (size_t i = 0; i < b.neurons.size(); i++) {
        errors.push_back(glm::pow(answers[i] - b.neurons[i].value, 2.0f));
    }
    printFloats(errors);

    for (size_t i = 0; i < 100; i++) {
        connection.forward();
        connection.backward(answers, 0.1f);
    }
    printf("\nTrained Output:\n- Output: ");
    connection.forward();
    printLayer(b);
    printf("- Errors: ");
    for (size_t i = 0; i < errors.size(); i++) {
        errors[i] = glm::pow(answers[i] - b.neurons[i].value, 2.0f);
    }
    printFloats(errors);

    return 0;
}