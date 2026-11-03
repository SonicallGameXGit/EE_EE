#include <network.hpp>
#include <mnist/mnist.hpp>
#include <util/image.hpp>

int main() {
    const MNISTImages images = MNISTImages::fromFile("./assets/MNIST/train-images.idx3-ubyte").value();
    const MNISTLabels labels = MNISTLabels::fromFile("./assets/MNIST/train-labels.idx1-ubyte").value();
    if (images.items.size() != labels.items.size()) {
        printf("Error: Number of images (%zu) does not match number of labels (%zu)\n", images.items.size(), labels.items.size());
        return 1;
    }
    if (images.items.empty()) {
        printf("Error: No images were loaded\n");
        return 1;
    }

    const float learnRate = 0.01f;
    printf("Training on %d images with learning rate of %f...\n", images.items.size(), learnRate);
    std::vector<float> answers = std::vector<float>(10, 0.0f);
    Network network = Network(images.imageWidth * images.imageHeight, 10, { 16, 8, 16 });
    for (size_t batch = 0; batch < 25; batch++) {
        float overallAverageError = 0.0f;
        for (size_t i = 0; i < images.items.size(); i++) {
            std::vector<float> augmentedImage;
            const std::vector<float> *image = &images.items[i];
            if (batch > 0) {
                std::optional<std::vector<float>> optionalImage = augmentImage(
                    images.items[i],
                    static_cast<size_t>(images.imageWidth),
                    static_cast<size_t>(images.imageHeight)
                );
                if (optionalImage.has_value()) {
                    image = &optionalImage.value();
                }
            }
            std::fill(answers.begin(), answers.end(), 0.0f);
            answers[labels.items[i]] = 1.0f;
            std::transform(image->begin(), image->end(), network.inputLayer.neurons.begin(), [](const float &pixel) { return Neuron(pixel); });
            network.forward();
            // float averageError = 0.0f;
            for (size_t j = 0; j < answers.size(); j++) {
                overallAverageError /* averageError */ += glm::pow(answers[j] - network.outputLayer.neurons[j].value, 2.0f);
            }
            // averageError /= answers.size();
            // printf("[Batch %zu | Iteration %zu] Label: %d - Average Error: %d/1000\n", batch, i + 1, labels.items[i], static_cast<int>(averageError * 1000.0f));
            network.backward(answers, learnRate);
        }
        overallAverageError /= answers.size() * images.items.size();
        printf("[Batch %zu] - Average Error: %d/1000\n", batch, static_cast<int>(overallAverageError * 1000.0f));
    }

    // save the trained network to a file
    saveNetwork("./assets/MNIST/network.dat", network);

    return 0;
}