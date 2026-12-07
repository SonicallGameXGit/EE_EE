// #include <mnist/mnist.hpp>
// #include <network.hpp>
// #include <util/image.hpp>

// bool train(const char *savePath) {
//     {
//         std::ifstream existanceTest = std::ifstream(savePath);
//         if (existanceTest.is_open()) {
//             existanceTest.close();
//             return false;
//         }
//         existanceTest.close();
//     }
//     const ImagesMNIST images = ImagesMNIST::fromFile("./assets/mnist/train-images.idx3-ubyte").value();
//     const LabelsMNIST labels = LabelsMNIST::fromFile("./assets/mnist/train-labels.idx1-ubyte").value();
//     if (images.items.size() != labels.items.size()) {
//         printf("Error: Number of images (%zu) does not match number of labels (%zu)\n", images.items.size(), labels.items.size());
//         return false;
//     }
//     if (images.items.empty()) {
//         printf("Error: No images were loaded\n");
//         return false;
//     }

//     const float learnRate = 0.01f;
//     printf("Training on %d images with learning rate of %f...\n", images.items.size(), learnRate);
//     std::vector<float> answers = std::vector<float>(10, 0.0f);
//     Network network = Network(images.imageWidth * images.imageHeight, 10, { 16, 8, 16 });
//     for (Layer &layer : network.hiddenLayers) {
//         for (Neuron &neuron : layer.neurons) {
//             neuron.activationType = ActivationType::ReLU;
//         }
//     }
//     for (size_t batch = 0; batch < 25; batch++) {
//         float overallAverageError = 0.0f;
//         for (size_t i = 0; i < images.items.size(); i++) {
//             std::vector<float> augmentedImage;
//             const std::vector<float> *image = &images.items[i];
//             std::optional<std::vector<float>> optionalImage = std::nullopt;
//             if (batch > 0) {
//                 optionalImage = augmentImage(
//                     images.items[i],
//                     static_cast<size_t>(images.imageWidth),
//                     static_cast<size_t>(images.imageHeight)
//                 );
//                 if (optionalImage.has_value()) {
//                     image = &optionalImage.value();
//                 }
//             }
//             std::fill(answers.begin(), answers.end(), 0.0f);
//             answers[labels.items[i]] = 1.0f;
//             std::transform(image->begin(), image->end(), network.inputLayer.neurons.begin(), [](const float &pixel) { return Neuron(pixel); });
//             network.forward();
//             for (size_t j = 0; j < answers.size(); j++) {
//                 overallAverageError += glm::pow(answers[j] - network.outputLayer.neurons[j].value, 2.0f);
//             }
//             network.backward(answers, learnRate);
//         }
//         overallAverageError /= answers.size() * images.items.size();
//         printf("[Batch %zu] - Average Error: %d/1000\n", batch, static_cast<int>(overallAverageError * 1000.0f));
//     }

//     saveNetwork(savePath, network);
//     return true;
// }
// bool test(const char *loadPath) {
//     const ImagesMNIST images = ImagesMNIST::fromFile("./assets/mnist/t10k-images.idx3-ubyte").value();
//     const LabelsMNIST labels = LabelsMNIST::fromFile("./assets/mnist/t10k-labels.idx1-ubyte").value();
//     if (images.items.size() != labels.items.size()) {
//         printf("Error: Number of images (%zu) does not match number of labels (%zu)\n", images.items.size(), labels.items.size());
//         return false;
//     }
//     if (images.items.empty()) {
//         printf("Error: No images were loaded\n");
//         return false;
//     }

//     std::optional<Network> loadedNetwork = openNetwork(loadPath);
//     if (!loadedNetwork) { return false; }
//     Network &network = *loadedNetwork;

//     size_t numCorrectGuesses = 0;
//     for (size_t i = 0; i < images.items.size(); i++) {
//         const std::vector<float> &image = images.items[i];
//         std::transform(image.begin(), image.end(), network.inputLayer.neurons.begin(), [](const float &pixel) { return Neuron(pixel); });
//         network.forward();

//         size_t maxGuessId = 0;
//         float maxGuess = 0.0f;
//         for (size_t j = 0; j < network.outputLayer.neurons.size(); j++) {
//             if (network.outputLayer.neurons[j].value > maxGuess) {
//                 maxGuess = network.outputLayer.neurons[j].value;
//                 maxGuessId = j;
//             }
//         }

//         if (maxGuessId == labels.items[i]) {
//             numCorrectGuesses++;
//             printf("[Image %zu] - Correct! Label: %zu / Guess: %zu\n", i, labels.items[i], maxGuessId);
//         } else {
//             printf("[Image %zu] - Incorrect! Label: %zu / Guess: %zu\n\n", i, labels.items[i], maxGuessId);
//         }
//     }

//     printf("%zu/%zu numbers guessed (%u%)!\n", numCorrectGuesses, images.items.size(), static_cast<uint32_t>(static_cast<float>(numCorrectGuesses) / static_cast<float>(images.items.size()) * 100.0f));
//     return true;
// }

// int main() {
//     const char *savePath = "./assets/mnist/improved_network.dat";
//     train(savePath);
//     if (!test(savePath)) { return 1; }
//     return 0;
// }

#include <cstdio>
#include <util/image.hpp>

int main() {
    std::optional<GeneralImage> image = GeneralImage::loadFromFile("./assets/cnn/butterfly.png");
    if (!image.has_value()) {
        fprintf(stderr, "Failed to load image\n");
        return 1;
    }

    const GeneralImage &loadedImage = image.value();
    GeneralImage newImage = image.value();
    for (int32_t y = 0; y < static_cast<int32_t>(loadedImage.height); y++) {
        for (int32_t x = 0; x < static_cast<int32_t>(loadedImage.width); x++) {
            newImage.data[newImage.id(x, y, 0)] = 0.0f;
            newImage.data[newImage.id(x, y, 1)] = 0.0f;
            newImage.data[newImage.id(x, y, 2)] = 0.0f;
            for (int32_t dx = -3; dx <= 3; dx++) {
                for (int32_t dy = -3; dy <= 3; dy++) {
                    newImage.data[newImage.id(x, y, 0)] += static_cast<float>(loadedImage.data[loadedImage.repeatedId(x + dx, y + dy, 0)]);
                    newImage.data[newImage.id(x, y, 1)] += static_cast<float>(loadedImage.data[loadedImage.repeatedId(x + dx, y + dy, 1)]);
                    newImage.data[newImage.id(x, y, 2)] += static_cast<float>(loadedImage.data[loadedImage.repeatedId(x + dx, y + dy, 2)]);
                }
            }
            newImage.data[newImage.id(x, y, 0)] /= 49.0f;
            newImage.data[newImage.id(x, y, 1)] /= 49.0f;
            newImage.data[newImage.id(x, y, 2)] /= 49.0f;
        }
    }

    if (!newImage.saveToFile("./assets/cnn/temp/butterfly_modified.png")) {
        fprintf(stderr, "Failed to save modified image\n");
        return 1;
    }

    printf("Hello, world!\n");
    return 0;
}