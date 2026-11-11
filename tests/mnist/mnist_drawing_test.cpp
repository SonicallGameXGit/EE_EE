#include <raylib.h>
#include <raymath.h>
#include <algorithm>
#include <network.hpp>
#include <mnist/mnist.hpp>

void drawAntialiasedLine(std::vector<float> &image, size_t width, size_t height, Vector2 from, Vector2 to) {
    if (width == 0 || height == 0 || height > image.size() / width) {
        return;
    }

    const float dx = to.x - from.x;
    const float dy = to.y - from.y;
    const float segmentLengthSquared = dx * dx + dy * dy;
    constexpr float strokeRadius = 1.0f;

    for (size_t y = 0; y < height; y++) {
        for (size_t x = 0; x < width; x++) {
            const float pixelX = static_cast<float>(x);
            const float pixelY = static_cast<float>(y);
            const float projection = segmentLengthSquared == 0.0f
                ? 0.0f
                : std::clamp(((pixelX - from.x) * dx + (pixelY - from.y) * dy) / segmentLengthSquared, 0.0f, 1.0f);
            const float nearestX = from.x + projection * dx;
            const float nearestY = from.y + projection * dy;
            const float distance = std::hypot(pixelX - nearestX, pixelY - nearestY);
            const float coverage = std::clamp(strokeRadius + 0.5f - distance, 0.0f, 1.0f);
            if (coverage > 0.0f) {
                const size_t index = y * width + x;
                image[index] = std::max(image[index], coverage);
            }
        }
    }
}

Vector2 screenToWorld(Vector2 screen) {
    // Normalize
    screen.x /= static_cast<float>(GetScreenHeight());
    screen.y /= static_cast<float>(GetScreenHeight());
    // screen.y = 1.0f - screen.y;
    // Scale
    screen *= 28.0f;
    screen -= Vector2{ .x = 0.5f, .y = 0.5f };

    return screen;
}

int main() {
    const int screenWidth = 800;
    const int screenHeight = 450;

    InitWindow(screenWidth, screenHeight, "raylib [core] example - 2d camera mouse zoom");

    std::optional<Network> loadedNetwork = openNetwork("./assets/mnist/improved_network.dat");
    if (!loadedNetwork) { return 1; }
    Network &network = *loadedNetwork;

    const ImagesMNIST images = ImagesMNIST::fromFile("./assets/mnist/train-images.idx3-ubyte").value();
    const LabelsMNIST labels = LabelsMNIST::fromFile("./assets/mnist/train-labels.idx1-ubyte").value();
    if (images.items.size() != labels.items.size()) {
        printf("Error: Number of images (%zu) does not match number of labels (%zu)\n", images.items.size(), labels.items.size());
        return 1;
    }
    if (images.items.empty()) {
        printf("Error: No images were loaded\n");
        return 1;
    }

    std::vector<float> image = std::vector<float>(network.inputLayer.neurons.size());
    image = images.items[2];
    std::transform(image.begin(), image.end(), network.inputLayer.neurons.begin(), [](const float &pixel) { return Neuron(pixel); });
    network.forward();
    Vector2 lastMousePosition = screenToWorld(GetMousePosition());

    while (!WindowShouldClose()) {
        if (IsMouseButtonDown(MOUSE_BUTTON_LEFT)) {
            Vector2 mousePosition = screenToWorld(GetMousePosition());
            Vector2 mouseDelta = mousePosition - lastMousePosition;
            const float mouseDeltaMagnitude = glm::sqrt(mouseDelta.x * mouseDelta.x + mouseDelta.y * mouseDelta.y);
            if (mouseDeltaMagnitude > 0.01f) {
                drawAntialiasedLine(image, 28, 28, lastMousePosition, mousePosition);
                lastMousePosition = mousePosition;
                std::transform(image.begin(), image.end(), network.inputLayer.neurons.begin(), [](const float &pixel) { return Neuron(pixel); });
                network.forward();
            }
        } else {
            lastMousePosition = screenToWorld(GetMousePosition());
        }

        if (IsKeyPressed(KEY_E)) {
            image = std::vector<float>(image.size());
        }

        BeginDrawing();
            ClearBackground(GRAY);
            const float scale = glm::floor(static_cast<float>(GetScreenHeight()) / 28.0f);
            for (size_t x = 0; x < 28; x++) {
                for (size_t y = 0; y < 28; y++) {
                    const uint8_t value = static_cast<uint8_t>(image[y * 28 + x] * 255.0f);
                    DrawRectangle(x * scale, y * scale, scale, scale, Color { .r = value, .g = value, .b = value, .a = 255 });
                }
            }

            size_t maxGuessId = 0;
            float maxGuess = 0.0f;
            for (size_t i = 0; i < network.outputLayer.neurons.size(); i++) {
                if (network.outputLayer.neurons[i].value > maxGuess) {
                    maxGuess = network.outputLayer.neurons[i].value;
                    maxGuessId = i;
                }
            }
            const std::string text = std::string("I guess... ") + std::to_string(maxGuessId) + std::string("!");
            const int x = GetScreenWidth() - MeasureText(text.c_str(), 20);
            DrawText(text.c_str(), x - 20, 20, 20, BLACK);

            for (size_t i = 0; i < network.outputLayer.neurons.size(); i++) {
                const std::string t = std::to_string(i) + ": " + std::to_string(network.outputLayer.neurons[i].value);
                DrawText(t.c_str(), x - 20, 20 + (i + 1) * 25, 20, BLACK);
            }

        EndDrawing();
    }

    CloseWindow();
    return 0;
}