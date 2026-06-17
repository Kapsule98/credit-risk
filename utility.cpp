#include "utility.h"

#include <algorithm>
#include <cmath>

float Utility::sigmoid(float z) {
    if (z >= 0.0f) {
        float exp_neg_z = std::exp(-z);
        return 1.0f / (1.0f + exp_neg_z);
    }

    float exp_z = std::exp(z);
    return exp_z / (1.0f + exp_z);
}

float Utility::cross_entropy_loss(int actual, float predicted) {
    predicted = std::min(std::max(predicted, 1e-7f), 1.0f - 1e-7f);
    return -(actual * std::log(predicted)
           + (1 - actual) * std::log(1.0f - predicted));
}

std::vector<float> Utility::normalize(const std::vector<float> &input) {
    float avg = mean(input);
    float std_dev = standard_deviation(input, avg);
    std::vector<float> output;
    output.reserve(input.size());

    if (std_dev == 0.0f) {
        std_dev = 1.0f;
    }

    for (float x : input) {
        output.push_back((x - avg) / std_dev);
    }

    return output;
}

std::vector<float> Utility::normalize(const std::vector<int> &input) {
    float avg = mean(input);
    float std_dev = standard_deviation(input, avg);
    std::vector<float> output;
    output.reserve(input.size());

    if (std_dev == 0.0f) {
        std_dev = 1.0f;
    }

    for (int x : input) {
        output.push_back((x - avg) / std_dev);
    }

    return output;
}

float Utility::mean(const std::vector<float> &input) {
    if (input.empty()) {
        return 0.0f;
    }

    float sum = 0.0f;
    for (float x : input) {
        sum += x;
    }

    return sum / input.size();
}

float Utility::mean(const std::vector<int> &input) {
    if (input.empty()) {
        return 0.0f;
    }

    float sum = 0.0f;
    for (int x : input) {
        sum += x;
    }

    return sum / input.size();
}

float Utility::standard_deviation(const std::vector<float> &input, float mean) {
    if (input.empty()) {
        return 0.0f;
    }

    float squared_sum = 0.0f;
    for (float x : input) {
        squared_sum += (x - mean) * (x - mean);
    }

    return std::sqrt(squared_sum / input.size());
}

float Utility::standard_deviation(const std::vector<int> &input, float mean) {
    if (input.empty()) {
        return 0.0f;
    }

    float squared_sum = 0.0f;
    for (int x : input) {
        squared_sum += (x - mean) * (x - mean);
    }

    return std::sqrt(squared_sum / input.size());
}
