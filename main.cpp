#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <stdexcept>
#include <numeric>
#include <random>
#include "data.h"
#include <vector>
#include "utility.h"


std::vector<bool> srs_dlq;
std::vector<float> revolving_util_unsecured_lines;
std::vector<int> age;
std::vector<int> days_30_50_fail;
std::vector<float> debt_ratio;
std::vector<float> monthly_income;
std::vector<int> open_loans;
std::vector<int> days_90_fail;
std::vector<int> real_estate;
std::vector<int> days_60_90_fail;
std::vector<int> dependents;

std::string trim(const std::string &value) {
    size_t start = 0;
    size_t end = value.size();

    while (start < end && std::isspace(static_cast<unsigned char>(value[start]))) {
        ++start;
    }

    while (end > start && std::isspace(static_cast<unsigned char>(value[end - 1]))) {
        --end;
    }

    return value.substr(start, end - start);
}

float parse_float(const std::string &value) {
    std::string trimmed = trim(value);

    if (trimmed.empty() || trimmed == "NA") {
        return 0.0f;
    }

    return std::stof(trimmed);
}

int parse_int(const std::string &value) {
    std::string trimmed = trim(value);

    if (trimmed.empty() || trimmed == "NA") {
        return 0;
    }

    return std::stoi(trimmed);
}

std::vector<std::string> split_csv_row(const std::string &row) {
    std::stringstream line(row);
    std::string value;
    std::vector<std::string> columns;

    while (std::getline(line, value, ',')) {
        columns.push_back(value);
    }

    return columns;
}

DataNode parse_row(const std::string &line) {
    std::vector<std::string> columns = split_csv_row(line);
    DataNode data{};

    if (columns.size() < 12) {
        return data;
    }

    data.srs_dlq_in_2_years = parse_int(columns[1]) != 0;
    srs_dlq.push_back(data.srs_dlq_in_2_years);

    data.revolving_util_unsecured_lines = parse_float(columns[2]);
    revolving_util_unsecured_lines.push_back(data.revolving_util_unsecured_lines);

    data.age = parse_int(columns[3]);
    age.push_back(data.age);

    data.number_days_30_50_failure = parse_int(columns[4]);
    days_30_50_fail.push_back(data.number_days_30_50_failure);

    data.debt_ratio = parse_float(columns[5]);
    debt_ratio.push_back(data.debt_ratio);

    data.monthly_income = parse_float(columns[6]);
    monthly_income.push_back(data.monthly_income);

    data.number_open_credit_lines_and_loans = parse_int(columns[7]);
    open_loans.push_back(data.number_open_credit_lines_and_loans);

    data.number_days_90_failure = parse_int(columns[8]);
    days_90_fail.push_back(data.number_days_90_failure);

    data.number_real_estate_loans_or_lines = parse_int(columns[9]);
    real_estate.push_back(data.number_real_estate_loans_or_lines);

    data.number_days_60_89_failure = parse_int(columns[10]);
    days_60_90_fail.push_back(data.number_days_60_89_failure);

    data.number_dependents = parse_int(columns[11]);
    dependents.push_back(data.number_dependents);   
    return data;
} 

double sigmoid(double z) {
    if (z >= 0.0) {
        double exp_neg_z = std::exp(-z);
        return 1.0 / (1.0 + exp_neg_z);
    }

    double exp_z = std::exp(z);
    return exp_z / (1.0 + exp_z);
}

std::vector<double> features_from_data_node(const DataNode &data) {
    return {
        data.revolving_util_unsecured_lines,
        static_cast<double>(data.age),
        static_cast<double>(data.number_days_30_50_failure),
        data.debt_ratio,
        data.monthly_income,
        static_cast<double>(data.number_open_credit_lines_and_loans),
        static_cast<double>(data.number_days_90_failure),
        static_cast<double>(data.number_real_estate_loans_or_lines),
        static_cast<double>(data.number_days_60_89_failure),
        static_cast<double>(data.number_dependents)
    };
}

std::vector<std::vector<double>> build_normalized_features(
    const std::vector<DataNode> &training_data
) {
    const size_t feature_count = 10;
    std::vector<std::vector<double>> features;
    std::vector<double> means(feature_count, 0.0);
    std::vector<double> std_devs(feature_count, 0.0);

    for (const DataNode &data : training_data) {
        std::vector<double> row = features_from_data_node(data);
        features.push_back(row);

        for (size_t i = 0; i < feature_count; ++i) {
            means[i] += row[i];
        }
    }

    for (double &mean : means) {
        mean /= static_cast<double>(features.size());
    }

    for (const std::vector<double> &row : features) {
        for (size_t i = 0; i < feature_count; ++i) {
            double delta = row[i] - means[i];
            std_devs[i] += delta * delta;
        }
    }

    for (double &std_dev : std_devs) {
        std_dev = std::sqrt(std_dev / static_cast<double>(features.size()));
        if (std_dev == 0.0) {
            std_dev = 1.0;
        }
    }

    for (std::vector<double> &row : features) {
        for (size_t i = 0; i < feature_count; ++i) {
            row[i] = (row[i] - means[i]) / std_devs[i];
        }
    }

    return features;
}

double predict_probability(
    const std::vector<double> &weights,
    const std::vector<double> &features
) {
    if (weights.size() != features.size() + 1) {
        throw std::invalid_argument("weights must contain one bias plus one weight per feature");
    }

    double z = weights[0];

    for (size_t i = 0; i < features.size(); ++i) {
        z += weights[i + 1] * features[i];
    }

    return sigmoid(z);
}

double binary_cross_entropy(
    const std::vector<double> &weights,
    const std::vector<std::vector<double>> &features,
    const std::vector<int> &labels
) {
    double loss = 0.0;

    for (size_t i = 0; i < features.size(); ++i) {
        double predicted = predict_probability(weights, features[i]);
        predicted = std::min(std::max(predicted, 1e-15), 1.0 - 1e-15);
        loss += labels[i] * std::log(predicted)
              + (1 - labels[i]) * std::log(1.0 - predicted);
    }

    return -loss / static_cast<double>(features.size());
}

double accuracy(
    const std::vector<double> &weights,
    const std::vector<std::vector<double>> &features,
    const std::vector<int> &labels
) {
    int correct = 0;

    for (size_t i = 0; i < features.size(); ++i) {
        int prediction = predict_probability(weights, features[i]) >= 0.5 ? 1 : 0;
        if (prediction == labels[i]) {
            ++correct;
        }
    }

    return static_cast<double>(correct) / static_cast<double>(features.size());
}

std::vector<double> train_logistic_regression(
    const std::vector<std::vector<double>> &features,
    const std::vector<int> &labels,
    int epochs,
    int batch_size,
    double learning_rate
) {
    std::vector<double> weights(features[0].size() + 1, 0.0);
    std::vector<size_t> indices(features.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937 generator(42);

    for (int epoch = 1; epoch <= epochs; ++epoch) {
        std::shuffle(indices.begin(), indices.end(), generator);

        for (size_t start = 0; start < indices.size(); start += batch_size) {
            size_t end = std::min(start + static_cast<size_t>(batch_size), indices.size());
            std::vector<double> gradients(weights.size(), 0.0);

            for (size_t position = start; position < end; ++position) {
                size_t row_index = indices[position];
                double error = predict_probability(weights, features[row_index]) - labels[row_index];
                gradients[0] += error;

                for (size_t j = 0; j < features[row_index].size(); ++j) {
                    gradients[j + 1] += error * features[row_index][j];
                }
            }

            double batch_count = static_cast<double>(end - start);
            for (size_t j = 0; j < weights.size(); ++j) {
                weights[j] -= learning_rate * gradients[j] / batch_count;
            }
        }

        // if (epoch == 1 || epoch % 5 == 0 || epoch == epochs) {
            std::cout << "epoch " << std::setw(3) << epoch
                      << " loss " << std::fixed << std::setprecision(5)
                      << binary_cross_entropy(weights, features, labels)
                      << " accuracy " << std::setprecision(2)
                      << accuracy(weights, features, labels) * 100.0
                      << "%" << std::endl;
        // }
    }

    return weights;
}

int main() {
    std::ifstream file("./data/give-me-credit/cs-training.csv");

    if (!file.is_open()) {
        std::cerr << "Error in opening file";
        return 1;
    }

    std::string line;
    std::string header;
    std::getline(file, header);
    std::vector<DataNode> training_data;
    while (std::getline(file, line)) {
        // SeriousDlqin2yrs,RevolvingUtilizationOfUnsecuredLines,age,NumberOfTime30-59DaysPastDueNotWorse,DebtRatio,MonthlyIncome,NumberOfOpenCreditLinesAndLoans,NumberOfTimes90DaysLate,NumberRealEstateLoansOrLines,NumberOfTime60-89DaysPastDueNotWorse,NumberOfDependents
        training_data.push_back(parse_row(line));
    }

    if (training_data.empty()) {
        std::cerr << "No training data found";
        return 1;
    }

    std::vector<std::vector<double>> features = build_normalized_features(training_data);
    std::vector<int> labels;
    labels.reserve(training_data.size());

    for (const DataNode &data : training_data) {
        labels.push_back(data.srs_dlq_in_2_years ? 1 : 0);
    }

    int epochs = 100;
    int batch_size = 100;
    double learning_rate = 0.05;

    std::vector<double> weights = train_logistic_regression(
        features,
        labels,
        epochs,
        batch_size,
        learning_rate
    );

    std::cout << "\ntrained on " << training_data.size() << " rows\n";
    std::cout << "final loss " << std::fixed << std::setprecision(5)
              << binary_cross_entropy(weights, features, labels) << "\n";
    std::cout << "final accuracy " << std::setprecision(2)
              << accuracy(weights, features, labels) * 100.0 << "%\n";

    std::cout << "WEIGHTS" << std::endl;
    for (float w : weights) {
        std::cout<< w << " ";
    }

}
