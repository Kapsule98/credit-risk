#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "data.h"

struct PredictionRow {
    int id;
    DataNode data;
};

struct FeatureStats {
    std::array<double, 10> means{};
    std::array<double, 10> std_devs{};
};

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

DataNode parse_data_node(const std::vector<std::string> &columns) {
    DataNode data{};

    if (columns.size() < 12) {
        throw std::runtime_error("CSV row has fewer than 12 columns");
    }

    data.srs_dlq_in_2_years = parse_int(columns[1]) != 0;
    data.revolving_util_unsecured_lines = parse_float(columns[2]);
    data.age = parse_int(columns[3]);
    data.number_days_30_50_failure = parse_int(columns[4]);
    data.debt_ratio = parse_float(columns[5]);
    data.monthly_income = parse_float(columns[6]);
    data.number_open_credit_lines_and_loans = parse_int(columns[7]);
    data.number_days_90_failure = parse_int(columns[8]);
    data.number_real_estate_loans_or_lines = parse_int(columns[9]);
    data.number_days_60_89_failure = parse_int(columns[10]);
    data.number_dependents = parse_int(columns[11]);

    return data;
}

PredictionRow parse_prediction_row(const std::string &line) {
    std::vector<std::string> columns = split_csv_row(line);

    if (columns.size() < 12) {
        throw std::runtime_error("CSV row has fewer than 12 columns");
    }

    return {parse_int(columns[0]), parse_data_node(columns)};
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

std::vector<DataNode> load_data_nodes(const std::string &path) {
    std::ifstream file(path);

    if (!file.is_open()) {
        throw std::runtime_error("Error opening " + path);
    }

    std::string line;
    std::string header;
    std::getline(file, header);

    std::vector<DataNode> rows;
    while (std::getline(file, line)) {
        rows.push_back(parse_data_node(split_csv_row(line)));
    }

    return rows;
}

std::vector<PredictionRow> load_prediction_rows(const std::string &path) {
    std::ifstream file(path);

    if (!file.is_open()) {
        throw std::runtime_error("Error opening " + path);
    }

    std::string line;
    std::string header;
    std::getline(file, header);

    std::vector<PredictionRow> rows;
    while (std::getline(file, line)) {
        rows.push_back(parse_prediction_row(line));
    }

    return rows;
}

FeatureStats calculate_feature_stats(const std::vector<DataNode> &training_data) {
    if (training_data.empty()) {
        throw std::runtime_error("No training data found");
    }

    FeatureStats stats{};

    for (const DataNode &data : training_data) {
        std::vector<double> features = features_from_data_node(data);

        for (size_t i = 0; i < features.size(); ++i) {
            stats.means[i] += features[i];
        }
    }

    for (double &mean : stats.means) {
        mean /= static_cast<double>(training_data.size());
    }

    for (const DataNode &data : training_data) {
        std::vector<double> features = features_from_data_node(data);

        for (size_t i = 0; i < features.size(); ++i) {
            double delta = features[i] - stats.means[i];
            stats.std_devs[i] += delta * delta;
        }
    }

    for (double &std_dev : stats.std_devs) {
        std_dev = std::sqrt(std_dev / static_cast<double>(training_data.size()));
        if (std_dev == 0.0) {
            std_dev = 1.0;
        }
    }

    return stats;
}

std::vector<double> normalize_features(
    const std::vector<double> &features,
    const FeatureStats &stats
) {
    std::vector<double> normalized;
    normalized.reserve(features.size());

    for (size_t i = 0; i < features.size(); ++i) {
        normalized.push_back((features[i] - stats.means[i]) / stats.std_devs[i]);
    }

    return normalized;
}

double sigmoid(double z) {
    if (z >= 0.0) {
        double exp_neg_z = std::exp(-z);
        return 1.0 / (1.0 + exp_neg_z);
    }

    double exp_z = std::exp(z);
    return exp_z / (1.0 + exp_z);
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

int main() {
    try {
        const std::vector<double> weights = {
            -2.84, -0.00, -0.43, 2.12, -0.13, -0.40,
            -0.04, 1.94, 0.08, -3.90, 0.11
        };

        std::vector<DataNode> training_data =
            load_data_nodes("./data/give-me-credit/cs-training.csv");
        std::vector<PredictionRow> test_data =
            load_prediction_rows("./data/give-me-credit/cs-test.csv");

        if (test_data.empty()) {
            std::cerr << "No test data found\n";
            return 1;
        }

        FeatureStats stats = calculate_feature_stats(training_data);
        std::ofstream output("predictions.csv");

        if (!output.is_open()) {
            std::cerr << "Error opening predictions.csv for writing\n";
            return 1;
        }

        output << "Id,Probability\n";
        output << std::fixed << std::setprecision(9);

        for (const PredictionRow &row : test_data) {
            std::vector<double> features = normalize_features(
                features_from_data_node(row.data),
                stats
            );
            double probability = predict_probability(weights, features);

            output << row.id << "," << probability << "\n";
        }

        std::cout << "Wrote " << test_data.size()
                  << " predictions to predictions.csv\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << "\n";
        return 1;
    }

    return 0;
}
