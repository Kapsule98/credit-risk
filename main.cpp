#include <fstream>
#include <sstream>
#include <iostream>
#include "data.h"
#include <vector>

DataNode parse_row(std::string line); 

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
        std::stringstream ss(line);
        std::string field;

        // SeriousDlqin2yrs,RevolvingUtilizationOfUnsecuredLines,age,NumberOfTime30-59DaysPastDueNotWorse,DebtRatio,MonthlyIncome,NumberOfOpenCreditLinesAndLoans,NumberOfTimes90DaysLate,NumberRealEstateLoansOrLines,NumberOfTime60-89DaysPastDueNotWorse,NumberOfDependents
        training_data.push_back(parse_row(line));
    }

    // parameter normalization
    // gradient descent

    // gradient descent
        // for each epoch
            // randomize weights
                // for each batch 
                    // predict
                    // calculate loss
                    // calculate gradient 
                    // modify weights
    

}
