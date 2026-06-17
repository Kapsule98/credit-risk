struct DataNode {
    bool srs_dlq_in_2_years;
    float revolving_util_unsecured_lines;
    int age;
    int number_days_30_50_failure;
    float debt_ratio;
    float monthly_income;
    int number_open_credit_lines_and_loans;
    int number_days_90_failure;
    int number_real_estate_loans_or_lines;
    int number_days_60_89_failure;
    int number_dependents;
};

struct stats {
    float mean_revolving_util_unsecured_lines;
    float stddev_revolving_util_unsecured_lines;
    float mean_age;
    float stddev_age;
    float mean_30_50_fail;
    float stddev_30_50_fail;
    float mean_debt_ratio;
    float stddev_debt_ratio;
    float mean_monthly_income;
    float stddev_monthly_income;
    float mean_open_lines;
    float stddev_open_lines;
    float mean_90_fail;
    float stddev_90_fail;
    float mean_real_estate;
    float stddev_real_estate;
    float mean_60_90_fail;
    float stddev_60_90_fail;
    float mean_dependents;
    float stddev_dependents;
};