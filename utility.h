#include <vector>

class Utility {
    public:
        static float sigmoid(float z);
        static float cross_entropy_loss(int actual, float predicted);
        static std::vector<float> normalize(const std::vector<float> &input);
        static std::vector<float> normalize(const std::vector<int> &input);
        static float mean(const std::vector<float> &input);
        static float mean(const std::vector<int> &input);
        static float standard_deviation(const std::vector<float> &input, float mean);
        static float standard_deviation(const std::vector<int> &input, float mean);
};
