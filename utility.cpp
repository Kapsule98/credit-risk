#include<math.h>
#include <vector>

class Utility {
    
    private:
        const float e = 2.71828;

    public:
        float sigmoid(float z) {
            return 1/ (1+ pow(e, -z));
        }

        float cross_entropy_loss(int actual, float predicted) {
          
            return actual*log(predicted) + (1-actual)*log(1-predicted);
        }

        std::vector<float> normalize(std::vector<float> input) {
            float avg = mean(input);
            float std_dev = standard_deviation(input, avg);
            std::vector<float> output;
            for(float x : input) {
                output.push_back((x-avg)/std_dev);
            }
            return output;
        }

        float mean(std::vector<float> input) {
            float sum = 0;
            for(float x : input) {
                sum+=x;
            }
            return sum/input.size();
        }

        float standard_deviation(std::vector<float> input, float mean) {
            float squared_sum = 0;
            for(float x: input) {
                squared_sum += (x-mean) * (x-mean);
            }
            return sqrt(squared_sum/input.size());
        }
};


