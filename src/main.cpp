#include <opencv2/opencv.hpp>
#include <iostream>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "用法: " << argv[0] << " <图片路径>\n";
        return 1;
    }

    cv::Mat src = cv::imread(argv[1]);
    if (src.empty()) {
        std::cerr << "读图失败: " << argv[1] << "\n";
        return 1;
    }

    std::cout << "OpenCV: " << CV_VERSION << "\n";
    std::cout << "图像尺寸: " << src.cols << " x " << src.rows << "\n";
    return 0;
}
