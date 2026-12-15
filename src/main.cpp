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

    cv::Mat hsv, mask;
    cv::cvtColor(src, hsv, cv::COLOR_BGR2HSV);

    // OpenCV 的 H 范围是 0~179，不是 0~360
    // 图1球心抽样大约 H 27~32、S 65~115、V 135~190，先给宽松范围
    cv::inRange(hsv, cv::Scalar(22, 40, 60), cv::Scalar(38, 255, 255), mask);
    cv::imwrite("output/mask_img1.png", mask);
    std::cout << "mask 已保存: output/mask_img1.png\n";

    return 0;
}
